from typing import Dict, List, Tuple
import logging

import numpy as np
import torch
import torch.nn as nn
from torch.nn import Parameter

from trackgs.models.gaussians.basics import *
from trackgs.models.gaussians.vanilla import GaussianSet
from trackgs.models.mesh_init import get_on_mesh_init_geo_values
from trackgs.models.nodes.vehicles import VehicleNodes
from trackgs.utils.geometry import knn_points

logger = logging.getLogger()


class _MeshOnly:
    """A rest mesh (vertices per person, shared faces) in the form get_on_mesh_init_geo_values reads."""
    def __init__(self, v: torch.Tensor, f: torch.Tensor):
        self.v, self.f = v, f

    def get_init_vf(self):
        return self.v, self.f


def positional(x: torch.Tensor, n: int) -> torch.Tensor:
    """x, sin(2^k x), cos(2^k x) for k < n, over the last dimension."""
    out = [x]
    for k in range(n):
        out += [torch.sin(2.0 ** k * x), torch.cos(2.0 ** k * x)]
    return torch.cat(out, -1)


def local_rotations(c: torch.Tensor, nn_idx: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
    """(A, P, 3, 3) best rigid rotation of each point's rest neighbours onto their posed positions.
    c, p (A, P, 3) rest and posed positions; nn_idx (A, P, K) neighbours."""
    a = torch.arange(p.shape[0], device=p.device)[:, None, None]
    src = c[a, nn_idx] - c[:, :, None]
    dst = p[a, nn_idx] - p[:, :, None]
    U, _, Vh = torch.linalg.svd((src.transpose(-1, -2) @ dst).reshape(-1, 3, 3))
    V = Vh.transpose(-1, -2)
    sign = torch.ones_like(U[:, :, 0])
    sign[:, 2] = torch.sign(torch.linalg.det(V @ U.transpose(-1, -2)))
    sign[sign == 0] = 1.0
    return ((V * sign[:, None, :]) @ U.transpose(-1, -2)).reshape(p.shape[0], p.shape[1], 3, 3)


class MLP(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, hidden: int, depth: int, zero_last: bool = False):
        super().__init__()
        layers, d = [], in_dim
        for _ in range(depth):
            layers += [nn.Linear(d, hidden), nn.SiLU()]
            d = hidden
        layers.append(nn.Linear(d, out_dim))
        if zero_last:
            nn.init.zeros_(layers[-1].weight); nn.init.zeros_(layers[-1].bias)
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class PersonTrackNodes(VehicleNodes):
    """
    People driven by 3D point tracks. No body model and no pose parameters: everything comes from the npz of
    point tracks (`ctrl.tracks_path`), which holds per person P control points with a rest position and a world
    position per frame, and the rest mesh (vertices and faces) the Gaussians start on.

    Each Gaussian is bound to its `ctrl.bind_k` nearest control points. At a frame each control point gets a
    rotation, the best rigid fit (Kabsch) of its `ctrl.n_kabsch` rest neighbours onto their tracked positions,
    and a Gaussian moves as
        x_world = sum_k w_k [ R_k (x - c_k) + p_k ]
    Tracks are fixed; Gaussians are never densified or culled.

    Held-out frames never use their own track unless the neighbouring frames are missing. `ctrl.test_interp`:
    linear (mean of f-1, f+1), cubic (Lagrange through f-2, f-1, f+1, f+2, falling back to linear), own.

    `ctrl.n_tracks` keeps the first n control points, `ctrl.n_gaussians` the first n vertices of the npz's
    ordering as Gaussians (0: every mesh vertex).

    Motion (`ctrl.motion`), acting on the tracked points and trained by the image loss:
      mode none    the tracks as they are
      mode window  a prior shared by all people: offset = MLP(rest position, the point's positions at f-2, f-1,
                   f+1, f+2 relative to the cubic prediction, in the point's local frame). Never sees frame f.
      p_hide       on training steps each person with probability p_hide is posed from the neighbouring
                   frames (cubic) instead of its own track, the same conditions as a held-out frame.
                   The MLP acts only in those cases and on held-out frames.
    Rotations come from the positions before the offset.
    """

    def __init__(self, **kwargs):
        self.gs_per_person = 0
        super().__init__(**kwargs)
        if self.ball_gaussians:
            self._scales = torch.zeros(1, 1, device=self.device)
        self._state_cache = {}
        self.motion_net = None
        self._last_delta = None

    @property
    def num_instances(self):
        return self.instances_fv.shape[1]

    @property
    def num_frames(self):
        return self.instances_fv.shape[0]

    @property
    def num_points(self):
        return self._means.shape[0]

    # ------------------------------------------------------------------ data
    def _load_tracks(self, person_ids: torch.Tensor) -> None:
        d = np.load(self.ctrl_cfg.tracks_path)
        ids = person_ids.cpu().numpy().tolist()
        where = {int(p): i for i, p in enumerate(d["person_dataset_id"])}
        missing = [p for p in ids if p not in where]
        assert not missing, f"persons {missing} are not in {self.ctrl_cfg.tracks_path}"
        idx = [where[p] for p in ids]
        dev = self.device
        tracks = torch.from_numpy(d["tracks_world"][:, idx]).float().to(dev)      # (F, H, P, 3)
        n_tracks = int(self.ctrl_cfg.get("n_tracks", 0) or 0)          # the first n of a farthest-point ordering stay well spread
        if n_tracks > 0:
            tracks = tracks[:, :, :n_tracks]
        self.tracks = torch.nan_to_num(tracks, nan=0.0)
        self.tracks_present = torch.from_numpy(d["present"][:, idx]).bool().to(dev)
        self.ctrl_canon = torch.from_numpy(d["canonical"][idx]).float().to(dev)   # (H, P, 3)
        if n_tracks > 0:
            self.ctrl_canon = self.ctrl_canon[:, :n_tracks]
        n_frames = self.tracks.shape[0]
        self.frame_is_test = torch.from_numpy(d["frame_is_test"]).bool().to(dev) if "frame_is_test" in d.files else torch.zeros(n_frames, dtype=torch.bool, device=dev)
        self.mesh_full = torch.from_numpy(d["canonical_full"][idx]).float().to(dev)   # (H, V, 3)
        n_gs = int(self.ctrl_cfg.get("n_gaussians", 0) or 0)           # 0: one Gaussian per mesh vertex
        self.gs_vertices = None
        if n_gs > 0:
            assert n_gs <= len(d["vertex_ids"]), f"n_gaussians {n_gs} exceeds the {len(d['vertex_ids'])} ordered vertices of the npz"
            self.gs_vertices = torch.from_numpy(d["vertex_ids"][:n_gs]).long().to(dev)
        self.mesh_canon = self.mesh_full if self.gs_vertices is None else self.mesh_full[:, self.gs_vertices]    # (H, G, 3)
        self.mesh_faces = torch.from_numpy(d["faces"]).long().to(dev)
        self.gs_per_person = self.mesh_canon.shape[1]
        K_n, K_b = int(self.ctrl_cfg.get("n_kabsch", 12)), int(self.ctrl_cfg.get("bind_k", 4))
        _, self.ctrl_nn, _ = knn_points(self.ctrl_canon, self.ctrl_canon, K=K_n, return_nn=False)    # (H, P, K_n)
        d2, self.bind_idx, _ = knn_points(self.mesh_canon, self.ctrl_canon, K=K_b, return_nn=False)  # (H, G, K_b)
        w = torch.exp(-d2 / (2 * d2[..., -1:].clamp_min(1e-6)))
        self.bind_w = (w / w.sum(-1, keepdim=True).clamp_min(1e-12))[..., None]                      # (H, G, K_b, 1)
        self._state_cache = {}
        self._build_networks(len(ids))
        logger.info(f"PersonTrackNodes: {len(ids)} persons, {self.ctrl_canon.shape[1]} tracks each, "
                    f"{self.gs_per_person} Gaussians each, from {self.ctrl_cfg.tracks_path}")

    def create_from_pcd(self, instance_pts_dict: Dict[str, Dict]) -> None:
        """instance_pts_dict: {dataset instance id: {"size": box size}} of the people in the track file."""
        keys = list(instance_pts_dict.keys())
        self.person_ids = torch.tensor([int(k) for k in keys], dtype=torch.long, device=self.device)
        self._load_tracks(self.person_ids)
        self.instances_fv = self.tracks_present
        self.instances_size = torch.stack([instance_pts_dict[k]["size"] for k in keys]).to(self.device)
        H, G = self.num_instances, self.gs_per_person
        self.point_ids = torch.arange(H, device=self.device).repeat_interleave(G)[:, None]
        o0 = torch.tensor(self.ctrl_cfg.opacity_init_value)
        x, q, s, o = get_on_mesh_init_geo_values(_MeshOnly(self.mesh_full.cpu(), self.mesh_faces.cpu()), opacity_init_logit=torch.logit(o0))
        if self.gs_vertices is not None:        # a subset of the vertices: normals from the mesh, disc size from the subset's own spacing
            sub = self.gs_vertices.cpu()
            x, q, s, o = [v.reshape(H, -1, v.shape[-1])[:, sub].reshape(-1, v.shape[-1]) for v in (x, q, s, o)]
            d2, _, _ = knn_points(x.reshape(H, G, 3), x.reshape(H, G, 3), K=4, return_nn=False)
            radius = (0.5 * d2[..., 1:].sqrt().mean(-1)).reshape(-1, 1).clamp(1e-4, 1 - 1e-4)
            s = torch.logit(torch.cat([radius, radius, (0.5 * radius).clamp(1e-4, 1 - 1e-4)], -1))
        if self.ball_gaussians:
            s = s.mean(-1, keepdim=True)
        x, q, s, o = [v.to(dtype=torch.float32, device=self.device) for v in (x, q, s, o)]
        self.update_knn(x)
        self._means = Parameter(x, requires_grad=not self.ctrl_cfg.freeze_x)
        self._scales = Parameter(s, requires_grad=not self.ctrl_cfg.freeze_s)
        self._quats = Parameter(q, requires_grad=not self.ctrl_cfg.freeze_q)
        self._opacities = Parameter(o, requires_grad=not self.ctrl_cfg.freeze_o)
        dim_sh = num_sh_bases(self.sh_degree)
        fused = RGB2SH(torch.rand((self.num_points, 3), device=self.device))
        shs = torch.zeros((fused.shape[0], dim_sh, 3), device=self.device)
        shs[:, 0, :3] = fused
        self._features_dc = Parameter(shs[:, 0, :], requires_grad=not self.ctrl_cfg.freeze_shs_dc)
        self._features_rest = Parameter(shs[:, 1:, :], requires_grad=not self.ctrl_cfg.freeze_shs_rest)

    def _motion_cfg(self, key, default):
        m = self.ctrl_cfg.get("motion", None)
        return m.get(key, default) if m is not None else default

    def _build_networks(self, n_persons: int) -> None:
        mode = self._motion_cfg("mode", "none")
        hidden, depth = int(self._motion_cfg("hidden", 128)), int(self._motion_cfg("depth", 4))
        L = 4
        if mode == "window":
            self.motion_net = MLP(3 * (1 + 2 * L) + 12, 3, hidden, depth, zero_last=True).to(self.device)
        else:
            assert mode == "none", f"unknown motion mode {mode}"

    def get_param_groups(self) -> Dict[str, List[Parameter]]:
        groups = self.get_gaussian_param_groups()
        if self.motion_net is not None:
            groups[self.class_prefix + "motion"] = list(self.motion_net.parameters())
        return groups

    def update_knn(self, x: torch.Tensor) -> None:
        reshaped_x = x.reshape(self.num_instances, self.gs_per_person, 3)
        _, nn_ind, _ = knn_points(reshaped_x, reshaped_x, K=self.ctrl_cfg.knn_neighbors, return_nn=False)
        self.nn_ind = nn_ind

    def postprocess_per_train_step(self, step: int, optimizer: torch.optim.Optimizer, radii: torch.Tensor,
                                   xys_grad: torch.Tensor, last_size: int) -> None:
        """No densification or culling: only the neighbour lists of the knn regulariser are refreshed."""
        self.radii = radii
        self.xys_grad = xys_grad
        if self.step % self.ctrl_cfg.get("knn_update_interval", 1000000) == 0:
            self.update_knn(self._means)

    # ------------------------------------------------------------------ motion
    def tracks_at(self, f: int, test: bool) -> torch.Tensor:
        """(H, P, 3) control point positions at frame f."""
        own = self.tracks[f]
        mode = self.ctrl_cfg.get("test_interp", "cubic")
        if not test or mode == "own" or f < 1 or f + 1 >= self.num_frames:
            return own
        fv, T = self.instances_fv, self.tracks
        ok1 = fv[f - 1] & fv[f + 1]
        out = torch.where(ok1[:, None, None], 0.5 * (T[f - 1] + T[f + 1]), own)
        if mode == "cubic" and f >= 2 and f + 2 < self.num_frames:
            ok2 = ok1 & fv[f - 2] & fv[f + 2]
            cubic = (2 * (T[f - 1] + T[f + 1]) / 3) - ((T[f - 2] + T[f + 2]) / 6)
            out = torch.where(ok2[:, None, None], cubic, out)
        return out

    def window_valid(self, f: int) -> torch.Tensor:
        """(H,) persons with all of f-2, f-1, f+1, f+2 present, none of them a held-out frame."""
        if f < 2 or f + 2 >= self.num_frames:
            return torch.zeros(self.num_instances, dtype=torch.bool, device=self.device)
        ks = (f - 2, f - 1, f + 1, f + 2)
        if self.frame_is_test[list(ks)].any():
            return torch.zeros(self.num_instances, dtype=torch.bool, device=self.device)
        out = self.instances_fv[f].clone()
        for k in ks:
            out &= self.instances_fv[k]
        return out

    def _cubic(self, f: int) -> torch.Tensor:
        T = self.tracks
        return 2 * (T[f - 1] + T[f + 1]) / 3 - (T[f - 2] + T[f + 2]) / 6

    @torch.no_grad()
    def _base_state(self, f: int, test: bool, hide: bool) -> Tuple[torch.Tensor, torch.Tensor]:
        """Positions (A, P, 3) and rotation quaternions (A, P, 4) of the control points of the A active persons."""
        key = (f, test, hide, self.ctrl_cfg.get("test_interp", "cubic"))
        if key not in self._state_cache:
            mask = self.instances_fv[f]
            if hide:
                ok = self.window_valid(f)
                p = torch.where(ok[:, None, None], self._cubic(f), self.tracks[f]) if ok.any() else self.tracks[f]
            else:
                p = self.tracks_at(f, test)
            p = p[mask]
            R = local_rotations(self.ctrl_canon[mask], self.ctrl_nn[mask], p)
            self._state_cache[key] = (p, matrix_to_quaternion(R.reshape(-1, 3, 3)).reshape(p.shape[0], p.shape[1], 4))
        return self._state_cache[key]

    def _frame_state(self):
        """Control point positions and rotations at the current frame, with the motion option applied."""
        f, test = int(self.cur_frame), bool(self.in_test_set)
        mask = self.instances_fv[f]
        p, q = self._base_state(f, test, False)
        A = p.shape[0]
        hidden = torch.zeros(A, dtype=torch.bool, device=p.device)
        p_hide = float(self._motion_cfg("p_hide", 0.0))
        if self.training and p_hide > 0 and not test:
            valid = self.window_valid(f)[mask]
            hidden = (torch.rand(A, device=p.device) < p_hide) & valid
            if hidden.any():
                ph, qh = self._base_state(f, False, True)
                p = torch.where(hidden[:, None, None], ph, p)
                q = torch.where(hidden[:, None, None], qh, q)
        self._last_delta = None
        if self.motion_net is None:
            return p, q
        c = self.ctrl_canon[mask]
        P = c.shape[1]
        use = (self.window_valid(f)[mask] if test else hidden)
        delta = torch.zeros(A, P, 3, device=p.device)
        if use.any():
            Rw = quat_to_rotmat(q[use].reshape(-1, 4)).reshape(int(use.sum()), P, 3, 3)
            ks = (f - 2, f - 1, f + 1, f + 2)
            rel = torch.cat([(Rw.transpose(-1, -2) @ (self.tracks[k][mask][use] - p[use])[..., None])[..., 0] for k in ks], -1) / 0.05
            local = torch.tanh(self.motion_net(torch.cat((positional(c[use], 4), rel), -1)))
            delta[use] = (Rw @ local[..., None])[..., 0]
        delta = delta * float(self._motion_cfg("max_offset", 0.1))
        self._last_delta = delta
        return p + delta, q

    def _deform(self, means: torch.Tensor):
        """World positions (A, G, 3) and rotation quaternions (A, G, 4) of the Gaussians of the active persons."""
        assert means.shape[0] == self.point_ids.shape[0], "means must hold every Gaussian"
        mask = self.instances_fv[self.cur_frame]
        p, q = self._frame_state()
        x = means.reshape(self.num_instances, self.gs_per_person, 3)[mask]
        idx, w = self.bind_idx[mask], self.bind_w[mask]
        a = torch.arange(p.shape[0], device=p.device)[:, None, None]
        qk = q[a, idx]                                                   # (A, G, K, 4)
        Rk = quat_to_rotmat(qk.reshape(-1, 4)).reshape(*qk.shape[:-1], 3, 3)
        moved = (Rk @ (x[:, :, None] - self.ctrl_canon[mask][a, idx])[..., None])[..., 0] + p[a, idx]
        world = (w * moved).sum(2)
        aligned = qk * torch.sign((qk * qk[:, :, :1]).sum(-1, keepdim=True)).clamp_min(0).mul(2).sub(1)
        blend = (w * aligned).sum(2)
        return world, blend / blend.norm(dim=-1, keepdim=True).clamp_min(1e-12)

    def get_gaussians(self, cam: dataclass_camera) -> Dict[str, torch.Tensor]:
        filter_mask = torch.ones_like(self._means[:, 0], dtype=torch.bool)
        self.filter_mask = filter_mask
        # NOTE: hack here, need to consider a gaussian filter for efficient rendering
        
        instance_mask = self.instances_fv[self.cur_frame]
        
        if instance_mask.sum() == 0:
            return None
                
        if self.ball_gaussians:
            world_means = self.transform_means(self._means)
            world_quats = self._quats
        else:
            world_means, world_quats = self.transform_means_and_quats(self._means, self._quats)
        
        cur_mask = self.point_ids[..., 0] == int(1)
        points = world_means[cur_mask]
        # world_means[:, 2] += 2
        # get colors of gaussians
        colors = torch.cat((self._features_dc[:, None, :], self._features_rest), dim=1)
        if self.sh_degree > 0:
            viewdirs = world_means.detach() - cam.camtoworlds.data[..., :3, 3]  # (N, 3)
            viewdirs = viewdirs / viewdirs.norm(dim=-1, keepdim=True)
            n = min(self.step // self.ctrl_cfg.sh_degree_interval, self.sh_degree)
            rgbs = spherical_harmonics(n, viewdirs, colors)
            rgbs = torch.clamp(rgbs + 0.5, 0.0, 1.0)
        else:
            rgbs = torch.sigmoid(colors[:, 0, :])
        
        valid_mask = self.get_pts_valid_mask()
            
        activated_opacities = self.get_opacity * valid_mask.float().unsqueeze(-1)
        if self.ball_gaussians:
            activated_scales = torch.exp(self._scales.repeat(1, 3))
        else:
            activated_scales = torch.exp(self._scales)
        activated_rotations = self.quat_act(world_quats)
        actovated_colors = rgbs
        
        # collect gaussians information
        gs_dict = dict(
            _means=world_means[filter_mask],
            _opacities=activated_opacities[filter_mask],
            _rgbs=actovated_colors[filter_mask],
            _scales=activated_scales[filter_mask],
            _quats=activated_rotations[filter_mask],
        )
        # check nan in gs_dict
        for k, v in gs_dict.items():
            if torch.isnan(v).any():
                raise ValueError(f"NaN detected in gaussian {k} at step {self.step}")
            if torch.isinf(v).any():
                raise ValueError(f"Inf detected in gaussian {k} at step {self.step}")
        
        self._gs_cache = {
            "_scales": activated_scales[filter_mask],
        }
        return gs_dict

    def compute_reg_loss(self):
        loss_dict = super().compute_reg_loss()
        mask = self.instances_fv[self.cur_frame]
        if mask.sum() == 0:
            return loss_dict
        # knn regularization
        knn_reg = self.reg_cfg.get("knn_reg", None)
        if knn_reg is not None:
            K = self.ctrl_cfg.knn_neighbors
            instances_mask = self.instances_fv[self.cur_frame]
            nn_ind = self.nn_ind[instances_mask] # (num_instances, gs_per_person, knn_neighbors)
            
            if not self.ctrl_cfg.freeze_shs_dc:
                valid_shs_dc = self._features_dc.reshape(self.num_instances, self.gs_per_person, 3)[instances_mask] # (num_instances, gs_per_person, 3)
                nn_ind_expanded = nn_ind.unsqueeze(-1).expand(-1, -1, -1, 3)
                knn_shs_dc = torch.gather(valid_shs_dc.unsqueeze(2).expand(-1, -1, K, -1), 1, nn_ind_expanded) # (num_instances, gs_per_person, knn_neighbors, 3)
                shs_dc_std = knn_shs_dc.std(dim=2).mean()
                loss_dict["knn_reg_dc"] = shs_dc_std * knn_reg.lambda_std_shs_dc
            
            if not self.ctrl_cfg.freeze_shs_rest and self.sh_degree > 0:
                dim_sh = num_sh_bases(self.sh_degree)
                valid_shs_rest = self._features_rest.reshape(self.num_instances, self.gs_per_person, -1)[instances_mask] # (num_instances, gs_per_person, (dim_sh-1)*3)
                nn_ind_expanded = nn_ind.unsqueeze(-1).expand(-1, -1, -1, (dim_sh-1)*3)
                knn_shs_rest = torch.gather(valid_shs_rest.unsqueeze(2).expand(-1, -1, K, -1), 1, nn_ind_expanded) # (num_instances, gs_per_person, knn_neighbors, (dim_sh-1)*3)
                shs_rest_std = knn_shs_rest.std(dim=2).mean()
                loss_dict["knn_reg_rest"] = shs_rest_std * knn_reg.lambda_std_shs_rest
            
            if not self.ctrl_cfg.freeze_o:
                valid_o = self.get_opacity.reshape(self.num_instances, self.gs_per_person, 1)[instances_mask] # (num_instances, gs_per_person, 1)
                nn_ind_expanded = nn_ind.unsqueeze(-1).expand(-1, -1, -1, 1)
                knn_o = torch.gather(valid_o.unsqueeze(2).expand(-1, -1, K, -1), 1, nn_ind_expanded)
                o_std = knn_o.std(dim=2).mean()
                loss_dict["knn_reg_o"] = o_std * knn_reg.lambda_std_o

            if not self.ctrl_cfg.freeze_s:
                scale_dim = 1 if self.ball_gaussians else 3
                valid_s = self.get_scaling.reshape(self.num_instances, self.gs_per_person, scale_dim)[instances_mask] # (num_instances, gs_per_person, 1)
                nn_ind_expanded = nn_ind.unsqueeze(-1).expand(-1, -1, -1, scale_dim)
                knn_s = torch.gather(valid_s.unsqueeze(2).expand(-1, -1, K, -1), 1, nn_ind_expanded)
                s_std = knn_s.std(dim=2).mean()
                loss_dict["knn_reg_s"] = s_std * knn_reg.lambda_std_s
            
            if not self.ctrl_cfg.freeze_q:
                valid_q = self._quats.reshape(self.num_instances, self.gs_per_person, 4)[instances_mask] # (num_instances, gs_per_person, 4)
                nn_ind_expanded = nn_ind.unsqueeze(-1).expand(-1, -1, -1, 4)
                knn_q = torch.gather(valid_q.unsqueeze(2).expand(-1, -1, K, -1), 1, nn_ind_expanded)
                q_std = knn_q.std(dim=2).mean()
                loss_dict["knn_reg_q"] = q_std * knn_reg.lambda_std_q
            
            # valid_x = self._means.reshape(self.num_instances, self.gs_per_person, 3)[instances_mask] # (num_instances, gs_per_person, 3)
            # nn_ind_expanded = nn_ind.unsqueeze(-1).expand(-1, -1, -1, 3)
            # knn_x = torch.gather(valid_x.unsqueeze(2).expand(-1, -1, K, -1), 1, nn_ind_expanded)
            # x_std = knn_x.std(dim=2).mean()
            # loss_dict["knn_reg_x"] = x_std * knn_reg.lambda_std_x
            
        reg = self.reg_cfg.get("motion_reg", None)
        if reg is not None and self._last_delta is not None:
            loss_dict["motion_offset"] = self._last_delta.abs().mean() * reg.w
        return loss_dict

    def transform_means(self, means: torch.Tensor) -> torch.Tensor:
        mask = self.instances_fv[self.cur_frame]
        world, _ = self._deform(means)
        out = torch.zeros(self.num_instances, self.gs_per_person, 3, device=self.device, dtype=world.dtype)
        out[mask] = world
        return out.reshape(-1, 3)

    def transform_means_and_quats(self, means: torch.Tensor, quats: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        mask = self.instances_fv[self.cur_frame]
        world, q = self._deform(means)
        local = quats.reshape(self.num_instances, self.gs_per_person, 4)[mask]
        out_x = torch.zeros(self.num_instances, self.gs_per_person, 3, device=self.device, dtype=world.dtype)
        out_q = torch.zeros(self.num_instances, self.gs_per_person, 4, device=self.device, dtype=world.dtype)
        out_q[..., 0] = 1.0
        out_x[mask] = world
        out_q[mask] = quat_mult(self.quat_act(q), self.quat_act(local))
        return out_x.reshape(-1, 3), out_q.reshape(-1, 4)

    # ------------------------------------------------------------------ checkpoint (the tracks stay in the npz)
    def state_dict(self) -> Dict:
        sd = GaussianSet.state_dict(self)
        sd.update({"points_ids": self.point_ids, "instances_size": self.instances_size,
                   "instances_fv": self.instances_fv, "person_ids": self.person_ids})
        return sd

    def load_state_dict(self, state_dict: Dict, **kwargs) -> str:
        self.person_ids = state_dict.pop("person_ids")
        self.point_ids = state_dict.pop("points_ids")
        self.instances_size = state_dict.pop("instances_size")
        self.instances_fv = state_dict.pop("instances_fv")
        self._load_tracks(self.person_ids)
        return GaussianSet.load_state_dict(self, state_dict, **kwargs)
