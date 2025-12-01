"""Gaussians on a mesh: one per vertex, disc in the tangent plane, sized by the vertex's share of the surface."""
import numpy as np
import torch
import torch.nn.functional as F
import trimesh

from trackgs.utils.geometry import matrix_to_quaternion


def init_xyz_on_mesh(v_init, faces, subdivide_num):
    # * xyz
    denser_v, denser_f = v_init.detach().cpu().numpy(), faces
    for i in range(subdivide_num):
        denser_v, denser_f = trimesh.remesh.subdivide(denser_v, denser_f)
    body_mesh = trimesh.Trimesh(denser_v, denser_f, process=False)
    v_init = torch.as_tensor(denser_v, dtype=torch.float32)
    return v_init, body_mesh

def init_qso_on_mesh(
    body_mesh,
    scale_init_factor,
    thickness_init_factor,
    max_scale,
    min_scale,
    s_inv_act,
    opacity_base_logit,
):
    # * Quaternion
    # each column is a basis vector
    # the local frame is z to normal, xy on the disk
    normal = body_mesh.vertex_normals.copy()
    v_init = torch.as_tensor(body_mesh.vertices.copy())
    faces = torch.as_tensor(body_mesh.faces.copy())

    uz = torch.as_tensor(normal, dtype=torch.float32)
    rand_dir = torch.randn_like(uz)
    ux = F.normalize(torch.cross(uz, rand_dir, dim=-1), dim=-1)
    uy = F.normalize(torch.cross(uz, ux, dim=-1), dim=-1)
    frame = torch.stack([ux, uy, uz], dim=-1)  # N,3,3
    ret_q = matrix_to_quaternion(frame)

    # * Scaling
    xy = v_init[faces[:, 1]] - v_init[faces[:, 0]]
    xz = v_init[faces[:, 2]] - v_init[faces[:, 0]]
    area = torch.norm(torch.cross(xy, xz, dim=-1), dim=-1) / 2
    vtx_nn_area = torch.zeros_like(v_init[:, 0])
    for i in range(3):
        vtx_nn_area.scatter_add_(0, faces[:, i], area / 3.0)
    radius = torch.sqrt(vtx_nn_area / np.pi)
    # radius = torch.clamp(radius * scale_init_factor, max=max_scale, min=min_scale)
    # ! 2023.11.22, small eps
    radius = torch.clamp(
        radius * scale_init_factor, max=max_scale - 1e-4, min=min_scale + 1e-4
    )
    thickness = radius * thickness_init_factor
    # ! 2023.11.22, small eps
    thickness = torch.clamp(thickness, max=max_scale - 1e-4, min=min_scale + 1e-4)
    radius_logit = s_inv_act(radius)
    thickness_logit = s_inv_act(thickness)
    ret_s = torch.stack([radius_logit, radius_logit, thickness_logit], dim=-1)

    ret_o = torch.ones_like(v_init[:, :1]) * opacity_base_logit
    return ret_q, ret_s, ret_o

def get_on_mesh_init_geo_values(
    template,
    opacity_init_logit, 
    on_mesh_subdivide = 0,
    scale_init_factor = 1.0,
    thickness_init_factor = 0.5, 
    max_scale = 1.0,
    min_scale = 0.0,
    s_inv_act = torch.logit,
):
    v, f = template.get_init_vf()
    x_all, q_all, s_all, o_all = [], [], [], []
    for i in range(len(v)):
        x, mesh = init_xyz_on_mesh(v[i], f, on_mesh_subdivide)
        q, s, o = init_qso_on_mesh(
            mesh,
            scale_init_factor,
            thickness_init_factor,
            max_scale,
            min_scale,
            s_inv_act,
            opacity_init_logit,
        )
        
        x_all.append(x)
        q_all.append(q)
        s_all.append(s)
        o_all.append(o)
    
    x_all = torch.cat(x_all, dim=0)
    q_all = torch.cat(q_all, dim=0)
    s_all = torch.cat(s_all, dim=0)
    o_all = torch.cat(o_all, dim=0)
    return x_all, q_all, s_all, o_all
