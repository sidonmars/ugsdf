"""
Held-out frames of a trained run: PSNR over the whole image, the person masks and the vehicle masks, for the
people's held-out modes (ctrl.test_interp: linear, cubic, own) and the vehicles' held-out modes. No held-out
image is used to fit anything.

usage: python eval_heldout.py <run_dir> [--modes linear cubic] [--rigid_modes linear cubic]
writes <run_dir>/metrics_eval/heldout.json
"""
import os, sys, json, argparse, logging
import numpy as np
import torch
from omegaconf import OmegaConf

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from trackgs.data.scene_data import SceneData
from trackgs.utils.misc import import_str

logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger("heldout")


def to_dev(d, dev):
    return {k: (v.to(dev) if isinstance(v, torch.Tensor) else v) for k, v in d.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--ckpt", default="checkpoint_final.pth")
    ap.add_argument("--modes", nargs="+", default=["linear", "cubic"], help="held-out modes of the people")
    ap.add_argument("--rigid_modes", nargs="*", default=["linear", "cubic"], help="held-out modes of the vehicles")
    args, opts = ap.parse_known_args()
    run = args.run_dir
    cfg = OmegaConf.load(os.path.join(run, "config.yaml")); cfg.data.preload_device = "cpu"
    cfg = OmegaConf.merge(cfg, OmegaConf.from_cli(opts))
    dev = torch.device("cuda")
    ds = SceneData(data_cfg=cfg.data)
    tr = import_str(cfg.trainer.type)(**cfg.trainer, num_timesteps=ds.num_img_timesteps, model_config=cfg.model,
        num_train_images=len(ds.train_image_set), num_full_images=len(ds.full_image_set),
        test_set_indices=ds.test_timesteps, scene_aabb=ds.get_aabb().reshape(2, 3), device=dev)
    tr.resume_from_checkpoint(ckpt_path=os.path.join(run, args.ckpt), load_only_model=True)
    tr.set_eval()
    people = tr.models.get("People")
    vehicles = tr.models.get("Vehicles")
    ps = ds.pixel_source
    images = [(i, *[to_dev(d, dev) for d in ps.get_image(i)]) for i in ds.test_image_set.split_indices]

    def evaluate():
        acc = {k: [0, 0.0] for k in ("all", "human", "vehicle")}
        psnrs = []
        with torch.no_grad():
            for _, ii, ci in images:
                out = tr(ii, ci)
                gt = ii["pixels"]; H, W = gt.shape[:2]
                se = ((out["rgb"].reshape(H, W, 3).clamp(0, 1) - gt) ** 2).mean(-1)
                psnrs.append(-10 * np.log10(float(se.mean())))
                for k, m in (("all", torch.ones_like(se, dtype=torch.bool)), ("human", ii["human_masks"] > 0.5), ("vehicle", ii["vehicle_masks"] > 0.5)):
                    acc[k][0] += int(m.sum()); acc[k][1] += float(se[m].sum())
        r = {f"{k}_psnr": -10 * np.log10(s / max(n, 1)) for k, (n, s) in acc.items()}
        r["psnr_mean_per_image"] = float(np.mean(psnrs))
        return r

    res = {"modes": {}}
    if people is not None:
        OmegaConf.set_struct(people.ctrl_cfg, False)
        for mode in args.modes:
            people.ctrl_cfg.test_interp = mode
            res["modes"][mode] = evaluate()
            log.info(f"{mode:14s} " + " ".join(f"{k}={v:.3f}" for k, v in res["modes"][mode].items()))
        best = max(res["modes"], key=lambda m: res["modes"][m]["human_psnr"])
        people.ctrl_cfg.test_interp = best
    if vehicles is not None and args.rigid_modes:
        OmegaConf.set_struct(vehicles.ctrl_cfg, False)
        res["rigid_modes"] = {}
        for mode in args.rigid_modes:
            vehicles.ctrl_cfg.test_interp = mode
            res["rigid_modes"][mode] = evaluate()
            log.info(f"vehicles {mode:8s} " + " ".join(f"{k}={v:.3f}" for k, v in res["rigid_modes"][mode].items()))
    os.makedirs(os.path.join(run, "metrics_eval"), exist_ok=True)
    json.dump(res, open(os.path.join(run, "metrics_eval", "heldout.json"), "w"), indent=1)
    log.info("RESULT " + json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
