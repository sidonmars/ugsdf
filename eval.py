from typing import List, Optional
from omegaconf import OmegaConf
import os
import gc
import time
import json
import wandb
import logging
from trackgs.utils.logging import setup_logging
import argparse
import numpy as np

import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
from trackgs.data.scene_data import SceneData
from trackgs.utils.misc import import_str
from trackgs.models.trainers import TrainerCore
from trackgs.models.video_utils import (
    render_images,
    save_videos,
    render_novel_views
)

logger = logging.getLogger()
current_time = time.strftime("%Y-%m-%d_%H-%M-%S", time.localtime())

@torch.no_grad()
@torch.no_grad()
def do_evaluation(
    step: int = 0,                              #   
    cfg: OmegaConf = None,                      #   
    trainer: TrainerCore = None,               #   
    dataset: SceneData = None,
    args: argparse.Namespace = None,
    render_keys: Optional[List[str]] = None,
    post_fix: str = "",
    log_metrics: bool = True
):
    trainer.set_eval()

    # dataset.test_image_set = dataset.train_image_set
    logger.info("Evaluating Pixels...")
    if dataset.test_image_set is not None and cfg.render.render_test:
        logger.info("Evaluating Test Set Pixels...")
        # dataset.test_image_set = dataset.train_image_set
        #   Render Results for the images.
        render_results = render_images(
            trainer=trainer,
            dataset=dataset.test_image_set,
            compute_metrics=True,
            compute_error_map=cfg.render.vis_error,
            # no vis_indices: render_images indexes the split, not the full dataset
        )
        if log_metrics:
            eval_dict = {k: float(v) for k, v in render_results.items()
                         if isinstance(v, (int, float, np.floating))}
            eval_dict["num_images"] = len(dataset.test_image_set.split_indices)
            logger.info(f"Test set ({eval_dict['num_images']} images) metrics: "
                        + ", ".join(f"{k}={v:.4f}" for k, v in eval_dict.items() if isinstance(v, (int, float))))
            if args.enable_wandb:
                wandb.log(eval_dict)
            test_metrics_file = f"{cfg.log_dir}/metrics{post_fix}/images_test_{current_time}.json"
            with open(test_metrics_file, "w") as f:
                json.dump(eval_dict, f, indent=2)
            logger.info(f"Image evaluation metrics saved to {test_metrics_file}")

        if args.render_video_postfix is None:
            video_output_pth = f"{cfg.log_dir}/iccv{post_fix}/test_set_{step}.mp4"
        else:
            video_output_pth = (
                f"{cfg.log_dir}/iccv{post_fix}/test_set_{step}_{args.render_video_postfix}.mp4"
            )

        vis_frame_dict = save_videos(
            render_results,
            video_output_pth,
            layout=dataset.layout,
            #num_timestamps=dataset.num_test_timesteps,
            num_timestamps=50,
            keys=render_keys,
            num_cams=dataset.pixel_source.num_cams,
            save_seperate_video=cfg.logging.save_seperate_video,
            fps=2,
            verbose=True,
            save_images=True,
            start_idx=0
        )
        if args.enable_wandb:
            for k, v in vis_frame_dict.items():
                wandb.log({"image_rendering/test/" + k: wandb.Image(v)})
        del render_results, vis_frame_dict
        torch.cuda.empty_cache()
    

    # car_id_mask = trainer.models['Vehicles'].point_ids[..., 0] == 3
    # trainer.models['Vehicles']._means[car_id_mask,1]-=5       #   -=x is closer to the screen.
    # trainer.models['Vehicles']._means[car_id_mask,0]+=5       #    
    #   Remove rigid instances
    # trainer.models['Vehicles'].remove_instances([3])

    if cfg.render.render_full:

        logger.info("Evaluating Full Set...")        
        # full-res frames of every output key are held in host RAM per chunk (~0.2 GB per image)
        chunk_len = cfg.render.get("eval_chunk_len", 25)
        full_metrics = []  # (num images, metrics) per chunk
        num_chunks = int(np.ceil(len(dataset.full_image_set.split_indices)/chunk_len))
        num_chunks = min(num_chunks, cfg.render.get("eval_max_chunks", num_chunks))

        for chunk_id in range(num_chunks):
            start_id = chunk_id*chunk_len
            end_id = (chunk_id+1)*chunk_len
            if end_id > len(dataset.full_image_set.split_indices):
                end_id = len(dataset.full_image_set.split_indices)
            vis_indices = dataset.full_image_set.split_indices[start_id:end_id]

            render_results = render_images(
                trainer=trainer,
                dataset=dataset.full_image_set,
                compute_metrics=True,
                compute_error_map=cfg.render.vis_error,
            vis_indices=vis_indices
            )

            full_metrics.append((len(vis_indices), {
                k: float(v) for k, v in render_results.items() if isinstance(v, (int, float, np.floating))
            }))
            if args.render_video_postfix is None:
                video_output_pth = f"{cfg.log_dir}/iccv{post_fix}/full_set_{step}.mp4"
            else:
                video_output_pth = (
                    f"{cfg.log_dir}/iccv{post_fix}/full_set_{step}_{args.render_video_postfix}.mp4"
                )

            print(video_output_pth)
            print(f"START ID: {start_id}")

            vis_frame_dict = save_videos(
                render_results,
                video_output_pth,
                layout=dataset.layout,
                num_timestamps = len(vis_indices),
                #num_timestamps=dataset.num_img_timesteps,
                keys=render_keys,
                num_cams=dataset.pixel_source.num_cams,
                save_seperate_video=cfg.logging.save_seperate_video,
                fps=cfg.render.fps,
                verbose=True,
                start_idx = start_id
            )

            # free the chunk before rendering the next one; keeping all chunks exhausts host RAM
            del render_results, vis_frame_dict
            gc.collect()
            torch.cuda.empty_cache()
        total = sum(n for n, _ in full_metrics)
        avg = {k: sum(n * m[k] for n, m in full_metrics) / total for k in full_metrics[0][1]}
        avg["num_images"] = total
        logger.info(f"Full set ({total} images) metrics: " + ", ".join(f"{k}={v:.4f}" for k, v in avg.items()))
        with open(f"{cfg.log_dir}/metrics_eval/full_set_{step}{post_fix}.json", "w") as f:
            json.dump(avg, f, indent=2)
        
    # render_novel_cfg = cfg.render.get("render_novel", None)
    # render_novel_cfg = None
    # if render_novel_cfg is not None:
    #     logger.info("Rendering novel views...")
    #     render_traj = dataset.get_novel_render_traj(
    #         traj_types=render_novel_cfg.traj_types,
    #         target_frames=render_novel_cfg.get("frames", dataset.frame_num),
    #     )
    #     video_output_dir = f"{cfg.log_dir}/iccv{post_fix}/novel_{step}"
    #     if not os.path.exists(video_output_dir):
    #         os.makedirs(video_output_dir)
        
    #     for traj_type, traj in render_traj.items():
    #         # Prepare rendering data
    #         render_data = dataset.prepare_novel_view_render_data(traj)
            
    #         # Render and save video
    #         save_path = os.path.join(video_output_dir, f"{traj_type}.mp4")
    #         render_novel_views(
    #             trainer, render_data, save_path,
    #             fps=render_novel_cfg.get("fps", cfg.render.fps)
    #         )
    #         logger.info(f"Saved novel view video for trajectory type: {traj_type} to {save_path}")
            
def main(args):
    log_dir = os.path.dirname(args.resume_from)
    cfg = OmegaConf.load(os.path.join(log_dir, "config.yaml"))
    cfg = OmegaConf.merge(cfg, OmegaConf.from_cli(args.opts))
    args.enable_wandb = False
    for folder in ["videos_eval", "metrics_eval"]:
        os.makedirs(os.path.join(log_dir, folder), exist_ok=True)
    setup_logging(output=log_dir, level=logging.INFO, time_string=current_time)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # build dataset
    dataset = SceneData(data_cfg=cfg.data)

    # setup trainer
    trainer = import_str(cfg.trainer.type)(
        **cfg.trainer,
        num_timesteps=dataset.num_img_timesteps,
        model_config=cfg.model,
        num_train_images=len(dataset.train_image_set),
        num_full_images=len(dataset.full_image_set),
        test_set_indices=dataset.test_timesteps,
        scene_aabb=dataset.get_aabb().reshape(2, 3),
        device=device
    )
    
    # Resume from checkpoint
    trainer.resume_from_checkpoint(
        ckpt_path=args.resume_from,
        load_only_model=True
    )
    logger.info(
        f"Resuming training from {args.resume_from}, starting at step {trainer.step}"
    )

    print(f"args.resume_from: {args.resume_from}")
    print(f"Done loading checkpoints.")

    if args.enable_viewer:
        # a simple viewer for background visualization
        trainer.init_viewer(port=args.viewer_port)
    
    # define render keys
    render_keys = [
        "gt_rgbs",
        "rgbs",
        # "Static_rgbs",
        # "Vehicles_rgbs",
        # "Deformables_rgbs",
        # "People_rgbs",
        "depths",
        # "Static_depths",
        # "Vehicles_depths",
        # "Deformables_depths",
        # "People_depths"
        # "mask",
        # "rgb_sky"
    ]
    # if cfg.render.vis_lidar:
    #     render_keys.insert(0, "lidar_on_images")
    # if cfg.render.vis_sky:
    #     render_keys += ["rgb_sky_blend", "rgb_sky"]
    # if cfg.render.vis_error:
    #     render_keys.insert(render_keys.index("rgbs") + 1, "rgb_error_maps")
    
    if args.save_catted_videos:
        cfg.logging.save_seperate_video = True
    cfg.logging.save_seperate_video = True

    do_evaluation(
        step=trainer.step,
        cfg=cfg,
        trainer=trainer,
        dataset=dataset,
        render_keys=render_keys,
        args=args,
        post_fix="_eval"
    )
    
    # if args.enable_viewer:
    #     print("Viewer running... Ctrl+C to exit.")
    #     time.sleep(1000000)

if __name__ == "__main__":
    parser = argparse.ArgumentParser("Train Gaussian Splatting for a single scene")    
    # eval
    parser.add_argument("--resume_from", default=None, help="path to checkpoint to resume from", type=str, required=True)
    parser.add_argument("--render_video_postfix", type=str, default=None, help="an optional postfix for video")    
    parser.add_argument("--save_catted_videos", type=bool, default=False, help="visualize lidar on image")
    
    # viewer
    parser.add_argument("--enable_viewer", action="store_true", help="enable viewer")
    parser.add_argument("--viewer_port", type=int, default=8080, help="viewer port")
        
    # misc
    parser.add_argument("opts", help="Modify config options using the command-line", default=None, nargs=argparse.REMAINDER)
    
    args = parser.parse_args()
    main(args)