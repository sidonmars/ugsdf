# ugsdf implementation


## Requirements

`torch`, `torchvision`, `gsplat`, `nvdiffrast`, `kornia`, `torchmetrics`, `pytorch_msssim`, `omegaconf`, `numpy`,
`scipy`, `scikit-image`, `scikit-learn`, `opencv-python`, `imageio`, `Pillow`, `matplotlib`, `trimesh`, `open3d`,
`tqdm`, `viser`, `nerfview`, `wandb`

## Inputs

Waymo sequence 023, ready to run (code, data, annotator masks and track file in this layout, 1.6 GB):
[download](https://drive.google.com/file/d/1P6VuwKXyuOSS-nZ1CHA_Wp88iTiPf0MT/view?usp=sharing).

Paths are relative to this folder and set in `configs/tracks_window.yaml` and `configs/datasets/waymo/3cams.yaml`.

| Path | Content |
|---|---|
| `data/waymo/processed/training/<seq>/` | Processed Waymo sequence: `images/`, `lidar/`, `intrinsics/`, `extrinsics/`, `ego_pose/`, `instances/` (3D boxes), `sky_masks/`, `dynamic_masks/` |
| `data/annotator_masks/<seq>/masks_npz/masks_index.json` | Annotated instances that get a node |
| `inputs/waymo_<seq>/point_tracks_*.npz` | People: rest mesh and point tracks (`model.People.ctrl.tracks_path`) |

The track file holds, for H people, P tracked points and F frames:

| Key | Shape | Content |
|---|---|---|
| `person_true_id` | (H,) | Annotation id of each person, as in `instances/instances_info.json` |
| `person_dataset_id` | (H,) | Dataset instance index |
| `canonical_full` | (H, V, 3) | Rest mesh vertices; Gaussians start on these |
| `faces` | (M, 3) | Mesh faces |
| `vertex_ids` | (P,) | Mesh vertex of each tracked point, in farthest-point order |
| `canonical` | (H, P, 3) | Rest positions of the tracked points |
| `tracks_world` | (F, H, P, 3) | World position of every tracked point per frame (NaN where absent) |
| `present` | (F, H) | Person is in the scene at that frame |
| `frame_is_test` | (F,) | Held-out frame |

## Train

    python train.py --config_file configs/tracks_window.yaml --run_name tracks_window_023

Output goes to `work_dirs/trackgs/<run_name>/`. Config values can be overridden on the command line, for example
`data.scene_idx=23 model.People.ctrl.tracks_path=inputs/waymo_023/point_tracks_3445.npz`.

## Eval

Held-out PSNR over the whole image, the person masks and the vehicle masks:

    python eval_heldout.py work_dirs/trackgs/tracks_window_023 --modes cubic

Full re-render and metrics:

    python eval.py --resume_from work_dirs/trackgs/tracks_window_023/checkpoint_final.pth
