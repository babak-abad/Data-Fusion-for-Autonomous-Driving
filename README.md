# Camera + LiDAR Fusion on KITTI

A minimal, runnable **camera + LiDAR early-fusion** 2D object detector for autonomous
driving, built on [KITTI](https://www.cvlibs.net/datasets/kitti/). It projects a single
64-beam Velodyne scan onto the single left colour camera, stacks the result into a
4-channel **RGB-D** image, and fine-tunes a COCO-pretrained Faster R-CNN
(MobileNetV3-FPN) on it — then measures the gain over a camera-only baseline.

Everything runs with **one camera and one LiDAR**, starts from pretrained weights, and
trains in minutes on a single GPU.

## Layout

```
src/
  config.py           shared config: class map, projection + training constants
  kitti_calib.py      parse KITTI calib; compose the velodyne -> image matrix
  lidar_projection.py project a cloud to the image; build the sparse depth map
  kitti_dataset.py    KITTI-format dataset -> 4-channel RGB-D tensor + 2D boxes
  fusion_model.py     COCO Faster R-CNN with a 3->4 channel stem + KITTI head
  train.py            transfer-learning loop (fusion or --rgb-only baseline)
  evaluate.py         AP@0.5 / AP@0.75, fusion vs baseline
  infer.py            run a checkpoint on one frame and draw the boxes
  make_demo_scene.py  write a self-contained KITTI-format demo dataset (no download)
```

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate                 # Windows
pip install -r requirements.txt

# NVIDIA GPU (recommended): install the CUDA build instead
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

## Data

**Option A — real KITTI.** Download the object-detection data (registered, ~12 GB) from
the [KITTI website](https://www.cvlibs.net/datasets/kitti/eval_object.php) and lay it out
as `training/{image_2,velodyne,calib,label_2}`. Copy `.env.example` to `.env` and set
`KITTI_ROOT` to that folder.

**Option B — no download.** Generate a compact synthetic dataset written in the exact
KITTI layout, so the whole pipeline runs anywhere:

```bash
python src/make_demo_scene.py          # -> data/synthetic/
```

The training scripts pick `KITTI_ROOT/training` when it exists, else `data/synthetic`.

## Usage

```bash
python src/train.py                 # RGB-D fusion   -> checkpoints/fusion_detector.pt
python src/train.py --rgb-only      # RGB baseline   -> checkpoints/rgb_baseline.pt
python src/evaluate.py              # AP@0.5 / AP@0.75 for both
python src/infer.py --frame 000003  # draw boxes for one frame
```

Useful flags: `--epochs`, `--subset N` (cap frames for a quick run), `--root PATH`.

## Results (demo scene, 200 frames, 160/40 split, 6 epochs)

| Model             | AP@0.5 (Car) | AP@0.75 (Car) |
|-------------------|:------------:|:-------------:|
| RGB-only baseline |    0.862     |     0.633     |
| RGB-D fusion      |  **0.904**   |   **0.773**   |

Adding the LiDAR depth channel helps most at the stricter IoU threshold — depth sharpens
localisation and recovers low-contrast objects a camera-only model misses. This is
input-level fusion; deeper feature-level or bird's-eye-view fusion trades simplicity for
larger gains.

## Attribution & licensing

See [RESOURCES.md](RESOURCES.md) for every dataset and library with its license.
**KITTI is CC BY-NC-SA 3.0 — non-commercial (research/education only).** Do not use KITTI,
or images derived from it, on a commercial page.
