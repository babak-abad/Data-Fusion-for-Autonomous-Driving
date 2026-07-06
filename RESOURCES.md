# Resources & Attribution

Every dataset and library this project builds on, with its license. This file is the
attribution source of truth and mirrors the companion article's Resources list.

> **The figures in the article are original renders of a synthetic scene generated in
> code (`src/make_demo_scene.py`), not KITTI imagery**, so no dataset license restricts
> their reuse. The synthetic scene only imitates the KITTI *format* and calibration
> convention.

## Datasets

- **KITTI** — Geiger, Lenz & Urtasun, *Are We Ready for Autonomous Driving? The KITTI
  Vision Benchmark Suite*, CVPR 2012. Dataset released under **CC BY-NC-SA 3.0 —
  non-commercial**, research/education only. ⚠️ Do not use KITTI or images derived from
  it on a commercial page. https://www.cvlibs.net/datasets/kitti/
- **COCO** — Lin et al., *Microsoft COCO: Common Objects in Context*, ECCV 2014. Source of
  the pretrained detector weights; annotations under CC BY 4.0, images per Flickr terms.
  https://cocodataset.org

## Models & methods

- **Faster R-CNN** — Ren et al., *Towards Real-Time Object Detection with Region Proposal
  Networks*, NeurIPS 2015. https://arxiv.org/abs/1506.01497
- **MobileNetV3** — Howard et al., *Searching for MobileNetV3*, ICCV 2019.
  https://arxiv.org/abs/1905.02244
- **FPN** — Lin et al., *Feature Pyramid Networks for Object Detection*, CVPR 2017.
  https://arxiv.org/abs/1612.03144

## Libraries

- **PyTorch** — Paszke et al., NeurIPS 2019 (BSD-3-Clause style). https://pytorch.org
- **torchvision** — models, weights & transforms (BSD-3-Clause).
  https://github.com/pytorch/vision
- **NumPy** — Harris et al., *Array Programming with NumPy*, Nature 2020 (BSD-3-Clause).
  https://numpy.org
- **Matplotlib** — J. D. Hunter, CiSE 2007 (Matplotlib license, BSD-style).
  https://matplotlib.org
- **Pillow** (PIL fork) — image I/O (HPND / MIT-CMU license). https://python-pillow.org
