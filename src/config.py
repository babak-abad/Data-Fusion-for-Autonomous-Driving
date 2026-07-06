"""Shared configuration for the KITTI camera + LiDAR early-fusion detector.

One place for the class map, the sensor / projection constants, the training
hyper-parameters, and every dataset path, layout name and checkpoint filename the
pipeline uses, so ``src/`` and the article tooling never hard-code a value inline.
"""

from dataclasses import dataclass, field
import os
from pathlib import Path


# --- Classes ---------------------------------------------------------------
# KITTI labels we keep, mapped onto three foreground classes. Index 0 is the
# background that torchvision's detector reserves, so the foreground ids start
# at 1. ``DontCare`` / ``Misc`` and anything not listed here is dropped.
KITTI_LABEL_MAP: dict[str, str] = {
    "Car": "Car",
    "Van": "Car",
    "Truck": "Car",
    "Pedestrian": "Pedestrian",
    "Person_sitting": "Pedestrian",
    "Cyclist": "Cyclist",
}

CLASS_NAMES: tuple[str, ...] = ("__background__", "Car", "Pedestrian", "Cyclist")
CLASS_TO_ID: dict[str, int] = {name: i for i, name in enumerate(CLASS_NAMES)}

# Box colours (RGB) per foreground class id, used when drawing detections.
CLASS_COLORS: dict[int, tuple[int, int, int]] = {
    1: (46, 204, 113),      # Car        - green
    2: (231, 76, 60),       # Pedestrian - red
    3: (52, 152, 219),      # Cyclist    - blue
}


# --- Dataset location & KITTI on-disk layout -------------------------------
# Local datasets live under ``data/`` (git-ignored): the synthetic demo scene is
# generated into SYNTHETIC_DIR; a real KITTI download goes in KITTI_DIR.
DATA_DIR: Path = Path("data")
SYNTHETIC_DIR: Path = DATA_DIR / "synthetic"
KITTI_DIR: Path = DATA_DIR / "kitti"
KITTI_SPLIT: str = "training"           # the labelled split we train / evaluate on

# Standard KITTI object-detection folders and their file extensions.
IMAGE_DIR, IMAGE_EXT = "image_2", ".png"
VELODYNE_DIR, VELODYNE_EXT = "velodyne", ".bin"
CALIB_DIR, CALIB_EXT = "calib", ".txt"
LABEL_DIR, LABEL_EXT = "label_2", ".txt"


@dataclass
class Fusion_Config:
    # Foreground classes + 1 background slot.
    num_classes: int = len(CLASS_NAMES)

    # Fused input has 4 channels: R, G, B and a projected-LiDAR depth map.
    in_channels: int = 4

    # LiDAR depth (metres) is scaled to [0, 1] by this cap before it becomes the
    # 4th channel; points farther than this are clipped.
    max_depth_m: float = 80.0

    # Optional dilation (pixels) applied to the sparse projected-depth map so a
    # single-beam return covers a small disc instead of one pixel.
    depth_dilation: int = 3

    # Training.
    batch_size: int = 2
    num_epochs: int = 6
    learning_rate: float = 5e-3
    weight_decay: float = 5e-4
    momentum: float = 0.9
    score_threshold: float = 0.5

    # Evaluation: IoU a prediction needs to reach to count as a true positive.
    eval_iou_threshold: float = 0.5

    # A fixed train/val split of the labelled frames (test labels are not public).
    val_fraction: float = 0.2
    seed: int = 0

    # Checkpoints.
    checkpoint_dir: Path = field(default_factory=lambda: Path("checkpoints"))
    fusion_checkpoint_name: str = "fusion_detector.pt"
    baseline_checkpoint_name: str = "rgb_baseline.pt"

    @property
    def fusion_checkpoint(self) -> Path:
        return self.checkpoint_dir / self.fusion_checkpoint_name

    @property
    def baseline_checkpoint(self) -> Path:
        return self.checkpoint_dir / self.baseline_checkpoint_name


def default_config() -> Fusion_Config:
    return Fusion_Config()


def resolve_device():
    """Pick CUDA when available, else the CPU - the single place for the choice."""
    import torch
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def kitti_root() -> Path:
    """Resolve the KITTI dataset root from KITTI_ROOT (env / .env), else KITTI_DIR."""
    root = os.environ.get("KITTI_ROOT")
    return Path(root) if root else KITTI_DIR


def resolve_data_root(cli_root: str | None = None) -> Path:
    """Frames come from --root, then $KITTI_ROOT/<split>, then the synthetic scene."""
    if cli_root:
        return Path(cli_root)
    kitti_split = kitti_root() / KITTI_SPLIT
    if (kitti_split / IMAGE_DIR).is_dir():
        return kitti_split
    return SYNTHETIC_DIR
