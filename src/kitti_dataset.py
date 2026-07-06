"""KITTI object-detection dataset that yields fused RGB-D tensors + 2D boxes.

Reads the standard KITTI layout ``training/{image_2,velodyne,calib,label_2}`` and
returns, per frame, a 4-channel tensor (RGB + projected-LiDAR depth) and a
torchvision-style target ``{boxes, labels}``. The synthetic scene the article
renders is written in exactly this layout, so the same class loads both.
"""

from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from config import (
    Fusion_Config, CLASS_TO_ID, KITTI_LABEL_MAP,
    IMAGE_DIR, IMAGE_EXT, VELODYNE_DIR, VELODYNE_EXT,
    CALIB_DIR, CALIB_EXT, LABEL_DIR, LABEL_EXT,
)
from kitti_calib import parse_calib_file
from lidar_projection import build_sparse_depth_map, load_velodyne_bin


def list_frame_ids(root: str | Path) -> list[str]:
    """Frame ids (``000000`` ...) that have an image, a cloud, calib and a label."""
    root = Path(root)
    ids = []
    for image_path in sorted((root / IMAGE_DIR).glob(f"*{IMAGE_EXT}")):
        frame = image_path.stem
        if all((root / sub / f"{frame}{ext}").exists()
               for sub, ext in ((VELODYNE_DIR, VELODYNE_EXT), (CALIB_DIR, CALIB_EXT),
                                (LABEL_DIR, LABEL_EXT))):
            ids.append(frame)
    return ids


def split_frame_ids(ids: list[str], val_fraction: float, seed: int):
    """Deterministic train/val split of the labelled frames."""
    order = np.random.default_rng(seed).permutation(len(ids))
    cut = int(round(len(ids) * (1.0 - val_fraction)))
    train = [ids[i] for i in order[:cut]]
    val = [ids[i] for i in order[cut:]]
    return train, val


def _parse_labels(path: Path):
    """Read KITTI ``label_2/*.txt`` -> (boxes xyxy, class ids), keeping mapped classes."""
    boxes, labels = [], []
    for line in path.read_text().splitlines():
        parts = line.split()
        if not parts:
            continue
        name = KITTI_LABEL_MAP.get(parts[0])
        if name is None:
            continue
        x1, y1, x2, y2 = (float(v) for v in parts[4:8])
        if x2 <= x1 or y2 <= y1:
            continue
        boxes.append([x1, y1, x2, y2])
        labels.append(CLASS_TO_ID[name])
    return boxes, labels


class Kitti_Fusion_Dataset(Dataset):
    def __init__(self, root: str | Path, frame_ids: list[str], config: Fusion_Config,
                 in_channels: int = 4):
        self.root = Path(root)
        self.frame_ids = frame_ids
        self.config = config
        self.in_channels = in_channels

    def __len__(self) -> int:
        return len(self.frame_ids)

    def __getitem__(self, index: int):
        frame = self.frame_ids[index]
        rgb = np.asarray(Image.open(self.root / IMAGE_DIR / f"{frame}{IMAGE_EXT}").convert("RGB"),
                         dtype=np.float32) / 255.0             # (H, W, 3)
        height, width = rgb.shape[:2]
        channels = [torch.from_numpy(rgb.transpose(2, 0, 1))]

        if self.in_channels == 4:
            calib = parse_calib_file(path=self.root / CALIB_DIR / f"{frame}{CALIB_EXT}")
            cloud = load_velodyne_bin(path=self.root / VELODYNE_DIR / f"{frame}{VELODYNE_EXT}")
            depth = build_sparse_depth_map(
                points_velo=cloud, calib=calib, image_hw=(height, width),
                max_depth_m=self.config.max_depth_m, dilation=self.config.depth_dilation,
            )
            channels.append(torch.from_numpy(depth)[None])     # (1, H, W)

        image = torch.cat(channels, dim=0)                     # (C, H, W)

        boxes, labels = _parse_labels(path=self.root / LABEL_DIR / f"{frame}{LABEL_EXT}")
        target = {
            "boxes": torch.as_tensor(boxes, dtype=torch.float32).reshape(-1, 4),
            "labels": torch.as_tensor(labels, dtype=torch.int64),
            "image_id": torch.tensor([index]),
        }
        return image, target


def collate_fusion(batch):
    """Detection collate: keep images and targets as parallel lists/tuples."""
    images, targets = zip(*batch)
    return list(images), list(targets)
