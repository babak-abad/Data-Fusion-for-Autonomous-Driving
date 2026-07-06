"""Parse a KITTI calibration file and build the single velodyne -> image matrix.

KITTI stores each frame's calibration as ``calib/NNNNNN.txt`` with rows ``P0..P3``
(the 3x4 camera projection matrices), ``R0_rect`` (3x3 rectifying rotation) and
``Tr_velo_to_cam`` (3x4 velodyne -> reference-camera rigid transform). A LiDAR
point ``x_velo`` lands in the left colour image (camera 2) at

    [u w, v w, w]^T = P2 . R0_rect . Tr_velo_to_cam . [x_velo, 1]^T

This module reads those pieces and collapses them into one 3x4 matrix.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class Kitti_Calibration:
    p2: np.ndarray            # (3, 4) left colour camera projection
    r0_rect: np.ndarray       # (4, 4) rectifying rotation, homogeneous
    tr_velo_to_cam: np.ndarray  # (4, 4) velodyne -> reference camera, homogeneous

    @property
    def velo_to_image(self) -> np.ndarray:
        """The composed (3, 4) matrix that projects velodyne points to pixels."""
        return self.p2 @ self.r0_rect @ self.tr_velo_to_cam


def _to_homogeneous(matrix: np.ndarray) -> np.ndarray:
    """Embed a 3x3 or 3x4 matrix in a 4x4 homogeneous transform."""
    out = np.eye(4, dtype=np.float32)
    rows, cols = matrix.shape
    out[:rows, :cols] = matrix
    return out


def parse_calib_file(path: str | Path) -> Kitti_Calibration:
    """Read a KITTI ``calib/*.txt`` file into a Kitti_Calibration."""
    values: dict[str, np.ndarray] = {}
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if not line or ":" not in line:
            continue
        key, raw = line.split(":", 1)
        values[key.strip()] = np.array([float(v) for v in raw.split()], dtype=np.float32)

    p2 = values["P2"].reshape(3, 4)
    r0_rect = _to_homogeneous(matrix=values["R0_rect"].reshape(3, 3))
    tr_velo_to_cam = _to_homogeneous(matrix=values["Tr_velo_to_cam"].reshape(3, 4))
    return Kitti_Calibration(p2=p2, r0_rect=r0_rect, tr_velo_to_cam=tr_velo_to_cam)


def write_calib_file(path: str | Path, calib: Kitti_Calibration) -> None:
    """Write a Kitti_Calibration back out in the KITTI ``calib/*.txt`` format.

    Used by the article's synthetic-scene tooling to emit KITTI-shaped calibration
    so the exact same parser and projection code run on it.
    """
    def _row(name: str, matrix: np.ndarray) -> str:
        return name + ": " + " ".join(f"{v:.6e}" for v in matrix.reshape(-1))

    lines = [
        _row("P0", calib.p2), _row("P1", calib.p2),
        _row("P2", calib.p2), _row("P3", calib.p2),
        _row("R0_rect", calib.r0_rect[:3, :3]),
        _row("Tr_velo_to_cam", calib.tr_velo_to_cam[:3, :4]),
        _row("Tr_imu_to_velo", np.eye(4, dtype=np.float32)[:3, :4]),
    ]
    Path(path).write_text("\n".join(lines) + "\n")
