"""Project a velodyne point cloud into the camera image and build a depth map.

The one geometric step that makes camera + LiDAR fusion possible: take the raw
64-beam cloud, drop it through the composed velodyne->image matrix, keep the
points that fall in front of the camera and inside the frame, and paint their
camera-frame depth into an image-sized map. That map is the 4th channel the
detector fuses with RGB.
"""

from pathlib import Path

import numpy as np

from kitti_calib import Kitti_Calibration


def load_velodyne_bin(path: str | Path) -> np.ndarray:
    """Load a KITTI ``velodyne/*.bin`` cloud as an (N, 4) array (x, y, z, intensity)."""
    return np.fromfile(str(path), dtype=np.float32).reshape(-1, 4)


def project_velo_to_image(points_velo: np.ndarray, calib: Kitti_Calibration):
    """Project velodyne points to pixels.

    Returns the pixel coordinates ``uv`` (M, 2) and matching camera-frame depth
    ``depth`` (M,) for the M points that sit in front of the camera, before any
    image-bounds test.
    """
    xyz = points_velo[:, :3]
    homogeneous = np.concatenate([xyz, np.ones((xyz.shape[0], 1), dtype=np.float32)], axis=1)
    projected = homogeneous @ calib.velo_to_image.T          # (N, 3)

    depth = projected[:, 2]
    in_front = depth > 1e-3
    projected, depth = projected[in_front], depth[in_front]
    uv = projected[:, :2] / depth[:, None]
    return uv, depth


def build_sparse_depth_map(
    points_velo: np.ndarray,
    calib: Kitti_Calibration,
    image_hw: tuple[int, int],
    max_depth_m: float = 80.0,
    dilation: int = 0,
) -> np.ndarray:
    """Paint projected LiDAR depth into an (H, W) map, normalised to [0, 1].

    Empty pixels stay 0. Nearer returns win when several land on one pixel so an
    object's front surface is not overwritten by the ground behind it.
    """
    height, width = image_hw
    uv, depth = project_velo_to_image(points_velo=points_velo, calib=calib)

    u = np.round(uv[:, 0]).astype(np.int64)
    v = np.round(uv[:, 1]).astype(np.int64)
    inside = (u >= 0) & (u < width) & (v >= 0) & (v < height) & (depth < max_depth_m)
    u, v, depth = u[inside], v[inside], depth[inside]

    depth_map = np.zeros((height, width), dtype=np.float32)
    order = np.argsort(-depth)                    # far first, so near overwrites
    depth_map[v[order], u[order]] = depth[order]

    if dilation > 0:
        depth_map = _dilate_max(depth_map=depth_map, radius=dilation)

    return np.clip(depth_map / max_depth_m, 0.0, 1.0)


def _dilate_max(depth_map: np.ndarray, radius: int) -> np.ndarray:
    """Grow each non-zero depth pixel into a (2r+1) square via a rolled max."""
    grown = depth_map.copy()
    for dv in range(-radius, radius + 1):
        for du in range(-radius, radius + 1):
            if dv == 0 and du == 0:
                continue
            grown = np.maximum(grown, np.roll(np.roll(depth_map, dv, axis=0), du, axis=1))
    return grown
