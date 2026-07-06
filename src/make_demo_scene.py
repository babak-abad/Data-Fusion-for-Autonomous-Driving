"""Generate a small, self-contained KITTI-format demo dataset.

KITTI itself is a registered ~12 GB download, so this writes a compact synthetic
stand-in in the *exact* KITTI layout

    data/synthetic/{image_2, velodyne, calib, label_2}/NNNNNN.{png,bin,txt,txt}

which ``kitti_dataset.py`` and the projection code load unchanged, through the
real P2 . R0_rect . Tr_velo_to_cam calibration chain. It lets anyone run and
train the whole camera + LiDAR pipeline end to end without the download; point
``KITTI_ROOT`` at the real dataset and the identical code trains on that instead.

The scene is deliberately built so LiDAR helps: a fraction of the cars are
painted close to the road colour (hard for an RGB detector) but always stand out
in depth. Run from the project root:  python src/make_demo_scene.py
"""

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from config import (
    SYNTHETIC_DIR, IMAGE_DIR, IMAGE_EXT, VELODYNE_DIR, VELODYNE_EXT,
    CALIB_DIR, CALIB_EXT, LABEL_DIR, LABEL_EXT,
)
from kitti_calib import Kitti_Calibration, write_calib_file

ROOT = Path(__file__).resolve().parent.parent

IMAGE_W, IMAGE_H = 640, 192
FX = FY = 380.0
CX, CY = 320.0, 95.0                 # principal point; CY is the horizon row
CAM_HEIGHT = 1.6                     # camera / LiDAR height above the road (m)

# velodyne (x fwd, y left, z up) -> camera (x right, y down, z fwd)
R_VELO_TO_CAM = np.array([[0, -1, 0], [0, 0, -1], [1, 0, 0]], dtype=np.float32)

# Realistic muted car colours; the road-grey one is deliberately low-contrast so
# an RGB detector struggles with it while LiDAR still sees it.
CAR_COLORS = [
    (192, 194, 198), (118, 122, 128), (66, 70, 78), (34, 36, 42), (222, 224, 228),
    (120, 44, 48), (40, 56, 96), (46, 72, 60), (150, 140, 120), (92, 32, 44),
]
LOW_CONTRAST_COLOR = (100, 100, 104)


def camera_calib() -> Kitti_Calibration:
    p2 = np.array([[FX, 0, CX, 0], [0, FY, CY, 0], [0, 0, 1, 0]], dtype=np.float32)
    tr = np.eye(4, dtype=np.float32)
    tr[:3, :3] = R_VELO_TO_CAM
    return Kitti_Calibration(p2=p2, r0_rect=np.eye(4, dtype=np.float32), tr_velo_to_cam=tr)


def project_cam(points_cam: np.ndarray) -> np.ndarray:
    """Project (N, 3) camera-frame points to (N, 2) pixels with the P2 intrinsics."""
    u = FX * points_cam[:, 0] / points_cam[:, 2] + CX
    v = FY * points_cam[:, 1] / points_cam[:, 2] + CY
    return np.stack([u, v], axis=1)


def cam_to_velo(points_cam: np.ndarray) -> np.ndarray:
    """Rotate camera-frame points back into the velodyne frame (t = 0)."""
    return points_cam @ R_VELO_TO_CAM               # inverse rotation is the transpose applied on the right


def sample_cars(rng: np.random.Generator) -> list[dict]:
    cars = []
    for _ in range(rng.integers(1, 5)):
        depth = float(rng.uniform(7.0, 45.0))
        lateral = float(np.clip(rng.uniform(-0.35, 0.35) * depth, -6.0, 6.0))
        low_contrast = rng.random() < 0.4
        base = np.array(LOW_CONTRAST_COLOR if low_contrast
                        else CAR_COLORS[rng.integers(len(CAR_COLORS))])
        cars.append({
            "x": lateral, "z": depth,
            "w": float(rng.uniform(1.5, 1.9)),
            "h": float(rng.uniform(1.35, 1.6)),
            "l": float(rng.uniform(3.6, 4.6)),
            "color": np.asarray(base, dtype=np.float32),
            "low_contrast": low_contrast,
        })
    return sorted(cars, key=lambda c: -c["z"])       # far first, so near draws on top


def car_corners_cam(car: dict) -> np.ndarray:
    """The 8 cuboid corners of a car in the camera frame."""
    x0, x1 = car["x"] - car["w"] / 2, car["x"] + car["w"] / 2
    yb, yt = CAM_HEIGHT, CAM_HEIGHT - car["h"]
    z0, z1 = car["z"] - car["l"] / 2, car["z"] + car["l"] / 2
    return np.array([
        [x0, yb, z0], [x1, yb, z0], [x1, yt, z0], [x0, yt, z0],   # near face
        [x0, yb, z1], [x1, yb, z1], [x1, yt, z1], [x0, yt, z1],   # far face
    ], dtype=np.float32)


def render_rgb(cars: list[dict]) -> Image.Image:
    """Paint a simple perspective driving scene: sky, road, lane lines and cars."""
    rows = np.arange(IMAGE_H)[:, None]
    sky_t = np.clip((rows / CY), 0, 1)
    sky = (1 - sky_t) * np.array([135, 206, 235]) + sky_t * np.array([206, 221, 235])
    road_t = np.clip((rows - CY) / (IMAGE_H - CY), 0, 1)
    road = (1 - road_t) * np.array([70, 70, 76]) + road_t * np.array([120, 120, 126])
    canvas = np.where(rows < CY, sky, road)                 # (H, 3)
    rgb = np.broadcast_to(canvas[:, None, :], (IMAGE_H, IMAGE_W, 3))
    image = Image.fromarray(rgb.astype(np.uint8).copy())
    draw = ImageDraw.Draw(image)

    for lane_x, color in ((0.0, (235, 235, 235)), (-3.5, (200, 200, 120)), (3.5, (200, 200, 120))):
        zs = np.linspace(6, 60, 60)
        pts = project_cam(np.stack([np.full_like(zs, lane_x), np.full_like(zs, CAM_HEIGHT), zs], 1))
        for i in range(0, len(pts) - 1, 2):            # dashed
            draw.line([tuple(pts[i]), tuple(pts[i + 1])], fill=color, width=2)

    for car in cars:
        _draw_car(draw=draw, car=car)
    return image


def _draw_car(draw: ImageDraw.ImageDraw, car: dict) -> None:
    uv = project_cam(car_corners_cam(car=car))
    base = car["color"]
    side_idx = (0, 3, 7, 4) if car["x"] >= 0 else (1, 2, 6, 5)
    faces = [
        (side_idx, 0.7), ((3, 2, 6, 7), 1.15), ((0, 1, 2, 3), 1.0),   # side, roof, near
    ]
    for idx, shade in faces:
        color = tuple(np.clip(base * shade, 0, 255).astype(int).tolist())
        draw.polygon([tuple(uv[i]) for i in idx], fill=color)
    # a darker window band across the top third of the near face
    nbl, nbr, ntr, ntl = uv[0], uv[1], uv[2], uv[3]
    band_left = ntl + (nbl - ntl) * 0.35
    band_right = ntr + (nbr - ntr) * 0.35
    win = tuple(np.clip(base * 0.4, 0, 255).astype(int).tolist())
    draw.polygon([tuple(ntl), tuple(ntr), tuple(band_right), tuple(band_left)], fill=win)


def make_lidar(cars: list[dict], rng: np.random.Generator) -> np.ndarray:
    """Sample a plausible cloud on the road and the cars, in the velodyne frame."""
    parts = []
    # Ground: scan-line-like rings, dense laterally.
    for z in np.linspace(5, 55, 64):
        xs = np.linspace(-12, 12, 90)
        pts = np.stack([xs, np.full_like(xs, CAM_HEIGHT), np.full_like(xs, z)], axis=1)
        pts[:, 1] += rng.normal(0, 0.01, len(xs))
        parts.append((pts, np.full(len(xs), 0.2)))
    # Cars: dense patch on the near face.
    for car in cars:
        gx, gy = np.meshgrid(
            np.linspace(car["x"] - car["w"] / 2, car["x"] + car["w"] / 2, 14),
            np.linspace(CAM_HEIGHT - car["h"], CAM_HEIGHT, 14))
        z = car["z"] - car["l"] / 2 + rng.normal(0, 0.02, gx.size)
        pts = np.stack([gx.ravel(), gy.ravel(), z], axis=1)
        parts.append((pts, np.full(gx.size, 0.55)))

    cam_pts = np.concatenate([p for p, _ in parts], axis=0)
    intensity = np.concatenate([i for _, i in parts], axis=0) + rng.normal(0, 0.03, len(cam_pts))
    velo = cam_to_velo(points_cam=cam_pts)
    return np.concatenate([velo, np.clip(intensity[:, None], 0, 1)], axis=1).astype(np.float32)


def car_label_line(car: dict) -> str | None:
    uv = project_cam(car_corners_cam(car=car))
    x1, y1 = uv.min(axis=0)
    x2, y2 = uv.max(axis=0)
    x1, x2 = np.clip([x1, x2], 0, IMAGE_W - 1)
    y1, y2 = np.clip([y1, y2], 0, IMAGE_H - 1)
    if (x2 - x1) < 6 or (y2 - y1) < 6:
        return None
    return (f"Car 0.00 0 -10 {x1:.2f} {y1:.2f} {x2:.2f} {y2:.2f} "
            f"{car['h']:.2f} {car['w']:.2f} {car['l']:.2f} "
            f"{car['x']:.2f} {CAM_HEIGHT:.2f} {car['z']:.2f} 0.0")


def write_dataset(num_frames: int = 200, seed: int = 0) -> Path:
    root = ROOT / SYNTHETIC_DIR
    for sub in (IMAGE_DIR, VELODYNE_DIR, CALIB_DIR, LABEL_DIR):
        (root / sub).mkdir(parents=True, exist_ok=True)
    calib = camera_calib()

    for frame in range(num_frames):
        rng = np.random.default_rng(seed + frame)
        cars = sample_cars(rng=rng)
        labels = [line for car in cars if (line := car_label_line(car=car))]
        if not labels:                                 # keep only frames with a visible car
            cars = [sample_cars(rng=rng)[0]]
            labels = [line for car in cars if (line := car_label_line(car=car))]

        fid = f"{frame:06d}"
        render_rgb(cars=cars).save(root / IMAGE_DIR / f"{fid}{IMAGE_EXT}")
        make_lidar(cars=cars, rng=rng).tofile(root / VELODYNE_DIR / f"{fid}{VELODYNE_EXT}")
        write_calib_file(path=root / CALIB_DIR / f"{fid}{CALIB_EXT}", calib=calib)
        (root / LABEL_DIR / f"{fid}{LABEL_EXT}").write_text("\n".join(labels) + "\n")

    print(f"wrote {num_frames} frames to {root}")
    return root


if __name__ == "__main__":
    write_dataset()
