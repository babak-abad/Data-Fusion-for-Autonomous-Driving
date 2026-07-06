"""Run a trained detector on one KITTI-format frame and draw the boxes.

    python src/infer.py --frame 000003
    python src/infer.py --frame 000003 --ckpt checkpoints/rgb_baseline.pt

Loads the frame's RGB (and, for a fusion checkpoint, its projected-LiDAR depth),
runs the detector, and writes an overlay image.
"""

import argparse
from pathlib import Path

import torch
from PIL import Image, ImageDraw

from config import (
    default_config, resolve_data_root, resolve_device,
    CLASS_NAMES, CLASS_COLORS, IMAGE_DIR, IMAGE_EXT,
)
from kitti_dataset import Kitti_Fusion_Dataset, list_frame_ids
from fusion_model import build_fusion_detector


def draw_boxes(rgb_image: Image.Image, output, score_threshold: float) -> Image.Image:
    """Draw class-coloured boxes with score labels onto a copy of the image."""
    canvas = rgb_image.convert("RGB").copy()
    draw = ImageDraw.Draw(canvas)
    for box, label, score in zip(output["boxes"], output["labels"], output["scores"]):
        if score < score_threshold:
            continue
        x1, y1, x2, y2 = box.tolist()
        color = CLASS_COLORS.get(int(label), (255, 255, 255))
        draw.rectangle([x1, y1, x2, y2], outline=color, width=3)
        draw.text((x1 + 2, max(0, y1 - 11)), f"{CLASS_NAMES[int(label)]} {score:.2f}", fill=color)
    return canvas


@torch.no_grad()
def main(args) -> None:
    config = default_config()
    device = resolve_device()
    root = resolve_data_root(cli_root=args.root)

    state = torch.load(args.ckpt, map_location=device)
    in_channels = state["in_channels"]
    model = build_fusion_detector(num_classes=state["num_classes"],
                                  in_channels=in_channels, pretrained=False)
    model.load_state_dict(state["model"])
    model.to(device).eval()

    frame = args.frame or list_frame_ids(root=root)[0]
    dataset = Kitti_Fusion_Dataset(root=root, frame_ids=[frame], config=config,
                                   in_channels=in_channels)
    image, _ = dataset[0]
    output = model([image.to(device)])[0]

    rgb = Image.open(root / IMAGE_DIR / f"{frame}{IMAGE_EXT}")
    overlay = draw_boxes(rgb_image=rgb, output=output, score_threshold=config.score_threshold)
    out = Path(args.out) if args.out else Path(f"prediction_{frame}.png")
    overlay.save(out)
    kept = int((output["scores"] >= config.score_threshold).sum())
    print(f"{kept} detections on frame {frame} ({in_channels}-channel) -> {out}")


def parse_args():
    config = default_config()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=None)
    parser.add_argument("--frame", default=None, help="frame id, e.g. 000003")
    parser.add_argument("--ckpt", default=str(config.fusion_checkpoint))
    parser.add_argument("--out", default=None)
    return parser.parse_args()


if __name__ == "__main__":
    main(args=parse_args())
