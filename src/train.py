"""Fine-tune the fusion (or RGB-only baseline) detector on KITTI-format data.

Transfer learning: the model starts from COCO weights and only fine-tunes on the
labelled frames. Run the fusion model and the ``--rgb-only`` baseline separately,
then compare them with ``src/evaluate.py``.

    python src/train.py                 # RGB-D fusion detector
    python src/train.py --rgb-only      # RGB baseline (same code, 3 channels)
    python src/train.py --root data/synthetic --epochs 8
"""

import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset

from config import default_config, resolve_data_root, resolve_device
from kitti_dataset import (
    Kitti_Fusion_Dataset, collate_fusion, list_frame_ids, split_frame_ids,
)
from fusion_model import build_fusion_detector


def move_targets(targets, device):
    return [{k: v.to(device) for k, v in t.items()} for t in targets]


def train(args) -> None:
    config = default_config()
    device = resolve_device()
    in_channels = 3 if args.rgb_only else 4

    root = resolve_data_root(cli_root=args.root)
    ids = list_frame_ids(root=root)
    if not ids:
        raise SystemExit(f"no labelled frames under {root} — download KITTI or run the "
                         f"synthetic scene generator first")
    train_ids, _ = split_frame_ids(ids=ids, val_fraction=config.val_fraction, seed=config.seed)

    dataset = Kitti_Fusion_Dataset(root=root, frame_ids=train_ids, config=config,
                                   in_channels=in_channels)
    if args.subset:
        dataset = Subset(dataset, range(min(args.subset, len(dataset))))
    loader = DataLoader(dataset, batch_size=config.batch_size, shuffle=True,
                        collate_fn=collate_fusion, num_workers=args.workers)

    model = build_fusion_detector(num_classes=config.num_classes, in_channels=in_channels,
                                  pretrained=not args.scratch).to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.SGD(params, lr=config.learning_rate,
                                momentum=config.momentum, weight_decay=config.weight_decay)
    scaler = torch.amp.GradScaler(device.type, enabled=device.type == "cuda")

    tag = "RGB-only baseline" if args.rgb_only else "RGB-D fusion"
    print(f"training {tag}: {len(dataset)} frames, {args.epochs} epochs on {device}")

    model.train()
    for epoch in range(1, args.epochs + 1):
        running = 0.0
        for images, targets in loader:
            images = [img.to(device) for img in images]
            targets = move_targets(targets=targets, device=device)

            optimizer.zero_grad()
            with torch.amp.autocast(device_type=device.type, enabled=device.type == "cuda"):
                loss_dict = model(images, targets)
                loss = sum(loss_dict.values())
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            running += loss.item()
        print(f"  epoch {epoch:2d}/{args.epochs}  loss {running / len(loader):.4f}")

    out = Path(args.out) if args.out else (
        config.baseline_checkpoint if args.rgb_only else config.fusion_checkpoint)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "in_channels": in_channels,
                "num_classes": config.num_classes}, out)
    print(f"saved {out}")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=None, help="KITTI-format data root")
    parser.add_argument("--rgb-only", action="store_true", help="train the 3-channel baseline")
    parser.add_argument("--epochs", type=int, default=default_config().num_epochs)
    parser.add_argument("--subset", type=int, default=0, help="cap the number of frames")
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--scratch", action="store_true", help="skip COCO pretraining")
    parser.add_argument("--out", default=None, help="checkpoint path")
    return parser.parse_args()


if __name__ == "__main__":
    train(args=parse_args())
