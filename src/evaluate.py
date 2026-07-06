"""Evaluate a trained detector's mAP@0.5 and compare fusion vs the RGB baseline.

    python src/evaluate.py    # scores checkpoints/fusion_detector.pt + rgb_baseline.pt

Reports per-class AP@0.5 (VOC all-points) and their mean, so the LiDAR channel's
contribution is the gap between the two rows.
"""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Subset

from config import default_config, resolve_data_root, resolve_device, CLASS_NAMES
from kitti_dataset import Kitti_Fusion_Dataset, list_frame_ids, split_frame_ids
from fusion_model import build_fusion_detector


def _iou_matrix(pred_boxes: np.ndarray, gt_boxes: np.ndarray) -> np.ndarray:
    """Pairwise IoU between (P, 4) predictions and (G, 4) ground truths."""
    if len(pred_boxes) == 0 or len(gt_boxes) == 0:
        return np.zeros((len(pred_boxes), len(gt_boxes)), dtype=np.float32)
    lt = np.maximum(pred_boxes[:, None, :2], gt_boxes[None, :, :2])
    rb = np.minimum(pred_boxes[:, None, 2:], gt_boxes[None, :, 2:])
    inter = np.clip(rb - lt, 0, None).prod(axis=2)
    area_p = (pred_boxes[:, 2] - pred_boxes[:, 0]) * (pred_boxes[:, 3] - pred_boxes[:, 1])
    area_g = (gt_boxes[:, 2] - gt_boxes[:, 0]) * (gt_boxes[:, 3] - gt_boxes[:, 1])
    union = area_p[:, None] + area_g[None, :] - inter
    return inter / np.clip(union, 1e-6, None)


def average_precision(predictions, ground_truths, class_id: int, iou_thr: float = 0.5) -> float:
    """VOC all-points AP@`iou_thr` for one class across all frames."""
    scored, num_gt = [], 0
    for pred, gt in zip(predictions, ground_truths):
        gt_boxes = gt["boxes"][gt["labels"] == class_id]
        num_gt += len(gt_boxes)
        keep = pred["labels"] == class_id
        boxes, scores = pred["boxes"][keep], pred["scores"][keep]
        ious = _iou_matrix(pred_boxes=boxes, gt_boxes=gt_boxes)
        matched = set()
        for rank in np.argsort(-scores):
            best = ious[rank].argmax() if ious.shape[1] else -1
            hit = best >= 0 and ious[rank, best] >= iou_thr and best not in matched
            if hit:
                matched.add(best)
            scored.append((scores[rank], hit))
    if num_gt == 0:
        return float("nan")
    if not scored:
        return 0.0

    scored.sort(key=lambda s: -s[0])
    hits = np.array([h for _, h in scored], dtype=np.float32)
    tp = np.cumsum(hits)
    fp = np.cumsum(1 - hits)
    recall = tp / num_gt
    precision = tp / np.clip(tp + fp, 1e-6, None)

    recall = np.concatenate([[0.0], recall, [1.0]])
    precision = np.concatenate([[0.0], precision, [0.0]])
    precision = np.maximum.accumulate(precision[::-1])[::-1]
    change = np.where(recall[1:] != recall[:-1])[0]
    return float(np.sum((recall[change + 1] - recall[change]) * precision[change + 1]))


@torch.no_grad()
def run_inference(model, dataset, device, score_threshold: float):
    """Collect predictions and ground truths (numpy) over a dataset."""
    model.eval()
    predictions, ground_truths = [], []
    for image, target in dataset:
        output = model([image.to(device)])[0]
        keep = output["scores"] >= score_threshold
        predictions.append({
            "boxes": output["boxes"][keep].cpu().numpy(),
            "scores": output["scores"][keep].cpu().numpy(),
            "labels": output["labels"][keep].cpu().numpy(),
        })
        ground_truths.append({"boxes": target["boxes"].numpy(),
                              "labels": target["labels"].numpy()})
    return predictions, ground_truths


def score_checkpoint(path: Path, root, val_ids, config, device):
    """Load a checkpoint, run the val set, return {class: AP, mAP}."""
    state = torch.load(path, map_location=device, weights_only=True)
    in_channels = state["in_channels"]
    model = build_fusion_detector(num_classes=state["num_classes"],
                                  in_channels=in_channels, pretrained=False)
    model.load_state_dict(state["model"])
    model.to(device)

    dataset = Kitti_Fusion_Dataset(root=root, frame_ids=val_ids, config=config,
                                   in_channels=in_channels)
    predictions, ground_truths = run_inference(
        model=model, dataset=dataset, device=device,
        score_threshold=config.score_threshold)

    aps = {}
    for class_id in range(1, config.num_classes):
        aps[CLASS_NAMES[class_id]] = average_precision(
            predictions=predictions, ground_truths=ground_truths, class_id=class_id,
            iou_thr=config.eval_iou_threshold)
    valid = [v for v in aps.values() if not np.isnan(v)]
    aps["mAP"] = float(np.mean(valid)) if valid else float("nan")
    return aps


def main(args) -> None:
    config = default_config()
    device = resolve_device()
    root = resolve_data_root(cli_root=args.root)

    ids = list_frame_ids(root=root)
    _, val_ids = split_frame_ids(ids=ids, val_fraction=config.val_fraction, seed=config.seed)
    if args.subset:
        val_ids = val_ids[:args.subset]

    rows = {}
    for name, path in (("RGB-D fusion", args.fusion_ckpt), ("RGB-only", args.baseline_ckpt)):
        if Path(path).exists():
            rows[name] = score_checkpoint(path=Path(path), root=root, val_ids=val_ids,
                                          config=config, device=device)

    columns = list(CLASS_NAMES[1:]) + ["mAP"]
    header = f"{'model':<14}" + "".join(f"{c:>12}" for c in columns)
    print(header)
    print("-" * len(header))
    for name, aps in rows.items():
        print(f"{name:<14}" + "".join(f"{aps[c]:>12.3f}" for c in columns))


def parse_args():
    config = default_config()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=None)
    parser.add_argument("--fusion-ckpt", default=str(config.fusion_checkpoint))
    parser.add_argument("--baseline-ckpt", default=str(config.baseline_checkpoint))
    parser.add_argument("--subset", type=int, default=0)
    return parser.parse_args()


if __name__ == "__main__":
    main(args=parse_args())
