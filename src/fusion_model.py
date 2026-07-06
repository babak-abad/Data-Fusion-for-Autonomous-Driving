"""Build the camera + LiDAR fusion detector by transfer learning from COCO.

The whole fusion trick lives in two edits to a stock, COCO-pretrained
``fasterrcnn_mobilenet_v3_large_fpn``:

  1. inflate the first convolution from 3 -> 4 input channels so it accepts an
     RGB-D image (the pretrained RGB filters are copied; the depth filter is
     seeded with their mean), and
  2. swap the box head for the KITTI class count.

Passing ``in_channels=3`` skips step 1 and yields the RGB-only baseline from the
same code, so the two models differ by exactly one input channel.
"""

import warnings

import torch
from torch import nn
from torchvision.models.detection import (
    fasterrcnn_mobilenet_v3_large_fpn,
    FasterRCNN_MobileNet_V3_Large_FPN_Weights,
)
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor


# Per-channel normalisation the detector's transform applies. The first three are
# the usual ImageNet stats; the 4th standardises the [0, 1] depth channel.
IMAGE_MEAN = (0.485, 0.456, 0.406, 0.0)
IMAGE_STD = (0.229, 0.224, 0.225, 1.0)


def _inflate_stem(model: nn.Module, in_channels: int) -> None:
    """Replace the backbone's first conv with an `in_channels`-wide copy."""
    old_conv = model.backbone.body["0"][0]
    new_conv = nn.Conv2d(
        in_channels=in_channels,
        out_channels=old_conv.out_channels,
        kernel_size=old_conv.kernel_size,
        stride=old_conv.stride,
        padding=old_conv.padding,
        bias=old_conv.bias is not None,
    )
    with torch.no_grad():
        new_conv.weight[:, :3] = old_conv.weight
        new_conv.weight[:, 3:] = old_conv.weight.mean(dim=1, keepdim=True)
    model.backbone.body["0"][0] = new_conv


def build_fusion_detector(
    num_classes: int = 4,
    in_channels: int = 4,
    pretrained: bool = True,
) -> nn.Module:
    """Return a Faster R-CNN adapted for KITTI `in_channels`-channel input."""
    if pretrained:
        try:
            weights = FasterRCNN_MobileNet_V3_Large_FPN_Weights.DEFAULT
            model = fasterrcnn_mobilenet_v3_large_fpn(weights=weights)
        except Exception as error:                    # offline: fall back to random init
            warnings.warn(f"could not load pretrained weights ({error}); using random init")
            model = fasterrcnn_mobilenet_v3_large_fpn(weights=None, weights_backbone=None)
    else:                                             # loading our own checkpoint: no downloads
        model = fasterrcnn_mobilenet_v3_large_fpn(weights=None, weights_backbone=None)

    if in_channels != 3:
        _inflate_stem(model=model, in_channels=in_channels)
        model.transform.image_mean = list(IMAGE_MEAN[:in_channels])
        model.transform.image_std = list(IMAGE_STD[:in_channels])

    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
    return model
