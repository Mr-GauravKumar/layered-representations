"""SegFormer grouping model: build, predict, and metrics."""
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from transformers import SegformerForSemanticSegmentation
from . import GROUPS, IGNORE
from .data import MEAN, STD


def build(name="nvidia/mit-b1"):
    return SegformerForSemanticSegmentation.from_pretrained(
        name, num_labels=len(GROUPS), ignore_mismatched_sizes=True,
        id2label=dict(enumerate(GROUPS)), label2id={g: i for i, g in enumerate(GROUPS)})


@torch.inference_mode()
def predict(model, image, size=512):
    """RGB uint8 image -> group id map at the original resolution."""
    h, w = image.shape[:2]
    scale = size / min(h, w)
    scale = min(scale, 1536 / max(h, w))
    nh, nw = (max(32, round(v * scale / 32) * 32) for v in (h, w))
    x = cv2.resize(image, (nw, nh)).astype(np.float32) / 255
    device = next(model.parameters()).device
    x = torch.from_numpy(((x - MEAN) / STD).transpose(2, 0, 1))[None].to(device)
    logits = F.interpolate(model(pixel_values=x).logits, size=(h, w), mode="bilinear", align_corners=False)
    return logits.argmax(1)[0].cpu().numpy().astype(np.uint8)


def confusion(pred, true):
    n = len(GROUPS)
    keep = true != IGNORE
    return np.bincount(n * true[keep].astype(np.int64) + pred[keep], minlength=n * n).reshape(n, n)


def scores(cm):
    tp = np.diag(cm).astype(float)
    union = cm.sum(0) + cm.sum(1) - tp
    iou = np.where(union > 0, tp / np.maximum(union, 1), np.nan)
    return {"iou": {g: (None if np.isnan(v) else round(float(v), 4)) for g, v in zip(GROUPS, iou)},
            "miou": round(float(np.nanmean(iou)), 4),
            "pixel_acc": round(float(tp.sum() / max(cm.sum(), 1)), 4)}
