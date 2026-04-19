"""
Low-level vision helpers: colormap, NMS, visualisation, crop extraction.
Stateless pure functions — no global state.
"""
from __future__ import annotations

from typing import Optional

import cv2
import numpy as np
import torch
import torchvision
from PIL import Image


CLASSES_MAP: dict[int, str] = {
    0: "Caption", 1: "Footnote", 2: "Formula", 3: "List-item",
    4: "Page-footer", 5: "Page-header", 6: "Picture", 7: "Section-header",
    8: "Table", 9: "Text", 10: "Title", 11: "Document Index",
    12: "Code", 13: "Checkbox-Selected", 14: "Checkbox-Unselected",
    15: "Form", 16: "Key-Value Region",
}

PICTURE_CLASS_ID = 6


def _colormap(n: int = 256) -> np.ndarray:
    cmap = np.zeros((n, 3), dtype=np.uint8)
    for i in range(n):
        r = g = b = 0
        c = i
        for j in range(8):
            r |= ((c >> 0) & 1) << (7 - j)
            g |= ((c >> 1) & 1) << (7 - j)
            b |= ((c >> 2) & 1) << (7 - j)
            c >>= 3
        cmap[i] = [r, g, b]
    return cmap


_CMAP = _colormap(256)


def _iomin(box1: torch.Tensor, box2: torch.Tensor) -> torch.Tensor:
    x1 = torch.max(box1[:, 0], box2[:, 0])
    y1 = torch.max(box1[:, 1], box2[:, 1])
    x2 = torch.min(box1[:, 2], box2[:, 2])
    y2 = torch.min(box1[:, 3], box2[:, 3])
    inter = torch.clamp(x2 - x1, min=0) * torch.clamp(y2 - y1, min=0)
    area1 = (box1[:, 2] - box1[:, 0]) * (box1[:, 3] - box1[:, 1])
    area2 = (box2[:, 2] - box2[:, 0]) * (box2[:, 3] - box2[:, 1])
    return inter / torch.min(area1, area2)


def apply_nms(
    boxes: torch.Tensor,
    scores: torch.Tensor,
    labels: torch.Tensor,
    iou_threshold: float,
    use_iomin: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if iou_threshold >= 1.0 or len(boxes) == 0:
        return boxes, scores, labels

    if use_iomin:
        keep: list[int] = []
        _, order = scores.sort(descending=True)
        while order.numel() > 0:
            i = order[0].item()
            keep.append(i)
            if order.numel() == 1:
                break
            ious = _iomin(boxes[i].unsqueeze(0), boxes[order[1:]])
            order = order[1:][ious <= iou_threshold]
        idx = torch.tensor(keep, dtype=torch.long)
    else:
        idx = torchvision.ops.nms(boxes, scores, iou_threshold)

    return boxes[idx], scores[idx], labels[idx]


def visualize(
    image: Image.Image,
    boxes: torch.Tensor,
    labels: torch.Tensor,
    scores: torch.Tensor,
    alpha: float = 0.3,
    show_labels: bool = True,
) -> np.ndarray:
    img = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
    overlay = img.copy()

    for i, (box, label, score) in enumerate(zip(boxes.cpu().numpy(), labels.cpu().numpy(), scores.cpu().numpy())):
        x0, y0, x1, y1 = map(int, box)
        cls = int(label)
        color = tuple(int(c) for c in _CMAP[cls % len(_CMAP)])
        cv2.rectangle(overlay, (x0, y0), (x1, y1), color, -1)
        cv2.rectangle(img, (x0, y0), (x1, y1), color, 3)
        if show_labels:
            text = f"{CLASSES_MAP.get(cls, cls)}: {score:.3f}"
            (tw, th), bl = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
            cv2.rectangle(img, (x0, y0 - th - bl - 4), (x0 + tw + 8, y0), color, -1)
            cv2.putText(img, text, (x0 + 4, y0 - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

    cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0, img)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def extract_picture_crops(
    image: Image.Image,
    boxes: torch.Tensor,
    labels: torch.Tensor,
) -> list[tuple[int, Image.Image]]:
    """Return list of (detection_index, cropped_PIL_image) for Picture class only."""
    w, h = image.size
    crops: list[tuple[int, Image.Image]] = []
    for i, (box, label) in enumerate(zip(boxes.cpu().numpy(), labels.cpu().numpy())):
        if int(label) != PICTURE_CLASS_ID:
            continue
        x0, y0, x1, y1 = max(0, int(box[0])), max(0, int(box[1])), min(w, int(box[2])), min(h, int(box[3]))
        if x1 > x0 and y1 > y0:
            crops.append((i, image.crop((x0, y0, x1, y1))))
    return crops
