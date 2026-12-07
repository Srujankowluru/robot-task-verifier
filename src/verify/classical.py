"""Colour masks on a torch tensor. A scene is complete when the object sits inside the named bin."""

from __future__ import annotations

from PIL import Image
import torch

from verify.scenes import COLORS


def _mask(image: Image.Image, color: str) -> torch.Tensor:
    pixels = torch.tensor(list(image.getdata()), dtype=torch.float32).reshape(image.size[1], image.size[0], 3)
    target = torch.tensor(COLORS[color], dtype=torch.float32)
    distance = (pixels - target).pow(2).sum(dim=-1).sqrt()
    return distance < 45


def centroid(image: Image.Image, color: str) -> tuple[float, float] | None:
    mask = _mask(image, color)
    if int(mask.sum()) < 8:
        return None
    ys, xs = torch.where(mask)
    return float(xs.float().mean()), float(ys.float().mean())


def bounds(image: Image.Image, color: str) -> tuple[int, int, int, int] | None:
    mask = _mask(image, color)
    if int(mask.sum()) < 8:
        return None
    ys, xs = torch.where(mask)
    return int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())


def classical(path: str, object_color: str, bin_color: str) -> bool:
    image = Image.open(path).convert("RGB")
    center = centroid(image, object_color)
    box = bounds(image, bin_color)
    if center is None or box is None:
        return False
    x, y = center
    return box[0] <= x <= box[2] and box[1] <= y <= box[3]


def score(scenes) -> dict:
    correct = 0
    rows = []
    for scene in scenes:
        verdict = classical(scene.path, scene.object_color, scene.bin_color)
        hit = verdict == scene.complete
        correct += int(hit)
        rows.append({"path": scene.path, "label": scene.complete, "verdict": verdict, "hit": hit})
    total = len(scenes)
    return {"checker": "classical", "correct": correct, "total": total, "accuracy": round(correct / total, 4) if total else 0, "rows": rows}
