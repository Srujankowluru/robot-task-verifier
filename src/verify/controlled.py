"""Extra simulated scenes. They are not the original 16.

The completion rule is geometric and recorded in the manifest: the named block
is complete only when every circle of that colour has its centre inside the
named bin rectangle. A missing block is not complete. The random seed only
draws the noisy background; object coordinates are fixed.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

from PIL import Image, ImageDraw

from verify.scenes import BINS, COLORS, Scene
from verify.store import scrub

SEED = 20261205


def _canvas(rng: random.Random) -> Image.Image:
    image = Image.new("RGB", (320, 240), (245, 245, 245))
    pixels = image.load()
    for y in range(240):
        for x in range(320):
            if rng.random() < 0.04:
                shade = rng.randint(220, 250)
                pixels[x, y] = (shade, shade, shade)
    return image


def _bins(draw: ImageDraw.ImageDraw, filled: bool = True) -> None:
    for color, box in BINS.items():
        if filled:
            draw.rectangle(box, fill=COLORS[color])
        else:
            draw.rectangle(box, outline=COLORS[color], width=3)


def _block(draw: ImageDraw.ImageDraw, center: tuple[int, int], color: str) -> None:
    x, y = center
    draw.ellipse((x - 14, y - 14, x + 14, y + 14), fill=COLORS[color])


def build_controlled(directory: Path, seed: int = SEED) -> list[Scene]:
    directory.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    blue = BINS["blue"]
    scenes: list[Scene] = []
    specs = [
        ("correct", "Put the red block in the blue bin.", "red", "blue", True, (80, 140), None, True),
        ("outside", "Put the red block in the blue bin.", "red", "blue", False, (160, 40), None, True),
        ("missing", "Put the red block in the blue bin.", "red", "blue", False, None, None, True),
        ("wrong-bin", "Put the red block in the blue bin.", "red", "blue", False, (240, 140), None, True),
        ("partial", "Put the red block in the blue bin.", "red", "blue", False, (146, 140), None, True),
        ("occluded", "Put the red block in the blue bin.", "red", "blue", True, (80, 140), "occlude", True),
        ("two-split", "Put the red block in the blue bin.", "red", "blue", False, (80, 140), (200, 40), True),
        ("two-inside", "Put the red block in the blue bin.", "red", "blue", True, (70, 120), (100, 160), True),
        ("distractor", "Put the red block in the blue bin.", "red", "blue", False, (180, 50), "blue-dot", True),
        ("outline", "Put the red block in the blue outline.", "red", "blue", True, (80, 140), None, False),
    ]
    manifest = []
    for name, instruction, object_color, bin_color, complete, center, extra, filled in specs:
        image = _canvas(rng)
        draw = ImageDraw.Draw(image)
        _bins(draw, filled=filled)
        centers = []
        if center is not None:
            _block(draw, center, object_color)
            centers.append(center)
        if extra == "occlude":
            draw.rectangle((66, 126, 94, 154), fill=(120, 120, 120))
        elif isinstance(extra, tuple):
            _block(draw, extra, object_color)
            centers.append(extra)
        elif extra == "blue-dot":
            _block(draw, (250, 40), "blue")
            draw.ellipse((20, 210, 40, 230), fill=COLORS["yellow"])
        path = directory / f"{name}.png"
        image.save(path)
        scene = Scene(str(path), instruction, object_color, bin_color, complete)
        scenes.append(scene)
        manifest.append(
            {
                "name": name,
                "path": str(path),
                "instruction": instruction,
                "object_color": object_color,
                "bin_color": bin_color,
                "complete": complete,
                "centers": centers,
                "bin_rectangle": list(blue),
                "rule": "complete only if at least one named block exists and every named-block centre is inside the named bin rectangle",
                "seed": seed,
                "filled_bins": filled,
            }
        )
    (directory / "manifest.json").write_text(json.dumps(scrub(manifest), indent=2))
    return scenes
