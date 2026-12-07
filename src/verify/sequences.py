"""Ordered tabletop sequences. Labels are defined here, before any model is asked.

These files are separate from data/sim and from the later controlled stills.
The split field is fixed. Prompt text is not chosen from the held-out rows.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageDraw

from verify.scenes import BINS, COLORS

OUTSIDE = (160, 30)
BLOCK = 16
DECOY = 6


@dataclass(frozen=True)
class Frame:
    block: tuple[int, int] | None
    decoy: tuple[int, int] | None = None
    distractor: tuple[int, int] | None = None
    distractor_color: str = "yellow"
    cover: str | None = None
    twin: tuple[int, int] | None = None


@dataclass(frozen=True)
class Sequence:
    name: str
    instruction: str
    label: str
    split: str
    frames: tuple[str, ...]


def _center(bin_color: str) -> tuple[int, int]:
    x0, y0, x1, y1 = BINS[bin_color]
    return ((x0 + x1) // 2, (y0 + y1) // 2)


def _draw(frame: Frame, object_color: str) -> Image.Image:
    image = Image.new("RGB", (320, 240), (245, 245, 245))
    draw = ImageDraw.Draw(image)
    for color, box in BINS.items():
        draw.rectangle(box, fill=COLORS[color])
    if frame.decoy is not None:
        x, y = frame.decoy
        draw.ellipse((x - DECOY, y - DECOY, x + DECOY, y + DECOY), fill=COLORS[object_color])
    for center, color, radius in (
        (frame.distractor, frame.distractor_color, BLOCK),
        (frame.twin, object_color, BLOCK),
        (frame.block, object_color, BLOCK),
    ):
        if center is None:
            continue
        x, y = center
        draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=COLORS[color])
    if frame.cover is not None:
        x0, y0, x1, y1 = BINS[frame.cover]
        draw.rectangle((x0 - 4, y0 - 4, x1 + 4, y1 + 4), fill=(120, 120, 120))
    return image


def _specs() -> list[tuple]:
    blue = _center("blue")
    green = _center("green")
    mid = (160, 120)
    # name, object, target, label, split, frames
    return [
        ("s01-red-enters-blue", "red", "blue", "success", "dev", (Frame(OUTSIDE), Frame(mid), Frame(blue))),
        ("s02-red-stays-blue", "red", "blue", "success", "dev", (Frame(blue), Frame(blue), Frame(blue))),
        ("s03-red-enters-green", "red", "blue", "failure", "dev", (Frame(OUTSIDE), Frame(mid), Frame(green))),
        ("s04-red-leaves-blue", "red", "blue", "failure", "dev", (Frame(OUTSIDE), Frame(blue), Frame(OUTSIDE))),
        ("s05-red-decoy-stays-out", "red", "blue", "failure", "dev", (
            Frame(OUTSIDE, decoy=blue), Frame(mid, decoy=blue), Frame(OUTSIDE, decoy=blue),
        )),
        ("s06-red-wrong-then-right", "red", "blue", "success", "dev", (Frame(OUTSIDE), Frame(green), Frame(blue))),
        ("s07-red-then-covered", "red", "blue", "uncertain", "dev", (Frame(OUTSIDE), Frame(blue), Frame(blue, cover="blue"))),
        ("s08-red-absent", "red", "blue", "failure", "dev", (Frame(None), Frame(None), Frame(None))),
        ("s09-red-in-yellow-moves", "red", "blue", "success", "dev", (
            Frame(OUTSIDE, distractor=green), Frame(mid, distractor=mid), Frame(blue, distractor=OUTSIDE),
        )),
        ("s10-yellow-in-red-out", "red", "blue", "failure", "dev", (
            Frame(OUTSIDE, distractor=OUTSIDE), Frame(mid, distractor=mid), Frame(OUTSIDE, distractor=blue),
        )),
        ("s11-red-in-then-out", "red", "blue", "failure", "dev", (Frame(blue), Frame(blue), Frame(OUTSIDE))),
        ("s12-two-red-static", "red", "blue", "uncertain", "dev", (
            Frame(OUTSIDE, twin=blue), Frame(OUTSIDE, twin=blue), Frame(OUTSIDE, twin=blue),
        )),
        ("h01-yellow-enters-green", "yellow", "green", "success", "heldout", (Frame(OUTSIDE), Frame(mid), Frame(green))),
        ("h02-yellow-stays-green", "yellow", "green", "success", "heldout", (Frame(green), Frame(green), Frame(green))),
        ("h03-yellow-enters-blue", "yellow", "green", "failure", "heldout", (Frame(OUTSIDE), Frame(mid), Frame(blue))),
        ("h04-yellow-leaves-green", "yellow", "green", "failure", "heldout", (Frame(OUTSIDE), Frame(green), Frame(OUTSIDE))),
        ("h05-yellow-decoy-stays-out", "yellow", "green", "failure", "heldout", (
            Frame(OUTSIDE, decoy=green), Frame(mid, decoy=green), Frame(OUTSIDE, decoy=green),
        )),
        ("h06-yellow-wrong-then-right", "yellow", "green", "success", "heldout", (Frame(OUTSIDE), Frame(blue), Frame(green))),
        ("h07-yellow-then-covered", "yellow", "green", "uncertain", "heldout", (
            Frame(OUTSIDE), Frame(green), Frame(green, cover="green"),
        )),
        ("h08-yellow-absent", "yellow", "green", "failure", "heldout", (Frame(None), Frame(None), Frame(None))),
        ("h09-yellow-in-red-moves", "yellow", "green", "success", "heldout", (
            Frame(OUTSIDE, distractor=blue, distractor_color="red"),
            Frame(mid, distractor=mid, distractor_color="red"),
            Frame(green, distractor=OUTSIDE, distractor_color="red"),
        )),
        ("h10-red-in-yellow-out", "yellow", "green", "failure", "heldout", (
            Frame(OUTSIDE, distractor=OUTSIDE, distractor_color="red"),
            Frame(mid, distractor=mid, distractor_color="red"),
            Frame(OUTSIDE, distractor=green, distractor_color="red"),
        )),
        ("h11-yellow-in-then-out", "yellow", "green", "failure", "heldout", (Frame(green), Frame(green), Frame(OUTSIDE))),
        ("h12-two-yellow-static", "yellow", "green", "uncertain", "heldout", (
            Frame(OUTSIDE, twin=green), Frame(OUTSIDE, twin=green), Frame(OUTSIDE, twin=green),
        )),
    ]


def build_sequences(directory: Path) -> list[Sequence]:
    sequences = []
    for name, color, target, label, split, frames in _specs():
        folder = directory / name
        folder.mkdir(parents=True, exist_ok=True)
        paths = []
        for index, frame in enumerate(frames):
            path = folder / f"{index:02d}.png"
            _draw(frame, color).save(path)
            paths.append(str(path))
        sequences.append(
            Sequence(
                name,
                f"Put the {color} block in the {target} bin.",
                label,
                split,
                tuple(paths),
            )
        )
    return sequences
