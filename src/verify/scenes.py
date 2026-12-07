"""Controlled tabletop scenes with a known completion label."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageDraw

COLORS = {
    "red": (220, 30, 30),
    "blue": (30, 60, 220),
    "green": (30, 170, 60),
    "yellow": (230, 190, 20),
}

BINS = {
    "blue": (20, 80, 140, 200),
    "green": (180, 80, 300, 200),
}


@dataclass(frozen=True)
class Scene:
    path: str
    instruction: str
    object_color: str
    bin_color: str
    complete: bool


def render(directory: Path, object_color: str, center: tuple[int, int] | None, name: str) -> Path:
    image = Image.new("RGB", (320, 240), (245, 245, 245))
    draw = ImageDraw.Draw(image)
    for color, box in BINS.items():
        draw.rectangle(box, fill=COLORS[color])
    if center is not None:
        x, y = center
        radius = 14
        draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=COLORS[object_color])
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{name}.png"
    image.save(path)
    return path


def existing_scenes(directory: Path = Path("data/sim")) -> list[Scene]:
    """Read the original rendered files. This does not draw or overwrite them."""
    scenes = []
    for path in sorted(directory.glob("*.png")):
        _index, object_color, label, bin_color = path.stem.split("-")
        scenes.append(
            Scene(
                str(path),
                f"Put the {object_color} block in the {bin_color} bin.",
                object_color,
                bin_color,
                label == "in",
            )
        )
    return scenes


def build_scenes(directory: Path) -> list[Scene]:
    """Success, wrong bin, missed bin, and a missing object, for two object colours."""
    specs = []
    index = 0
    for object_color in ("red", "yellow"):
        for bin_color, box in BINS.items():
            x0, y0, x1, y1 = box
            inside = ((x0 + x1) // 2, (y0 + y1) // 2)
            outside = (160, 40)
            other = "green" if bin_color == "blue" else "blue"
            ox0, oy0, ox1, oy1 = BINS[other]
            wrong = ((ox0 + ox1) // 2, (oy0 + oy1) // 2)
            for center, complete, label in (
                (inside, True, "in"),
                (outside, False, "out"),
                (wrong, False, "wrong"),
                (None, False, "missing"),
            ):
                path = render(directory, object_color, center, f"{index:02d}-{object_color}-{label}-{bin_color}")
                specs.append(
                    Scene(
                        str(path),
                        f"Put the {object_color} block in the {bin_color} bin.",
                        object_color,
                        bin_color,
                        complete,
                    )
                )
                index += 1
    return specs
