"""End-of-episode frames from the public LeRobot DROID 100 release.

Each episode has a language task and a sparse reward. A reward of 1 means the
episode succeeded. The frame is the last exterior-camera image of the episode.
"""

from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path

import httpx
import pyarrow.parquet as pq

RESOLVE = "https://huggingface.co/datasets/lerobot/droid_100/resolve/main"
VIDEO_KEY = "observation.images.exterior_image_1_left"
VIDEO = f"videos/{VIDEO_KEY}/chunk-000/file-000.mp4"
EPISODES = "meta/episodes/chunk-000/file-000.parquet"


@dataclass(frozen=True)
class Frame:
    path: str
    instruction: str
    complete: bool


def _download(url: str, path: Path) -> None:
    if path.exists() and path.stat().st_size > 0:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".part")
    with httpx.stream("GET", url, follow_redirects=True, timeout=120) as response:
        response.raise_for_status()
        with temporary.open("wb") as handle:
            for chunk in response.iter_bytes():
                handle.write(chunk)
    temporary.replace(path)


def fetch(directory: Path, limit: int = 100) -> list[Frame]:
    directory.mkdir(parents=True, exist_ok=True)
    episodes_path = directory / "episodes.parquet"
    video_path = directory / "exterior.mp4"
    _download(f"{RESOLVE}/{EPISODES}", episodes_path)
    _download(f"{RESOLVE}/{VIDEO}", video_path)
    table = pq.read_table(
        episodes_path,
        columns=[
            "episode_index",
            "tasks",
            f"videos/{VIDEO_KEY}/from_timestamp",
            f"videos/{VIDEO_KEY}/to_timestamp",
            "stats/next.reward/max",
        ],
    )
    rows = table.to_pydict()
    frames: list[Frame] = []
    image_dir = directory / "frames"
    image_dir.mkdir(exist_ok=True)
    total = min(limit, len(rows["episode_index"]))
    for index in range(total):
        episode = int(rows["episode_index"][index])
        task = rows["tasks"][index][0]
        end = float(rows[f"videos/{VIDEO_KEY}/to_timestamp"][index])
        start = float(rows[f"videos/{VIDEO_KEY}/from_timestamp"][index])
        reward = float(rows["stats/next.reward/max"][index][0])
        stamp = max(start, end - 0.2)
        path = image_dir / f"episode-{episode:04d}.jpg"
        if not path.exists():
            subprocess.run(
                [
                    "ffmpeg",
                    "-y",
                    "-ss",
                    f"{stamp:.3f}",
                    "-i",
                    str(video_path),
                    "-frames:v",
                    "1",
                    "-update",
                    "1",
                    str(path),
                ],
                check=True,
                capture_output=True,
            )
        frames.append(Frame(str(path), task, reward >= 1.0))
    return frames
