"""Checks that do not rewrite the frozen baseline.

`classical` rescores the existing 16 images.
`controlled` builds a separate scene set and, when a vision model is requested, scores it.
`review` scores the hand-labelled DROID frames. Those labels are not reward labels.
"""

from __future__ import annotations

import json
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

from verify.classical import score as classical_score
from verify.controlled import SEED, build_controlled
from verify.metrics import confusion
from verify.scenes import existing_scenes
from verify.store import ROOT, guard, scrub
from verify.vlm import OllamaVision, score as vlm_score


SIM_HINT = (
    "The block is the small circle and the bins are the large colored rectangles. "
    "complete is true only when the circle is inside the bin named in the instruction."
)
DROID_HINT = (
    "This is the last exterior camera frame of a robot manipulation episode. "
    "complete is true only if the instruction has been carried out in the image."
)
MODEL = "qwen2.5vl:7b"


def _gpu() -> str:
    try:
        completed = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.used,memory.total", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except OSError as exc:
        return str(exc)
    return completed.stdout.strip() or completed.stderr.strip()


def _stamp(payload: dict) -> dict:
    payload["date"] = datetime.now(timezone.utc).isoformat()
    payload["base_commit"] = "4064376ce8d637750762f03fc6f8ba8c7c1ac67e"
    payload["code"] = "uncommitted phase 5 changes on top of that commit"
    return payload


def classical_existing() -> dict:
    scenes = existing_scenes(ROOT / "data" / "sim")
    result = classical_score(scenes)
    result["metrics"] = confusion(result["rows"])
    result["note"] = "Rescore of the original 16 files. Images were not regenerated."
    destination = guard(ROOT / "results" / "runs" / "classical-existing.json")
    destination.write_text(json.dumps(scrub(_stamp(result)), indent=2))
    return result


def controlled(run_vlm: bool = True, model: str = MODEL) -> dict:
    scenes = build_controlled(ROOT / "data" / "controlled", SEED)
    payload = _stamp(
        {
            "dataset": "controlled simulation, separate from the original 16",
            "seed": SEED,
            "scenes": len(scenes),
            "privileged_color": (
                "classical is given the object and bin colour names and compares pixels "
                "with the exact RGB values used to draw the scene"
            ),
            "gpu_before": _gpu(),
            "sim_classical": classical_score(scenes),
        }
    )
    payload["sim_classical"]["metrics"] = confusion(payload["sim_classical"]["rows"])
    if run_vlm:
        chat = OllamaVision(model)
        started = time.perf_counter()
        payload["model"] = model
        payload["quantization"] = "Ollama Q4_K_M for qwen2.5vl:7b; this process does not load the weights"
        payload["prompts"] = {"sim_hint": SIM_HINT, "direct": "one JSON completion question", "grounded": "describe, then judge"}
        payload["image_size"] = "320x240 RGB"
        payload["sim_direct"] = vlm_score(chat, scenes, "direct", SIM_HINT)
        payload["sim_grounded"] = vlm_score(chat, scenes, "grounded", SIM_HINT)
        payload["vlm_wall_s"] = round(time.perf_counter() - started, 1)
        payload["gpu_after"] = _gpu()
    destination = guard(ROOT / "results" / "runs" / "controlled.json")
    destination.write_text(json.dumps(scrub(payload), indent=2))
    return payload


def review(model: str = MODEL) -> dict:
    rows = json.loads((ROOT / "data" / "reviews" / "droid_manual.json").read_text())
    scenes = []
    from verify.scenes import Scene

    for row in rows:
        scenes.append(Scene(str(ROOT / row["path"]), row["instruction"], "", "", row["visible_complete"] is True))
    # Uncertain manual labels must not be scored as false.
    labelled = []
    skipped = []
    for scene, row in zip(scenes, rows):
        if row["visible_complete"] is None:
            skipped.append(row)
        else:
            labelled.append((scene, row))
    chat = OllamaVision(model)
    started = time.perf_counter()
    direct_rows = []
    grounded_rows = []
    from verify.vlm import examine

    for scene, row in labelled:
        for bucket, method in ((direct_rows, "direct"), (grounded_rows, "grounded")):
            outcome = examine(chat, scene.path, scene.instruction, method, DROID_HINT)
            verdict = outcome["verdict"]
            bucket.append(
                {
                    "path": row["path"],
                    "instruction": scene.instruction,
                    "reward_label": row["reward_label"],
                    "label": scene.complete,
                    "visual_criterion": row["criterion"],
                    "verdict": verdict,
                    "hit": verdict is not None and verdict == scene.complete,
                    "error": outcome.get("error"),
                    "latency_ms": outcome.get("latency_ms"),
                    "raw": outcome.get("raw"),
                    "description": outcome.get("description"),
                }
            )
    payload = _stamp(
        {
            "dataset": "manually reviewed DROID frames; not the reward-labelled 100",
            "model": model,
            "image_size": "320x180 RGB",
            "prompt": DROID_HINT,
            "skipped_uncertain_labels": skipped,
            "direct": {"metrics": confusion(direct_rows), "rows": direct_rows},
            "grounded": {"metrics": confusion(grounded_rows), "rows": grounded_rows},
            "wall_s": round(time.perf_counter() - started, 1),
            "gpu_after": _gpu(),
            "note": "visible_complete null means the frame does not show enough to judge. Those rows are not scored.",
        }
    )
    destination = guard(ROOT / "results" / "runs" / "droid-manual.json")
    destination.write_text(json.dumps(scrub(payload), indent=2))
    return payload
