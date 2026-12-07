"""Final-frame versus ordered multi-frame checks on the same sequences.

The prompt strings below were written before the held-out sequences are scored.
"""

from __future__ import annotations

import time

from verify.sequences import Sequence, build_sequences
from verify.vlm import decide_label, examine, examine_frames

DIRECT = (
    "These images are ordered frames of one attempt. Image 1 is the earliest frame and the last image is the latest frame. "
    "Instruction: {instruction} "
    "Decide whether the instruction is finished in the latest frame. "
    "Use the earlier frames to tell a placement that remains from a placement the object leaves, "
    "and from a small mark that was already inside the bin. "
    "If the latest frame hides the target bin, or two objects of the requested colour leave the final placement unclear, answer uncertain. "
    'Reply with JSON {{"verdict": "success" or "failure" or "uncertain", "reason": "one sentence about the frames"}}.'
)

DESCRIBE = (
    "These images are ordered. Image 1 is the earliest frame and the last image is the latest. "
    "For each frame, say where the main block is. "
    'Reply with JSON {"frames": [{"frame": 1, "place": "..."}]}.'
)

JUDGE = (
    "Instruction: {instruction}\nFrame notes:\n{notes}\n"
    "Decide whether the instruction is finished in the latest frame. "
    "If the notes say the last frame hides the bin, or the placement is ambiguous, answer uncertain. "
    'Reply with JSON {{"verdict": "success" or "failure" or "uncertain", "reason": "one sentence"}}.'
)


def _counts(rows: list[dict]) -> dict:
    labels = ("success", "failure", "uncertain")
    matrix = {label: {pred: 0 for pred in labels} for label in labels}
    for row in rows:
        matrix[row["label"]][row["verdict"]] += 1
    total = len(rows)
    correct = sum(row["verdict"] == row["label"] for row in rows)
    tp = sum(row["label"] == "success" and row["verdict"] == "success" for row in rows)
    fp = sum(row["label"] != "success" and row["verdict"] == "success" for row in rows)
    fn = sum(row["label"] == "success" and row["verdict"] != "success" for row in rows)
    uncertain = sum(row["verdict"] == "uncertain" for row in rows)
    decided = total - uncertain
    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / (tp + fn) if tp + fn else None
    f1 = None
    if precision is not None and recall is not None and precision + recall:
        f1 = 2 * precision * recall / (precision + recall)
    return {
        "examples": total,
        "correct": correct,
        "accuracy": round(correct / total, 4) if total else None,
        "precision_success": None if precision is None else round(precision, 4),
        "recall_success": None if recall is None else round(recall, 4),
        "f1_success": None if f1 is None else round(f1, 4),
        "uncertain_rate": round(uncertain / total, 4) if total else None,
        "coverage": round(decided / total, 4) if total else None,
        "false_success": fp,
        "false_success_rate": round(fp / total, 4) if total else None,
        "confusion": matrix,
    }


def _final(chat, sequence: Sequence) -> dict:
    outcome = examine(chat, sequence.frames[-1], sequence.instruction, "direct")
    verdict = outcome["verdict"]
    if verdict is True:
        label = "success"
    elif verdict is False:
        label = "failure"
    else:
        label = "uncertain"
    return {"verdict": label, "raw": outcome.get("raw", ""), "latency_ms": outcome.get("latency_ms"), "calls": outcome.get("calls"), "error": outcome.get("error")}


def _multi(chat, sequence: Sequence) -> dict:
    prompt = DIRECT.format(instruction=sequence.instruction)
    return examine_frames(chat, list(sequence.frames), prompt)


def _grounded(chat, sequence: Sequence) -> dict:
    started = time.perf_counter()
    described = examine_frames(chat, list(sequence.frames), DESCRIBE)
    if described.get("error") and described.get("calls") == 0:
        return described
    prompt = JUDGE.format(instruction=sequence.instruction, notes=described.get("raw", ""))
    judged = examine_frames(chat, list(sequence.frames), prompt)
    judged["calls"] = (described.get("calls") or 0) + (judged.get("calls") or 0)
    judged["latency_ms"] = round((time.perf_counter() - started) * 1000, 1)
    judged["description"] = described.get("raw", "")
    return judged


def score_sequences(chat, sequences: list[Sequence], method: str) -> dict:
    runners = {"final": _final, "multi": _multi, "multi-grounded": _grounded}
    rows = []
    for sequence in sequences:
        outcome = runners[method](chat, sequence)
        rows.append({
            "name": sequence.name,
            "split": sequence.split,
            "instruction": sequence.instruction,
            "label": sequence.label,
            "verdict": outcome["verdict"],
            "hit": outcome["verdict"] == sequence.label,
            "latency_ms": outcome.get("latency_ms"),
            "calls": outcome.get("calls"),
            "error": outcome.get("error"),
            "raw": outcome.get("raw", "")[:500],
            "frames": len(sequence.frames),
        })
        print(f"{method:16} {sequence.split:7} {sequence.name} {sequence.label} -> {outcome['verdict']}")
    return {"checker": method, "metrics": _counts(rows), "rows": rows}


def by_split(result: dict) -> dict:
    grouped = {}
    for split in ("dev", "heldout"):
        rows = [row for row in result["rows"] if row["split"] == split]
        grouped[split] = _counts(rows)
    return grouped
