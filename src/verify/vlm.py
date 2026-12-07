"""Direct question and a two-stage grounded check. Both go through one vision chat client.

Grounded does not run an object detector. It asks the same vision model to describe
the scene, then asks that model again, with the description and the image.
"""

from __future__ import annotations

import base64
import json
import re
import time
from pathlib import Path

import httpx
from PIL import Image, UnidentifiedImageError


class OllamaVision:
    def __init__(self, model: str = "qwen2.5vl:7b", url: str = "http://127.0.0.1:11434") -> None:
        self.model = model
        self.url = url.rstrip("/")

    def ask(self, prompt: str, image_path: str) -> str:
        encoded = base64.b64encode(open(image_path, "rb").read()).decode()
        response = httpx.post(
            f"{self.url}/api/chat",
            json={
                "model": self.model,
                "messages": [{"role": "user", "content": prompt, "images": [encoded]}],
                "stream": False,
                "format": "json",
                "options": {"temperature": 0, "num_predict": 300},
            },
            timeout=180,
        )
        response.raise_for_status()
        return response.json()["message"]["content"]

    def ask_frames(self, prompt: str, image_paths: list[str]) -> str:
        encoded = [base64.b64encode(Path(path).read_bytes()).decode() for path in image_paths]
        response = httpx.post(
            f"{self.url}/api/chat",
            json={
                "model": self.model,
                "messages": [{"role": "user", "content": prompt, "images": encoded}],
                "stream": False,
                "format": "json",
                "options": {"temperature": 0, "num_predict": 300},
            },
            timeout=180,
        )
        response.raise_for_status()
        body = response.json()
        text = body["message"]["content"]
        self.last_meta = {
            "model": body.get("model"),
            "total_duration_ns": body.get("total_duration"),
            "load_duration_ns": body.get("load_duration"),
            "eval_duration_ns": body.get("eval_duration"),
            "eval_count": body.get("eval_count"),
        }
        return text


def _object(raw: str) -> dict:
    try:
        value = json.loads(raw)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", raw, flags=re.DOTALL)
        if not match:
            raise ValueError("no JSON")
        value = json.loads(match.group(0))
    if not isinstance(value, dict):
        raise ValueError("JSON value is not an object")
    return value


def decide(raw: str) -> bool | None:
    """True or false only for an explicit answer. Anything else is uncertain."""
    try:
        payload = _object(raw)
    except ValueError:
        return None
    value = payload.get("complete", None)
    if isinstance(value, bool):
        return value
    if isinstance(value, str) and value.lower() in {"true", "yes"}:
        return True
    if isinstance(value, str) and value.lower() in {"false", "no"}:
        return False
    return None


def _readable(path: str) -> str | None:
    file_path = Path(path)
    if not file_path.is_file():
        return "image file not found"
    try:
        with Image.open(file_path) as image:
            image.verify()
        with Image.open(file_path) as image:
            image.load()
            if image.size[0] <= 0 or image.size[1] <= 0:
                return "empty image"
    except (UnidentifiedImageError, OSError, ValueError, SyntaxError) as exc:
        return f"unreadable image: {exc}"
    return None


def examine(chat, path: str, instruction: str, method: str, hint: str = "") -> dict:
    """Run one check. A missing image, empty instruction, or unclear answer is not success."""
    started = time.perf_counter()
    problem = _readable(path)
    if problem:
        return {"verdict": None, "raw": "", "latency_ms": 0, "error": problem, "calls": 0}
    if not instruction or not instruction.strip():
        return {"verdict": None, "raw": "", "latency_ms": 0, "error": "empty instruction", "calls": 0}
    try:
        if method == "direct":
            extra = hint or "Decide from the image whether the instruction is already finished."
            raw = chat.ask(
                f"Instruction: {instruction} {extra} Reply with JSON "
                '{"complete": true or false, "reason": "..."}.',
                path,
            )
            calls = 1
            described = None
        elif method == "grounded":
            described = chat.ask(
                'Describe the objects and where they are. Reply with JSON {"objects": [{"name": "...", "place": "..."}]}.',
                path,
            )
            extra = hint or "Decide whether the instruction is already finished."
            raw = chat.ask(
                f"Instruction: {instruction}\nScene description: {described}\n{extra} "
                'Reply with JSON {"complete": true or false}.',
                path,
            )
            calls = 2
        else:
            return {"verdict": None, "raw": "", "latency_ms": 0, "error": f"unknown method {method}", "calls": 0}
        verdict = decide(raw)
        error = None if verdict is not None else "ambiguous or malformed model text"
    except (httpx.HTTPError, OSError, ValueError, KeyError) as exc:
        return {
            "verdict": None,
            "raw": "",
            "latency_ms": round((time.perf_counter() - started) * 1000, 1),
            "error": str(exc).splitlines()[0][:300],
            "calls": 0,
        }
    row = {
        "verdict": verdict,
        "raw": raw[:500],
        "latency_ms": round((time.perf_counter() - started) * 1000, 1),
        "error": error,
        "calls": calls,
    }
    if described is not None:
        row["description"] = described[:500]
    return row


def decide_label(raw: str) -> str:
    """success, failure, or uncertain. A missing or odd answer is uncertain."""
    try:
        payload = _object(raw)
    except ValueError:
        return "uncertain"
    value = payload.get("verdict", payload.get("complete"))
    if value is True or (isinstance(value, str) and value.lower() in {"success", "complete", "true", "yes"}):
        return "success"
    if value is False or (isinstance(value, str) and value.lower() in {"failure", "fail", "false", "no"}):
        return "failure"
    return "uncertain"


def examine_frames(chat, paths: list[str], prompt: str) -> dict:
    started = time.perf_counter()
    if not paths:
        return {"verdict": "uncertain", "raw": "", "latency_ms": 0, "error": "no frames", "calls": 0}
    for path in paths:
        problem = _readable(path)
        if problem:
            return {"verdict": "uncertain", "raw": "", "latency_ms": 0, "error": problem, "calls": 0}
    try:
        raw = chat.ask_frames(prompt, paths)
    except (httpx.HTTPError, OSError, ValueError, KeyError, AttributeError) as exc:
        return {
            "verdict": "uncertain",
            "raw": "",
            "latency_ms": round((time.perf_counter() - started) * 1000, 1),
            "error": str(exc).splitlines()[0][:300],
            "calls": 0,
        }
    return {
        "verdict": decide_label(raw),
        "raw": raw[:500],
        "latency_ms": round((time.perf_counter() - started) * 1000, 1),
        "error": None,
        "calls": 1,
    }


def direct(chat, path: str, instruction: str, hint: str = "") -> bool | None:
    return examine(chat, path, instruction, "direct", hint)["verdict"]


def grounded(chat, path: str, instruction: str, hint: str = "") -> bool | None:
    return examine(chat, path, instruction, "grounded", hint)["verdict"]


def score(chat, scenes, method: str, hint: str = "") -> dict:
    from verify.metrics import confusion

    rows = []
    for scene in scenes:
        outcome = examine(chat, scene.path, scene.instruction, method, hint)
        verdict = outcome["verdict"]
        hit = verdict is not None and verdict == scene.complete
        row = {
            "path": scene.path,
            "instruction": scene.instruction,
            "label": scene.complete,
            "verdict": verdict,
            "hit": hit,
            "error": outcome.get("error"),
            "latency_ms": outcome.get("latency_ms"),
            "raw": outcome.get("raw"),
        }
        if outcome.get("description"):
            row["description"] = outcome["description"]
        rows.append(row)
        print(f"{method:8} {'ok' if hit else 'fail':4} {scene.instruction} -> {verdict}")
    counts = confusion(rows)
    return {
        "checker": method,
        "correct": counts["true_positive"] + counts["true_negative"],
        "total": counts["examples"],
        "accuracy": counts["accuracy_counting_uncertain_wrong"],
        "metrics": counts,
        "rows": rows,
    }
