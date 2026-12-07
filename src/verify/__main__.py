"""Commands: classical, controlled, review. The original eval file is frozen."""

from __future__ import annotations

import argparse
import json

from verify.evaluate import classical_existing, controlled, review


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("classical", "controlled", "review", "temporal"))
    parser.add_argument("--skip-vlm", action="store_true")
    parser.add_argument("--model", default="qwen2.5vl:7b")
    args = parser.parse_args()
    if args.command == "temporal":
        from verify.sequences import build_sequences
        from verify.store import ROOT, guard, scrub
        from verify.temporal import by_split, score_sequences
        from verify.vlm import OllamaVision

        import httpx

        sequences = build_sequences(ROOT / "data" / "sequences")
        chat = OllamaVision(model=args.model)
        shown = {}
        try:
            shown = httpx.post(f"{chat.url}/api/show", json={"model": args.model}, timeout=30).json()
        except httpx.HTTPError:
            shown = {}
        details = shown.get("details") or {}
        payload = {
            "model": shown.get("model") or args.model,
            "parameter_size": details.get("parameter_size"),
            "quantization": details.get("quantization_level"),
            "digest": shown.get("digest") or details.get("digest"),
            "sequences": len(sequences),
            "frames_per_sequence": 3,
            "image_size": "320x240",
            "methods": {},
        }
        for method in ("final", "multi", "multi-grounded"):
            result = score_sequences(chat, sequences, method)
            result["by_split"] = by_split(result)
            payload["methods"][method] = result
        destination = guard(ROOT / "results" / "runs" / "v2" / "temporal.json")
        destination.write_text(json.dumps(scrub(payload), indent=2))
        print(json.dumps({
            method: {
                "heldout_accuracy": payload["methods"][method]["by_split"]["heldout"]["accuracy"],
                "heldout_false_success": payload["methods"][method]["by_split"]["heldout"]["false_success"],
            }
            for method in payload["methods"]
        }, indent=2))
        return
    if args.command == "classical":
        payload = classical_existing()
    elif args.command == "controlled":
        payload = controlled(run_vlm=not args.skip_vlm, model=args.model)
    else:
        payload = review(args.model)
    summary = {
        key: payload[key].get("metrics") or payload[key].get("accuracy")
        for key in payload
        if isinstance(payload[key], dict) and ("metrics" in payload[key] or "accuracy" in payload[key])
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
