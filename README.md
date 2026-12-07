# Robot task verifier

**Cite these numbers.** On the original 16 drawings: classical 16/16, direct Qwen2.5-VL 12/16, grounded 14/16. Classical is given the paint colours, so 16/16 is not a fair comparison. On 10 harder drawings, grounded scored 8/10. On 12 held-out three-frame sequences, a two-prompt check scored 9/12 with 1 false success. That run does not validate temporal reasoning. This project does not control a robot.

![Held-out sequences, including a false success](docs/figures/sequences.png)

The score charts, the false-success count, and the original drawings are in [docs/results.md](docs/results.md).

Checks whether one image shows a finished pick-and-place style task. It does not control a robot.

There are three different evaluations, and they are not interchangeable.

**Controlled simulation, original 16.** Pillow drawings of two filled rectangles and one circle. The frozen file `results/verification.json` records classical 16/16, direct `qwen2.5vl:7b` 12/16, and grounded 14/16. Direct predicted false on every scene (TP 0, TN 12, FP 0, FN 4). Grounded was TP 2, TN 12, FP 0, FN 2. Several files are the same pixels with different instructions. Classical is given the paint colours, so 16/16 is not a fair comparison with the vision model.

**Controlled simulation, new 10.** Separate files in `data/controlled`, seed 20261205, including partial placement, occlusion, two objects, a colour distractor, and an outline. On 2026-12-05, with the original prompts: classical 7/10, direct 7/10, grounded 8/10. `results/runs/controlled.json`.

**DROID recordings.** 100 last exterior frames from the public LeRobot `droid_100` set. The frozen scores use the episode reward, not a visual review: 81 reward successes and 19 reward failures; direct 24/100; grounded 31/100. All 19 reward failures have an empty task string, and 54 of the 100 tasks are empty. A reward of 1 does not mean the task is visible in that frame. A hand review of 8 frames is in `data/reviews/droid_manual.json`. Six of them were scored: direct 4/6, grounded 3/6. Two frames were left uncertain and were not scored. `results/runs/droid-manual.json`.

**Physical robot experiment.** None. The DROID frames were recorded by other robots and published in that dataset.

## Limits

Colour verification fails when a second blob of the same colour moves the centroid or the bounding box, and when the object is covered. The vision model often says a scene is unfinished, including some scenes that meet the geometric rule and some DROID frames that really do not show the task. One frame cannot show that a drawer was closed if the drawer is outside the image. The model returns text, not a confidence score. Grounded means a second question to the same model, not a detector.

## Run

```bash
python3 -m venv .venv
.venv/bin/pip install -e . pytest --extra-index-url https://download.pytorch.org/whl/cpu
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 .venv/bin/pytest -q
.venv/bin/python -m verify classical
.venv/bin/python -m verify controlled
.venv/bin/python -m verify review
```

`controlled` and `review` need Ollama with `qwen2.5vl:7b` (Q4_K_M). Do not keep that model and `qwen2.5:7b-instruct` loaded together on an 8 GB GPU. Commands refuse to write `results/verification.json`, `results/baseline/`, or any results file that already exists.

The frozen verification file is sha256 `770e40d9c21dc9c303aaec4dae2725e340517edecf79dfbe91f85aacf4d23546`.

## V2 ordered frames

`python -m verify temporal` builds 24 new sequences in `data/sequences`, 12 development and 12 held-out, with the labels fixed in `src/verify/sequences.py` before the model is asked. Each sequence is three 320×240 frames. The same sequences are scored three ways with `qwen2.5vl:7b` Q4_K_M. The file is `results/runs/v2/temporal.json`.

On the 12 held-out sequences the final frame alone was correct 6 times and never said success, including when the circle ended inside the named bin. The model called the circle a circle rather than the block in the instruction. One request with all three frames was correct 5 times and produced 7 false successes. A second prompt over the same frames was correct 9 times, with 1 false success. That second prompt raises accuracy. It does not reduce false success, and the model never returned `uncertain`. This run does not validate temporal reasoning.

The original 16, the later 10, and the DROID reward comparison are unchanged. There is still no robot control and no separate object detector.

Pytest after the sequence tests: 9 passed. Pytest does not call Ollama.

More detail: `analysis/architecture_audit.md`, `analysis/simulation_evaluation.md`, `analysis/droid_evaluation.md`, `analysis/failure_analysis.md`, and `docs/architecture.md`.
