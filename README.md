# Robot task verifier

![Tests](https://github.com/Srujankowluru/robot-task-verifier/actions/workflows/tests.yml/badge.svg)

<p align="center">
  <strong>Can a vision-language model verify that a manipulation task is complete?</strong><br/>
  <em>Image-based verification · controlled scenes · held-out sequences · DROID frame study</em>
</p>

![Held-out sequences, including a false success](docs/figures/sequences.png)

## Interview snapshot

This project compares a classical colour-based checker with direct and two-stage Qwen2.5-VL prompts. The evaluations are intentionally kept separate because their labels and difficulty differ.

| Evaluation set | Classical | Direct VLM | Grounded VLM |
| --- | ---: | ---: | ---: |
| Original 16 controlled drawings | **16/16** | 12/16 | 14/16 |
| 10 harder generated drawings | 7/10 | 7/10 | **8/10** |
| 100 DROID frames vs episode reward | — | 24/100 | 31/100 |

The classical checker receives the exact paint colours used to generate the controlled scenes, so its 16/16 result is **not a fair model-vs-model comparison**. DROID reward labels are not the same as visual evidence that a task is complete.

## Verification flow

```mermaid
flowchart TD
  A[Instruction + image] --> B[Choose verification method]
  B --> C[Classical colour geometry]
  B --> D[Direct Qwen2.5-VL verdict]
  B --> E[Grounded two-prompt VLM]
  E --> F[Describe visible objects and relations]
  F --> G[Judge completion from description]
  C --> H[Normalize verdict]
  D --> H
  G --> H
  H --> I{Explicit complete?}
  I -->|Yes| J[Success]
  I -->|No| K[Failure]
  I -->|Unclear or invalid| L[Uncertain]
```

The grounded method is a second prompt to the same VLM, not an independent detector. Uncertain is not counted as success.

## Held-out temporal evaluation

| Method on the same 12 held-out three-frame sequences | Correct | False successes |
| --- | ---: | ---: |
| Final frame only | 6/12 | 0 |
| One request with all three frames | 5/12 | 7 |
| Two prompts over the same three frames | **9/12** | **1** |

The two-prompt method improved accuracy on this small held-out set but still produced a false success and never returned `uncertain`. This experiment does **not** validate temporal reasoning.

## DROID study

The frozen reward comparison covers 100 last exterior frames: direct VLM agreed with the episode reward on 24/100; grounded VLM on 31/100. Reward labels do not establish that the task is visible in the final frame. A separate manual visual review contains six scored frames (direct 4/6, grounded 3/6) and two uncertain, unscored frames: [manual review results](results/runs/droid-manual.json). The original DROID image files are external and are not included in this repository.

## Run locally

```bash
python3 -m venv .venv
.venv/bin/pip install -e . pytest --extra-index-url https://download.pytorch.org/whl/cpu
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 .venv/bin/pytest -q
.venv/bin/python -m verify classical
.venv/bin/python -m verify controlled
.venv/bin/python -m verify review
.venv/bin/python -m verify temporal
```

The model-backed commands need Ollama with `qwen2.5vl:7b` (Q4_K_M). The generated controlled scenes are created at runtime by `build_controlled` in `src/verify/controlled.py`; they are not checked-in source images. The 24 temporal sequence images are in `data/sequences/`.

## Limits

- No physical robot experiment was performed; this repository does not send robot commands.
- The classical checker uses known synthetic paint colours and geometric rules.
- A single final frame cannot prove an action occurred if the relevant object or region is outside the camera view.
- The VLM returns a text verdict, not a calibrated confidence score.
- Grounded verification re-prompts the same model; it does not add an independent perception system.

See [architecture](docs/architecture.md), [results and failure examples](docs/results.md), and the sequence labels in [src/verify/sequences.py](src/verify/sequences.py).
