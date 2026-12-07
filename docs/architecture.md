# Architecture

The verifier consumes an instruction and one image (or an ordered image sequence). It returns a structured completion verdict; it does not control a robot.

```mermaid
flowchart TD
  A[Instruction + image] --> B{Verification path}
  B --> C[Classical colour geometry]
  B --> D[Direct Qwen2.5-VL prompt]
  B --> E[Two-stage grounded prompt]
  E --> F[Visual description]
  F --> G[Completion judgement]
  C --> H[Verdict parser]
  D --> H
  G --> H
  H --> I[success / failure / uncertain]
```

Classical receives the colour names and matches the exact RGB values used to draw the controlled scenes. Direct sends the image and instruction to Ollama `qwen2.5vl:7b`. Grounded asks the same model for a description and then a verdict; it is not an independent detector.

Unreadable images, empty instructions, and answers that are not an explicit yes or no stay uncertain. Uncertain is not a pass.

## Data and evaluation paths

- Original 16 controlled drawings and frozen result: `results/verification.json`.
- Additional 10 controlled scenes are generated at runtime by `build_controlled` in `src/verify/controlled.py`; the generated files go under `data/controlled/`.
- Ordered sequences: 24 three-frame clips in `data/sequences/`; the measured comparison is `results/runs/v2/temporal.json`.
- DROID manual review: `results/runs/droid-manual.json`. The source DROID frames referenced there are external and are not bundled in this repository.

Nothing here sends a command to a robot.
