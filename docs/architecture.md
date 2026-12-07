# Architecture

```mermaid
flowchart LR
  image[One image] --> classical[Colour centroid and bounding box]
  image --> direct[Qwen2.5-VL JSON question]
  image --> describe[Same model writes a description]
  describe --> grounded[Same model judges the image again]
  classical --> decision[true, false, or uncertain]
  direct --> decision
  grounded --> decision
```

Classical receives the colour names and matches the exact RGB values used to draw the simulated scenes. Direct sends the image and the instruction to Ollama `qwen2.5vl:7b`. Grounded is a second prompt to that same model. It is not a detector.

Unreadable images, empty instructions, and answers that are not an explicit yes or no stay uncertain. Uncertain is not a pass.

The original 16 scenes and the 100 DROID reward scores stay in `results/verification.json`. New scenes are `data/controlled`. Hand labels are `data/reviews/droid_manual.json`. Nothing here sends a command to a robot.

Ordered sequences are a separate path. `data/sequences` holds 24 three-frame clips. One Ollama request can carry the frames in order. A two-prompt variant asks for a per-frame description and then a verdict. The verdict is success, failure, or uncertain. The measured comparison is `results/runs/v2/temporal.json`.
