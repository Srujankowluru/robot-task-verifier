# Results

The checker looks at images. It does not control a robot. The three sets below are not one score.

| Set | What was measured | Result |
| --- | --- | --- |
| Original 16 drawings | Classical, given the paint colours | 16/16 |
| Original 16 drawings | Direct Qwen2.5-VL | 12/16 |
| Original 16 drawings | Grounded, a second question | 14/16 |
| 10 harder drawings | Classical / direct / grounded | 7/10, 7/10, 8/10 |
| 12 held-out sequences | Final frame only | 6/12, 0 false successes |
| 12 held-out sequences | One request with all three frames | 5/12, 7 false successes |
| 12 held-out sequences | Two prompts over the same frames | 9/12, 1 false success |
| 100 DROID frames | Agreement with the episode reward | direct 24/100, grounded 31/100 |

![Three checks on three sets](figures/checks.png)

Classical 16/16 is not a fair comparison with the vision model. The model is not given the paint colours.

## The negative sequence result

Asking for all three frames in one request made the model say success on sequences that are not successes. A second prompt raised the held-out score to 9/12 and left one false success. The model never answered `uncertain`.

![False successes on the held-out half](figures/false-success.png)

![Three held-out sequences](figures/sequences.png)

The middle row is the case to show. The gold label is uncertain, the last frame covers the circle, and both multi-frame checks said success. The bottom row is a correct rejection: the circle is absent and every check said failure.

## Drawings from the frozen 16

Direct Qwen2.5-VL said unfinished on every original drawing, so it was right on the unfinished scenes and wrong on the finished ones. The grounded question recovered some finished scenes. On this set it added no false success.

![One finished drawing and one unfinished drawing](figures/scenes.png)

## DROID

![Reward agreement on 100 frames](figures/droid.png)

A reward of 1 does not mean the task is visible in the last frame. Fifty-four of the 100 task strings are empty. Those frames are not in this repository.
