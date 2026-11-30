# Effort: manual vs AI-assisted annotation

Project: **Mixed domains**

Generated 2026-11-30T15:06:37 UTC from 23 timed session(s).

**AI-assisted annotation took 62% less time per box than manual annotation (95% bootstrap interval -81% to -49%).**

| | Manual | AI-assisted |
|---|---|---|
| Sessions (images) | 13 | 10 |
| Boxes | 27 | 86 |
| Seconds per box | 17.4 | 6.6 |
| Median seconds per box | 19.5 | 6.7 |
| Mean seconds per image | 36.1 | 56.6 |
| Boxes per image | 2.1 | 8.6 |

Seconds per box is the main measure, because images differ in how many objects they contain. It is total time divided by total boxes in each mode.

## How the AI suggestions were used

| | Count |
|---|---|
| Suggestions offered | 97 |
| Accepted unchanged (`ai`) | 85 |
| Accepted after correction (`ai_corrected`) | 1 |
| Not used (rejected or replaced) | 11 |
| Boxes still drawn by hand | 0 |

100% of the boxes in AI-assisted sessions came from AI suggestions.

## Method

- Each session times one image that had no boxes, from **Start timed session** to **Mark image as completed** (server clock).
- Manual sessions have the AI button switched off. AI-assisted sessions use suggestions, corrected or rejected as needed, plus hand-drawn boxes for anything missed.
- The 95% interval resamples sessions within each mode (bootstrap, 5000 draws, seed 0).

## Limitations

- Different images are used in each mode; object count and difficulty vary.
- Wall-clock time includes reading the image and deciding, not just drawing.
- A single annotator gets faster with practice; alternate the modes to balance this out.
- Box quality is not part of this measure; see the model evaluation for accuracy.

## Sessions

| Image | Mode | Seconds | Boxes | manual / ai / ai_corrected | Offered |
|---|---|---|---|---|---|
| xray_07.jpg | Manual | 19.3 | 1 | 1 / 0 / 0 | 0 |
| xray_06.jpg | Manual | 21.3 | 2 | 2 / 0 / 0 | 0 |
| xray_08.jpg | Manual | 36.4 | 3 | 3 / 0 / 0 | 0 |
| xray_05.jpg | Manual | 26.2 | 1 | 1 / 0 / 0 | 0 |
| xray_04.jpg | AI-assisted | 53.3 | 0 | 0 / 0 / 0 | 9 |
| xray_03.jpg | Manual | 32.7 | 2 | 2 / 0 / 0 | 0 |
| xray_02.jpg | AI-assisted | 22.9 | 0 | 0 / 0 / 0 | 2 |
| underwater_08.jpg | Manual | 45.5 | 2 | 2 / 0 / 0 | 0 |
| underwater_07.jpg | Manual | 38.9 | 2 | 2 / 0 / 0 | 0 |
| underwater_06.jpg | Manual | 28.0 | 1 | 1 / 0 / 0 | 0 |
| underwater_05.jpg | Manual | 82.8 | 4 | 4 / 0 / 0 | 0 |
| underwater_04.jpg | Manual | 35.6 | 4 | 4 / 0 / 0 | 0 |
| underwater_03.jpg | Manual | 33.5 | 2 | 2 / 0 / 0 | 0 |
| gauge_05.jpg | Manual | 43.2 | 2 | 2 / 0 / 0 | 0 |
| gauge_04.jpg | Manual | 26.5 | 1 | 1 / 0 / 0 | 0 |
| gauge_03.jpg | AI-assisted | 26.1 | 20 | 0 / 20 / 0 | 20 |
| gauge_02.jpg | AI-assisted | 25.3 | 5 | 0 / 5 / 0 | 5 |
| gauge_01.jpg | AI-assisted | 42.7 | 6 | 0 / 6 / 0 | 6 |
| underwater_06.jpg | AI-assisted | 25.2 | 4 | 0 / 4 / 0 | 4 |
| underwater_05.jpg | AI-assisted | 49.7 | 5 | 0 / 5 / 0 | 5 |
| underwater_02.jpg | AI-assisted | 84.7 | 10 | 0 / 9 / 1 | 10 |
| underwater_01.jpg | AI-assisted | 138.7 | 26 | 0 / 26 / 0 | 26 |
| gauge_06.jpg | AI-assisted | 97.4 | 10 | 0 / 10 / 0 | 10 |
