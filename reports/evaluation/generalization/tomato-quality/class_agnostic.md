# tomato-quality: finding objects vs naming them

AP@0.5 with all classes merged shows whether the AI finds the objects at all; mAP@0.5 also needs the right class. Example runs: mean over seeds.

| Method | mAP@0.5 | Any class AP@0.5 | Any class AP@0.5:0.95 | AP@0.5 raw | AP@0.5 half_ripe | AP@0.5 ripe | AP@0.5 rotten |
|---|---|---|---|---|---|---|---|
| COCO model | 0.000 | 0.000 | 0.000 | 0.00 | 0.00 | 0.00 | 0.00 |
| Text: class names | 0.101 | 0.820 | 0.713 | 0.01 | 0.22 | 0.16 | 0.02 |
| Text: descriptions | 0.403 | 0.930 | 0.821 | 0.64 | 0.39 | 0.32 | 0.25 |
| Examples: 1-shot | 0.265 | 0.923 | 0.808 | 0.34 | 0.17 | 0.31 | 0.23 |
| Examples: 5-shot | 0.269 | 0.947 | 0.824 | 0.28 | 0.26 | 0.41 | 0.12 |
| Examples: 10-shot | 0.341 | 0.948 | 0.825 | 0.45 | 0.31 | 0.29 | 0.31 |

Reproduce: `python scripts/class_agnostic_map.py tomato-quality`
