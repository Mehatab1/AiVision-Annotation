# Timed-session boxes compared with the source labels (Mixed domains)

Boxes match a source label of the same class at IoU >= 0.5. Only classes
the project and the source dataset share are compared.

| | Manual | AI-assisted |
|---|---|---|
| Images | 11 | 10 |
| Source labels | 19 | 49 |
| Boxes compared | 22 | 57 |
| Matching boxes | 14 | 38 |
| Recall (source labels found) | 0.74 | 0.78 |
| Precision (boxes that match) | 0.64 | 0.67 |
| Boxes with labels the source does not use | 0 | 29 |
| Seconds per matching box | 25.6 | 14.9 |

Time per matching box, AI-assisted vs manual: -42%.
