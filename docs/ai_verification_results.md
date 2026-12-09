# AI verification results (test split)

Detector: `runs/ppe/ppe_v2_n/weights/best.pt` at 480 px. AI model: `gemini-flash-lite-latest`. AI calls this run: 0.
Ground truth: labelled Person + PPE boxes; workers matched at IoU >= 0.5.

## 1. Filtering false alarms (YOLO said 'missing')

| | YOLO only | YOLO + AI check |
|---|---|---|
| Violations raised (with a label to check against) | 66 | 65 |
| Correct (label also says missing) | 64 | 63 |
| False alarms (label says worn) | 2 | 2 |
| Violation precision | 0.970 | 0.969 |

AI rejected 1 claims: 0 false alarms removed, 1 real violations wrongly removed.

## 2. Filling gaps (YOLO said 'unknown')

* Items YOLO could not judge (and the label can): 42
* AI gave an answer for: 37 (88%)
* AI answers that match the label: 32 / 37 (86.5%)
* Real violations found only by the AI: 9
* Wrong violations the AI would add (label says worn): 3
* AI said worn: 23 correct, 2 wrong

## 3. Combined (YOLO violations kept by the AI + violations the AI adds)

* Labelled violations among detected workers: 82
* Found by YOLO alone: 64 (78.0%), false alarms 2
* Found by YOLO + AI: 72 (87.8%), false alarms 5
