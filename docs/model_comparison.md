# Model comparison (test split, 82 images, CPU)

| Model | Img px | mAP50 | mAP50-95 | Precision | Recall | CPU ms/img | Max FPS | Person AP50 | Hardhat AP50 | NO-Hardhat AP50 | Safety Vest AP50 | NO-Safety Vest AP50 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Original (CPU, 2x30 epochs) | 640 | 0.401 | 0.284 | 0.518 | 0.408 | 58 | 17.1 | 0.74 | 0.69 | 0.40 | 0.64 | 0.55 |
| Original (CPU, 2x30 epochs) | 480 | 0.377 | 0.254 | 0.544 | 0.341 | 39 | 25.5 | 0.69 | 0.62 | 0.40 | 0.51 | 0.52 |
| Retrained YOLO11n (GPU, batch 32) | 640 | 0.538 | 0.379 | 0.750 | 0.478 | 68 | 14.6 | 0.75 | 0.74 | 0.46 | 0.70 | 0.64 |
| Retrained YOLO11n (GPU, batch 32) | 480 | 0.491 | 0.360 | 0.697 | 0.454 | 38 | 26.3 | 0.70 | 0.67 | 0.47 | 0.67 | 0.62 |
| Fine-tuned original (GPU, batch 8) | 640 | 0.519 | 0.372 | 0.616 | 0.496 | 66 | 15.1 | 0.73 | 0.73 | 0.47 | 0.64 | 0.60 |
| Fine-tuned original (GPU, batch 8) | 480 | 0.494 | 0.339 | 0.566 | 0.481 | 44 | 22.5 | 0.70 | 0.69 | 0.48 | 0.62 | 0.58 |
