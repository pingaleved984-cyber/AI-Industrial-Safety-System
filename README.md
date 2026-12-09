# AI-Powered Industrial Safety Intelligence System

Real-time computer-vision system that watches a work site through a camera or video. It detects workers, checks each worker's **hard hat and safety vest**, flags anyone entering a **restricted zone**, and scores the situation on a **0–100 risk scale**. Every incident goes into **SQLite** with a snapshot and appears on a live **Streamlit** dashboard.

![PPE violation example](docs/images/ppe_violation_example.jpg)

## Features

- **Worker detection and counting**: a custom YOLO11 model trained on 25 construction-site classes.
- **Per-worker PPE compliance**: helmet, vest and mask detections are matched to the worker they belong to. Each worker is labelled `OK`, `NO` or `?` per item.
- **Restricted-zone intrusion**: a polygon you can draw by clicking on the live camera picture (`--draw-zone`). Each worker is tested by their **foot point** when the feet are visible (fixed CCTV view), or by their **body centre** when the feet are cut off (close-up webcam). This is set by `check_point: auto | foot | center` in `config.yaml`.
- **Worker tracking**: each person keeps a stable ID across frames (IoU tracker, no extra dependencies). The system logs one incident per person per violation and measures each person's own time in the zone.
- **Multi-factor risk engine**: zone entry, each missing PPE item, number of workers at risk and time spent in the zone. Levels are LOW, MEDIUM and HIGH.
- **Incident logging**: three incident types (`PPE_VIOLATION`, `RESTRICTED_ZONE`, `ZONE_AND_PPE`). A condition must last 3 frames before it is logged, and each type has a 10 s cooldown, so detection flicker does not flood the database.
- **Evidence snapshots**: an annotated JPEG is saved for every incident.
- **Worker near heavy machinery**: excavators, loaders, dump trucks and other vehicles are detected. A worker closer than half their own height to one is flagged and raises the risk. A person sitting in the cab is recognised as the operator and is not flagged.
- **Alerts**: a beep on the monitoring PC, plus an optional Telegram message with the incident photo, for HIGH-risk incidents (set in `config.yaml`).
- **Live dashboard**: the annotated camera feed with current risk, warnings and a per-worker table, updated every second, plus auto-refresh, filters (incident type, risk level, date, data source such as live camera or test images), KPIs, trend charts, the latest incident with its photo, a snapshot gallery and CSV export.
- **AI verification (two-stage AI)**: every incident is double-checked by a vision-language model (Google Gemini) in the background. The model confirms it or marks it as a false alarm, and writes a one-sentence explanation. False alarms are not sent to the phone, and the verdict is shown on the dashboard. If the AI is unreachable, alerts still go out (fail-open).
- **Any input**: webcam, video file, single image or a folder of images. It can also record the annotated output to MP4.

![Worker near heavy machinery](docs/images/machinery_example.jpg)

## Architecture

```mermaid
flowchart LR
    A[Camera / video / images] --> B[PPE detector<br/>YOLO11n, 25 classes]
    B --> C[Match PPE to workers]
    C --> T[Tracker<br/>stable worker IDs]
    T --> M[Machinery proximity<br/>worker vs excavator, truck...]
    M --> D[Restricted-zone check<br/>foot or centre point in polygon]
    D --> E[Risk engine<br/>0-100, LOW/MEDIUM/HIGH]
    E --> F[Incident tracker<br/>3-frame confirm + cooldown]
    F --> G[(SQLite<br/>safety_incidents.db)]
    F --> H[Snapshots]
    F --> V[AI verification<br/>Gemini vision model]
    V --> K[Alerts<br/>beep / Telegram]
    V --> G
    G --> I[Streamlit dashboard]
    H --> I
    E --> J[Live annotated video]
    J --> I
```

| File | Role |
| --- | --- |
| `detection/yolo_camera.py` | Main program: reads the input, runs the monitor, shows and records video |
| `detection/safety_monitor.py` | Zone check, risk, incident decisions, on-screen annotation |
| `detection/ppe_detector.py` | Runs the PPE model and matches equipment to workers |
| `detection/tracker.py` | Keeps a stable ID per worker across frames |
| `detection/alerts.py` | Sound and Telegram alerts |
| `detection/ai_verifier.py` | Stage-2 AI check of incidents with Gemini (background thread) |
| `detection/live_status.py` | Hands the live frame and status from the monitor to the dashboard |
| `detection/risk_engine.py` | Risk score and level |
| `detection/database.py` | SQLite storage (adds new columns to older databases automatically) |
| `detection/dashboard.py` | Streamlit dashboard |
| `config.yaml` | Zone, required PPE, thresholds, cooldowns |
| `train_ppe.py`, `evaluate_ppe.py`, `validate_ppe.py` | Model training and evaluation (CPU) |
| `notebooks/retrain_ppe_colab.ipynb` | Retrain the model on a free Colab GPU |
| `setup_telegram.py` | One-time Telegram alert setup |
| `setup_ai.py` | One-time Gemini (AI verification) setup |
| `eval_ai_verifier.py` | Measures the AI check against the test-set labels, written to `docs/ai_verification_results.md` |
| `diagnose_ai.py` | Times simple Gemini requests per model, to find a slow or failing model |
| `compare_models.py` | Accuracy and CPU-speed comparison of all models, written to `docs/model_comparison.md` |
| `tests/` | 85 automated tests (pytest) |

## Model

The model is YOLO11n, fine-tuned on the Roboflow [Construction Site Safety](https://app.roboflow.com/ved-pingale/construction-site-safety-bdjuq/1) dataset: 717 images, 25 classes, CC BY 4.0.

Three training runs were compared on the same held-out **test split** (82 images, 806 objects, 640 px):

| Model | How it was trained | mAP50 | mAP50-95 | Precision | Recall |
| --- | --- | ---: | ---: | ---: | ---: |
| v1 | Laptop CPU, batch 4, 2 × 30 epochs | 0.401 | 0.284 | 0.518 | 0.408 |
| **v2 (used)** | **Colab T4 GPU, batch 32, up to 120 epochs, cosine LR, early stopping** | **0.537** | **0.376** | **0.750** | 0.477 |
| v2-ft | v1 fine-tuned on GPU, batch 8, AdamW, low LR (early-stopped at epoch 40) | 0.518 | 0.369 | 0.618 | **0.495** |

v2 is used because it has the highest mAP and much higher precision. That means far fewer false alarms, which matters most for a safety monitor. It is the same size as v1, so it runs at the same speed. Training notebook: `notebooks/retrain_ppe_colab.ipynb`.

Safety classes for the v2 model (test mAP50, v1 in brackets):

| Class | mAP50 |
| --- | ---: |
| Person | 0.749 (0.741) |
| Hardhat | 0.743 (0.694) |
| Safety Vest | 0.704 (0.635) |
| Mask | 0.702 (0.617) |
| NO-Safety Vest | 0.645 (0.550) |
| NO-Hardhat | 0.461 (0.400) |
| Excavator | 0.817 |
| Wheel loader | 0.735 |

The overall mean is pulled down by rare vehicle subclasses (sedan, van, truck), each with only 1–3 test examples.

Image size trade-off for the v2 model, measured on a CPU with `compare_models.py`:

| Image size | Test mAP50 | CPU time per image |
| --- | ---: | ---: |
| 640 px | 0.538 | ~68 ms |
| 480 px (default, for live video) | 0.491 | ~38 ms |

Even at 480 px, v2 beats v1 at its best setting (0.401). The full comparison is in `docs/model_comparison.md`.

## Risk scoring

| Factor | Points |
| --- | ---: |
| Worker inside restricted zone | 70 |
| Missing hard hat | 40 |
| Missing safety vest | 25 |
| Missing mask (if required) | 10 |
| Each extra worker missing PPE | +10 (max +20) |
| Each extra worker in the zone | +5 (max +15) |
| Zone occupied ≥ 10 s | +10 |
| Worker close to heavy machinery | 40 |

Score is capped at 100. **HIGH** ≥ 70, **MEDIUM** ≥ 40, otherwise **LOW**.

## Setup

Windows, Python 3.11:

```bash
python -m venv venv
venv\Scripts\activate
python -m pip install -r requirements.txt
```

## Run

From the project folder:

```bash
# Live webcam
python detection/yolo_camera.py

# A video file, saving the annotated result
python detection/yolo_camera.py --source site_video.mp4 --save-video output.mp4

# The dataset's test images (each shown for 1.5 s)
python detection/yolo_camera.py --source datasets/test/images

# Draw a new restricted zone on the live camera picture, then start monitoring
python detection/yolo_camera.py --draw-zone

# Compare all trained models (accuracy + speed)
python compare_models.py

# Dashboard (in a second terminal)
python -m streamlit run detection/dashboard.py

# Tests
python -m pytest
```

Run one command at a time. Press **Q** to stop the monitor.

**Drawing the zone:** left-click each corner, right-click to undo, **R** to reset, **Enter** to save (3 or more corners), **Esc** to cancel. The zone is saved to `config.yaml` and used from then on. The dot drawn on each worker shows the point being tested against the zone.

On Windows with Smart App Control, `pip.exe` / `streamlit.exe` may be blocked; the `python -m ...` forms above avoid this.

Edit `config.yaml` to change which PPE is required, the zone check point, the model image size (480 for speed, 640 for accuracy), the incident thresholds, or `camera: max_input_width` (large videos such as 4K are shrunk to this width first, default 1280).

## Telegram alerts (optional)

1. In Telegram, open **@BotFather**, send `/newbot`, choose a name and a username ending in `bot`, and copy the token it gives you.
2. Run `python setup_telegram.py` and paste the token when asked. The script finds your chat ID, saves both to `detection/alerts_secrets.yaml` (git-ignored, never uploaded), turns on `telegram: true` in `config.yaml`, and sends a test message.

From then on, every HIGH-risk incident sends its snapshot to your phone, at most one alert every 30 seconds.

## AI verification (optional)

YOLO runs on every frame and is fast, but it sometimes mistakes a poster for a person or a shadowed helmet for a bare head. A large vision-language model is too slow for every frame, but it is accurate and can explain what it sees. The system therefore works in two stages:

| Stage | Model | When | Job |
| --- | --- | --- | --- |
| 1 | YOLO11n (local, ~40 ms) | every frame | find possible violations |
| 2 | Gemini (cloud, ~1-3 s) | once per incident, in the background | confirm or reject, and explain |

Setup (free key from [Google AI Studio](https://aistudio.google.com) → *Get API key*):

```
python setup_ai.py          # paste the key; it is saved in the git-ignored secrets file
```

Every incident then gets an `AI check` result: **Confirmed**, **False alarm**, **Unsure** or **Check failed**. Each result comes with a short explanation, shown in the dashboard, the incident table, the CSV export and the Telegram message. Use `--no-ai` to switch the check off for one run. Calls are limited to 10 per minute so they stay inside the free quota.

To measure the benefit on the test set:

```
python eval_ai_verifier.py  # writes docs/ai_verification_results.md
```

Results on the 82 test images (deployed model, 480 px, `gemini-flash-lite-latest`, 109 AI calls):

| | YOLO only | YOLO + AI |
| --- | --- | --- |
| Labelled helmet/vest violations found (of 82) | 64 (78.0 %) | **72 (87.8 %)** |
| False alarms | **2** | 5 |
| Items YOLO could not judge (`?`) resolved | - | 37 of 42 (88 %), 86.5 % correct |

YOLO was already 97 % precise, so the AI rarely had to reject anything. Its main value is in the workers YOLO cannot judge: it found 9 violations YOLO missed. Model choice was measured with `diagnose_ai.py`: the full `gemini-flash` took about 55 s per check because of its built-in reasoning, while `gemini-flash-lite` took about 1.2 s.

**Privacy:** the AI check sends a cropped image of the worker to Google's servers. On a real site, get the workers' consent and follow local data-protection rules, or switch the check off (`ai: enabled: false`).

## Dashboard

![Dashboard](docs/images/dashboard.png)

## Limitations and future work

- The dataset is small (717 images) and mixes in unrelated scenes, which limits accuracy on rare classes such as gloves and vehicle subtypes. Next step: train on a larger, purpose-built PPE dataset such as Ultralytics Construction-PPE or SH17.
- Machinery proximity is measured in the image, not in metres. A camera calibration would be needed for real distances.
- A worker whose helmet is not visible gets the status `?`, not `NO`. Only a positive `NO-Hardhat` detection counts as a violation, which avoids false alarms.
- The zone is a fixed area of the image, so it is only meaningful when the camera does not move, as with a wall-mounted CCTV camera.
- Next steps: object tracking for per-worker dwell time, multiple zones, and sound or messaging alerts.

## Licence

Code: [MIT](LICENSE). Dataset: see below.

## Dataset licence

The dataset comes from Roboflow Universe under CC BY 4.0. Dataset images are not included in this repository.
