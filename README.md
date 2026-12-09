# AI-Powered Industrial Safety Intelligence System

Real-time computer-vision system that watches a work site through a camera or video. It detects workers, checks each worker's **hard hat and safety vest**, flags anyone entering a **restricted zone**, and scores the situation on a **0–100 risk scale**. Every incident goes into **SQLite** with a snapshot and appears on a live **Streamlit** dashboard.

![PPE violation example](docs/images/ppe_violation_example.jpg)

## Features

- **Worker detection and counting**: a custom YOLO11 model trained on 25 construction-site classes.
- **Per-worker PPE compliance**: helmet, vest and mask detections are matched to the worker they belong to. Each worker is labelled `OK`, `NO` or `?` per item.
- **Restricted-zone intrusion**: a configurable polygon, tested against each worker's foot point.
- **Multi-factor risk engine**: zone entry, each missing PPE item, number of workers at risk and time spent in the zone. Levels are LOW, MEDIUM and HIGH.
- **Incident logging**: three incident types (`PPE_VIOLATION`, `RESTRICTED_ZONE`, `ZONE_AND_PPE`). A condition must last 3 frames before it is logged, and each type has a 10 s cooldown, so detection flicker does not flood the database.
- **Evidence snapshots**: an annotated JPEG is saved for every incident.
- **Live dashboard**: auto-refresh, filters, KPIs, trend charts, the latest incident with its photo, a snapshot gallery and CSV export.
- **Any input**: webcam, video file, single image or a folder of images. It can also record the annotated output to MP4.

## Architecture

```mermaid
flowchart LR
    A[Camera / video / images] --> B[PPE detector<br/>YOLO11n, 25 classes]
    B --> C[Match PPE to workers]
    C --> D[Restricted-zone check<br/>foot point in polygon]
    D --> E[Risk engine<br/>0-100, LOW/MEDIUM/HIGH]
    E --> F[Incident tracker<br/>3-frame confirm + cooldown]
    F --> G[(SQLite<br/>safety_incidents.db)]
    F --> H[Snapshots]
    G --> I[Streamlit dashboard]
    H --> I
    E --> J[Live annotated video]
```

| File | Role |
| --- | --- |
| `detection/yolo_camera.py` | Main program: reads the input, runs the monitor, shows and records video |
| `detection/safety_monitor.py` | Zone check, risk, incident decisions, on-screen annotation |
| `detection/ppe_detector.py` | Runs the PPE model and matches equipment to workers |
| `detection/risk_engine.py` | Risk score and level |
| `detection/database.py` | SQLite storage (adds new columns to older databases automatically) |
| `detection/dashboard.py` | Streamlit dashboard |
| `config.yaml` | Zone, required PPE, thresholds, cooldowns |
| `train_ppe.py`, `evaluate_ppe.py`, `validate_ppe.py` | Model training and evaluation |
| `tests/` | 32 automated tests (pytest) |

## Model

The model is YOLO11n, fine-tuned on the Roboflow [Construction Site Safety](https://app.roboflow.com/ved-pingale/construction-site-safety-bdjuq/1) dataset: 717 images, 25 classes, CC BY 4.0. It was trained on CPU for 2 × 30 epochs at 640 px.

Results on the held-out **test split** (82 images, 806 objects):

| Metric | Value |
| --- | ---: |
| mAP50 | 0.401 |
| mAP50-95 | 0.284 |
| Precision | 0.518 |
| Recall | 0.408 |
| Inference (CPU) | ~62 ms / image |

The safety-relevant classes score well above the overall average. The average is pulled down by rare vehicle subclasses such as sedan, van and truck.

| Class | mAP50 |
| --- | ---: |
| Person | 0.741 |
| Hardhat | 0.694 |
| Safety Vest | 0.635 |
| Mask | 0.617 |
| NO-Safety Vest | 0.550 |
| NO-Hardhat | 0.400 |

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

# Dashboard (in a second terminal)
python -m streamlit run detection/dashboard.py

# Tests
python -m pytest
```

Run one command at a time. Press **Q** to stop the monitor.

On Windows with Smart App Control, `pip.exe` / `streamlit.exe` may be blocked; the `python -m ...` forms above avoid this.

Edit `config.yaml` to move the restricted zone, change which PPE is required, or tune thresholds.

## Dashboard

![Dashboard](docs/images/dashboard.png)

## Limitations and future work

- The model is a nano model trained on a small dataset on CPU. Vest detection confuses some orange or red work clothing. Next step: retrain `yolo11s` on a GPU (Colab or Kaggle) with more data.
- A worker whose helmet is not visible gets the status `?`, not `NO`. Only a positive `NO-Hardhat` detection counts as a violation, which avoids false alarms.
- Next steps: object tracking for per-worker dwell time, multiple drawn zones, and sound or messaging alerts.

## Dataset licence

The dataset comes from Roboflow Universe under CC BY 4.0. Dataset images are not included in this repository.
