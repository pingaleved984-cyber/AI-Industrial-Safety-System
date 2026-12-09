
from pathlib import Path
from ultralytics import YOLO

# Project folders
PROJECT_DIR = Path(__file__).resolve().parent
DATASET_DIR = PROJECT_DIR / "datasets"

# Find the dataset configuration
DATA_YAML = DATASET_DIR / "data.yaml"

if not DATA_YAML.exists():
    raise FileNotFoundError(
        f"Dataset configuration not found: {DATA_YAML}"
    )

# Continue training from the previous run's last checkpoint
# (the first run started from the pretrained yolo11n.pt)
model = YOLO(
    str(
        PROJECT_DIR
        / "runs"
        / "ppe"
        / "safety_model"
        / "weights"
        / "last.pt"
    )
)

# Train the model on our PPE dataset
model.train(
    data=str(DATA_YAML),
    epochs=30,
    imgsz=640,
    batch=4,
    workers=2,
    project=str(PROJECT_DIR / "runs" / "ppe"),
    name="safety_model",
    exist_ok=True
)

print("Training finished.")
print("Check the training output folder for best.pt.")
