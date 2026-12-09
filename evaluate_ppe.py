
from pathlib import Path
from ultralytics import YOLO

PROJECT_DIR = Path(__file__).resolve().parent

MODEL_PATH = (
    PROJECT_DIR / "runs" / "ppe" / "safety_model"
    / "weights" / "best.pt"
)

DATA_YAML = PROJECT_DIR / "datasets" / "data.yaml"

if not MODEL_PATH.exists():
    raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

model = YOLO(str(MODEL_PATH))

print("Evaluating PPE model on the validation dataset...")

metrics = model.val(
    data=str(DATA_YAML),
    split="val",
    imgsz=640,
    batch=4,
    workers=2,
    plots=True,
    project=str(PROJECT_DIR / "runs" / "ppe_evaluation"),
    name="validation",
    exist_ok=True
)

print("\nVALIDATION RESULTS")
print(f"mAP50:     {metrics.box.map50:.4f}")
print(f"mAP50-95:  {metrics.box.map:.4f}")
print(f"Precision: {metrics.box.mp:.4f}")
print(f"Recall:    {metrics.box.mr:.4f}")

print("\nEvaluation complete.")
print("Check runs/ppe_evaluation/validation for results.")
