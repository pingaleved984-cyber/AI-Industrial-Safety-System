
from pathlib import Path
from ultralytics import YOLO

PROJECT_DIR = Path(__file__).resolve().parent

MODEL_PATH = (
    PROJECT_DIR
    / "runs"
    / "ppe"
    / "safety_model"
    / "weights"
    / "best.pt"
)

DATA_YAML = PROJECT_DIR / "datasets" / "data.yaml"

# Step 1: Check that both files exist
if not MODEL_PATH.exists():
    raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

if not DATA_YAML.exists():
    raise FileNotFoundError(f"Dataset config not found: {DATA_YAML}")

# Step 2: Load the trained model
model = YOLO(str(MODEL_PATH))

print("\nPPE MODEL LOADED SUCCESSFULLY")
print("\nDetected class names:")

for class_id, class_name in model.names.items():
    print(f"{class_id}: {class_name}")


# Step 3: Find several test images
test_images = PROJECT_DIR / "datasets" / "test" / "images"

image_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

images = [
    path for path in test_images.iterdir()
    if path.is_file() and path.suffix.lower() in image_extensions
] if test_images.exists() else []

if not images:
    print("No test images found:", test_images)
else:
    print(f"\nTesting {min(10, len(images))} images...")

    for sample_image in images[:10]:
        results = model.predict(
            source=str(sample_image),
            conf=0.10,
            save=True,
            project=str(PROJECT_DIR / "runs" / "ppe_validation"),
            name="multiple_samples",
            exist_ok=True,
            verbose=False
        )

        detected = []

        for box in results[0].boxes:
            class_id = int(box.cls[0])
            confidence = float(box.conf[0])
            class_name = model.names[class_id]
            detected.append(f"{class_name} ({confidence:.2f})")

        print(f"\nImage: {sample_image.name}")

        if detected:
            print("Detections:", ", ".join(detected))
        else:
            print("Detections: None")
    
    print("\nAnnotated images saved in:")
    print(PROJECT_DIR / "runs" / "ppe_validation" / "multiple_samples")

# Step 4: Predict objects in one image
    results = model.predict(
        source=str(sample_image),
        conf=0.25,
        save=True,
        project=str(PROJECT_DIR / "runs" / "ppe_validation"),
        name="sample",
        exist_ok=True
    )

    print("\nPredictions:")
    for box in results[0].boxes:
        class_id = int(box.cls[0])
        confidence = float(box.conf[0])
        class_name = model.names[class_id]

        print(f"{class_name}: {confidence:.2f}")

    print("\nAnnotated image saved in:")
    print(PROJECT_DIR / "runs" / "ppe_validation" / "sample")
