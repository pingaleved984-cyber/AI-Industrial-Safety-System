"""
Compare PPE models on the held-out TEST split: accuracy and CPU speed.

Why: a single accuracy number says little. Comparing the old CPU-trained
model with the GPU-retrained one (and two image sizes) shows the
accuracy / speed trade-off and justifies which model the system uses.

Run from the project folder:
    python compare_models.py

Writes the table to docs/model_comparison.md (for the README / report).
"""

import time
from pathlib import Path

import yaml
from ultralytics import YOLO

PROJECT = Path(__file__).resolve().parent
DATASET = PROJECT / "datasets"

CANDIDATES = {
    "Original (CPU, 2x30 epochs)": PROJECT / "runs/ppe/safety_model/weights/best.pt",
    "Retrained YOLO11n (GPU, batch 32)": PROJECT / "runs/ppe/ppe_v2_n/weights/best.pt",
    "Fine-tuned original (GPU, batch 8)": PROJECT / "runs/ppe/ppe_v2_ft/weights/best.pt",
}
KEY_CLASSES = ["Person", "Hardhat", "NO-Hardhat", "Safety Vest", "NO-Safety Vest"]
SIZES = [640, 480]


def data_yaml():
    """A copy of data.yaml that points at this folder (works on any machine)."""
    config = yaml.safe_load(open(DATASET / "data.yaml", encoding="utf-8"))
    config["path"] = str(DATASET)
    config.pop("roboflow", None)
    out = PROJECT / "runs" / "data_compare.yaml"
    out.parent.mkdir(exist_ok=True)
    yaml.safe_dump(config, open(out, "w", encoding="utf-8"))
    return out


def cpu_speed(model, size, images):
    model.predict(str(images[0]), imgsz=size, device="cpu", verbose=False)  # warm-up
    start = time.perf_counter()
    for image in images:
        model.predict(str(image), imgsz=size, device="cpu", verbose=False)
    return (time.perf_counter() - start) / len(images) * 1000


def main():
    data = data_yaml()
    images = sorted((DATASET / "test" / "images").glob("*.jpg"))[:30]
    rows = []
    for name, weights in CANDIDATES.items():
        if not weights.exists():
            print(f"Skipping {name}: {weights.relative_to(PROJECT)} not found")
            continue
        model = YOLO(str(weights))
        for size in SIZES:
            print(f"Evaluating {name} at {size}px ...")
            r = model.val(data=str(data), split="test", imgsz=size, batch=8, device="cpu",
                          plots=False, verbose=False, project=str(PROJECT / "runs" / "compare"),
                          name="tmp", exist_ok=True)
            per_class = {model.names[c]: r.box.ap50[i] for i, c in enumerate(r.box.ap_class_index)}
            ms = cpu_speed(model, size, images)
            rows.append([name, size, r.box.map50, r.box.map, r.box.mp, r.box.mr, ms, 1000 / ms,
                         *[per_class.get(c, float("nan")) for c in KEY_CLASSES]])

    header = ["Model", "Img px", "mAP50", "mAP50-95", "Precision", "Recall", "CPU ms/img", "Max FPS",
              *[f"{c} AP50" for c in KEY_CLASSES]]
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for row in rows:
        cells = [row[0], str(row[1])] + [f"{v:.3f}" for v in row[2:6]] + \
                [f"{row[6]:.0f}", f"{row[7]:.1f}"] + [f"{v:.2f}" for v in row[8:]]
        lines.append("| " + " | ".join(cells) + " |")
    table = "\n".join(lines)
    print("\n" + table)

    out = PROJECT / "docs" / "model_comparison.md"
    out.parent.mkdir(exist_ok=True)
    out.write_text("# Model comparison (test split, 82 images, CPU)\n\n" + table + "\n", encoding="utf-8")
    print(f"\nSaved to {out.relative_to(PROJECT)}")

    if rows:
        best = max(rows, key=lambda r: r[2])
        print(f"Most accurate: {best[0]} at {best[1]}px (mAP50 {best[2]:.3f}, {best[7]:.1f} FPS max)")


if __name__ == "__main__":
    main()
