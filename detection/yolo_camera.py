"""
AI-Powered Industrial Safety Intelligence System - live monitor.

Examples (run from the project folder, with the venv active):

    python detection/yolo_camera.py                         # webcam 0
    python detection/yolo_camera.py --source demo.mp4       # video file
    python detection/yolo_camera.py --source datasets/test/images   # folder of images
    python detection/yolo_camera.py --source demo.mp4 --save-video output.mp4

Press Q (or Esc) in the video window to stop.
"""

import argparse
import sys
import time
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent))

from config_loader import load_config, project_path  # noqa: E402
from database import initialize_database, save_incident  # noqa: E402
from ppe_detector import PPEDetector  # noqa: E402
from safety_monitor import SafetyMonitor  # noqa: E402

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
WINDOW = "Industrial Safety System"


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Industrial safety live monitor")
    parser.add_argument("--source", default="0",
                        help="camera index (0), video file, image file or image folder")
    parser.add_argument("--config", default=None, help="path to config.yaml")
    parser.add_argument("--no-display", action="store_true",
                        help="run without opening a window")
    parser.add_argument("--save-video", default=None,
                        help="write the annotated video to this .mp4 file")
    parser.add_argument("--max-frames", type=int, default=0,
                        help="stop after this many frames (0 = no limit)")
    parser.add_argument("--no-log", action="store_true",
                        help="do not write incidents to the database")
    return parser.parse_args(argv)


def resolve_source(source):
    """Return (kind, value): kind is camera | video | images."""
    if str(source).isdigit():
        return "camera", int(source)
    path = Path(source)
    if not path.is_absolute() and not path.exists():
        path = project_path(source)
    if path.is_dir():
        images = sorted(p for p in path.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS)
        if not images:
            raise FileNotFoundError(f"No images found in {path}")
        return "images", images
    if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
        return "images", [path]
    if path.is_file():
        return "video", path
    raise FileNotFoundError(f"Source not found: {source}")


def open_capture(kind, value):
    capture = cv2.VideoCapture(value if kind == "camera" else str(value))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open {kind}: {value}")
    return capture


def frames_from_capture(kind, value, max_failed_reads):
    """Yield (frame, label). Reconnects a camera after repeated failures."""
    capture = open_capture(kind, value)
    failures = 0
    try:
        while True:
            ok, frame = capture.read()
            if ok:
                failures = 0
                yield frame, str(value) if kind == "video" else f"camera:{value}"
                continue
            if kind == "video":
                print("End of video.")
                return
            failures += 1
            if failures >= max_failed_reads:
                print("Camera not responding - reconnecting...")
                capture.release()
                time.sleep(1.0)
                try:
                    capture = open_capture(kind, value)
                except RuntimeError as error:
                    print(error)
                    return
                failures = 0
            time.sleep(0.03)
    finally:
        capture.release()


def main(argv=None):
    args = parse_args(argv)
    config = load_config(args.config) if args.config else load_config()

    weights = project_path(config["model"]["ppe_weights"])
    if not weights.exists():
        print(f"PPE model not found: {weights}")
        return 1

    print("Loading PPE model:", weights)
    detector = PPEDetector(
        weights,
        person_conf=config["model"]["person_conf"],
        ppe_conf=config["model"]["ppe_conf"],
        imgsz=config["model"]["imgsz"],
    )

    if not args.no_log:
        initialize_database()

    kind, value = resolve_source(args.source)
    if kind == "images":
        # Each still image is an independent scene: log at once, no cooldown
        config["incidents"]["confirm_frames"] = 1
        config["incidents"]["cooldown_seconds"] = 0

    monitor = SafetyMonitor(
        config, detector, save_incident=None if args.no_log else save_incident
    )

    display = not args.no_display
    writer = None
    frame_count = 0
    incidents = 0
    fps = None
    last_time = time.perf_counter()
    image_delay = int(config["camera"]["image_delay_ms"])

    if kind == "images":
        def frames():
            for path in value:
                image = cv2.imread(str(path))
                if image is None:
                    print("Could not read", path)
                    continue
                monitor.reset()
                yield image, path.name
        frame_source = frames()
    else:
        frame_source = frames_from_capture(kind, value, config["camera"]["max_failed_reads"])

    print("Industrial Safety System started. Press Q to stop.")

    try:
        for frame, label in frame_source:
            annotated, result = monitor.process(frame, source_label=label, fps=fps)

            now = time.perf_counter()
            instant = 1.0 / max(now - last_time, 1e-6)
            fps = instant if fps is None else 0.9 * fps + 0.1 * instant
            last_time = now

            frame_count += 1
            if result.incident_id:
                incidents += 1
                print(f"Incident saved: ID={result.incident_id} {result.condition} "
                      f"Risk={result.risk_level} Score={result.risk_score} "
                      f"Snapshot={result.snapshot_path}")
            if kind == "images":
                missing = ", ".join(sorted(result.missing_items)) or "-"
                print(f"{label}: workers={result.worker_count} "
                      f"zone={result.workers_in_zone} missing={missing} "
                      f"risk={result.risk_score}/{result.risk_level}")

            if args.save_video:
                if writer is None:
                    h, w = annotated.shape[:2]
                    writer_size = (w, h)
                    rate = 1.0 if kind == "images" else 20.0
                    writer = cv2.VideoWriter(
                        str(args.save_video), cv2.VideoWriter_fourcc(*"mp4v"), rate, writer_size
                    )
                out = annotated
                if (out.shape[1], out.shape[0]) != writer_size:
                    out = cv2.resize(out, writer_size)
                writer.write(out)

            if display:
                cv2.imshow(WINDOW, annotated)
                key = cv2.waitKey(image_delay if kind == "images" else 1) & 0xFF
                if key in (ord("q"), ord("Q"), 27):
                    break

            if args.max_frames and frame_count >= args.max_frames:
                break
    except KeyboardInterrupt:
        pass
    finally:
        if writer is not None:
            writer.release()
        if display:
            cv2.destroyAllWindows()

    print(f"Industrial Safety System stopped. Frames: {frame_count}, incidents logged: {incidents}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
