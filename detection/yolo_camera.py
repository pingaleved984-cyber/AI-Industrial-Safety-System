"""
AI-Powered Industrial Safety Intelligence System - live monitor.

Examples (run from the project folder, with the venv active):

    python detection/yolo_camera.py                         # webcam 0
    python detection/yolo_camera.py --source demo.mp4       # video file
    python detection/yolo_camera.py --source datasets/test/images   # folder of images
    python detection/yolo_camera.py --source demo.mp4 --save-video output.mp4
    python detection/yolo_camera.py --draw-zone             # click a new restricted zone

Press Q (or Esc) in the video window to stop.
"""

import argparse
import sys
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from config_loader import CONFIG_PATH, load_config, project_path, save_zone_polygon  # noqa: E402
from alerts import AlertManager  # noqa: E402
from database import initialize_database, save_incident, update_ai_result  # noqa: E402
from live_status import LiveWriter  # noqa: E402
from ppe_detector import PPEDetector  # noqa: E402
from safety_monitor import SafetyMonitor  # noqa: E402

DEFAULT_WEIGHTS = "runs/ppe/safety_model/weights/best.pt"   # original CPU-trained model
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
    parser.add_argument("--no-alerts", action="store_true",
                        help="turn off sound / Telegram alerts")
    parser.add_argument("--no-ai", action="store_true",
                        help="turn off the AI (Gemini) verification of incidents")
    parser.add_argument("--draw-zone", action="store_true",
                        help="click the corners of a new restricted zone before monitoring")
    return parser.parse_args(argv)


def fit_width(frame, max_width):
    """
    Shrink very large frames (e.g. 4K video) before anything else.
    The detector looks at 480-640 px anyway, so accuracy is unchanged,
    but drawing, the video window, snapshots and the dashboard feed get
    much faster. max_width 0 = never resize.
    """
    height, width = frame.shape[:2]
    if not max_width or width <= max_width:
        return frame
    scale = max_width / width
    return cv2.resize(frame, (max_width, round(height * scale)), interpolation=cv2.INTER_AREA)


def make_verifier(config, args, alert):
    """Start the background AI check if it is switched on and a key exists."""
    if args.no_ai or args.no_log or not config.get("ai", {}).get("enabled", False):
        return None
    from ai_verifier import AIVerifier, VerificationQueue
    verifier = AIVerifier(config)
    if not verifier.ready:
        print("AI verification is on but no Gemini API key was found - run  python setup_ai.py. "
              "Continuing without the AI check.")
        return None
    print(f"AI verification on (model {verifier.model}).")
    return VerificationQueue(config, verifier=verifier, store=update_ai_result, alert=alert)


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


def first_frame(kind, value):
    """Grab one frame from the source to draw the zone on."""
    if kind == "images":
        return cv2.imread(str(value[0]))
    capture = open_capture(kind, value)
    frame = None
    try:
        for _ in range(10 if kind == "camera" else 1):   # let the camera adjust exposure
            ok, grabbed = capture.read()
            if ok:
                frame = grabbed
    finally:
        capture.release()
    return frame


def draw_zone(frame, old_polygon):
    """
    Let the user click the corners of a new zone.
    Left-click: add corner · Right-click / Backspace: undo · R: reset
    Enter: save (3+ corners) · Esc: cancel.
    Returns a list of normalised (x, y) points, or None if cancelled.
    """
    window = "Draw restricted zone"
    h, w = frame.shape[:2]
    points = []

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            points.append((x, y))
        elif event == cv2.EVENT_RBUTTONDOWN and points:
            points.pop()

    cv2.namedWindow(window)
    cv2.setMouseCallback(window, on_mouse)
    old = [(int(x * w), int(y * h)) for x, y in old_polygon]
    help_lines = [
        "Left-click: add corner   Right-click: undo   R: reset",
        "Enter: save zone (3+ corners)   Esc: cancel",
    ]

    while True:
        view = frame.copy()
        if old:
            cv2.polylines(view, [np.array(old, dtype=np.int32)], True, (160, 160, 160), 1)
        if points:
            pts = np.array(points, dtype=np.int32)
            if len(points) >= 3:
                fill = view.copy()
                cv2.fillPoly(fill, [pts], (0, 0, 255))
                view = cv2.addWeighted(fill, 0.25, view, 0.75, 0)
            cv2.polylines(view, [pts], len(points) >= 3, (0, 0, 255), 2)
            for px, py in points:
                cv2.circle(view, (px, py), 5, (0, 0, 255), -1)
        for i, text in enumerate(help_lines):
            cv2.putText(view, text, (10, 25 + i * 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                        (0, 0, 0), 4, cv2.LINE_AA)
            cv2.putText(view, text, (10, 25 + i * 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                        (255, 255, 255), 1, cv2.LINE_AA)
        cv2.imshow(window, view)

        key = cv2.waitKey(20) & 0xFF
        if key in (13, 10) and len(points) >= 3:
            cv2.destroyWindow(window)
            return [(min(max(px / w, 0.0), 1.0), min(max(py / h, 0.0), 1.0)) for px, py in points]
        if key == 27:
            cv2.destroyWindow(window)
            return None
        if key in (ord("r"), ord("R")):
            points.clear()
        if key == 8 and points:
            points.pop()
        try:
            if cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                return None
        except cv2.error:
            return None


def main(argv=None):
    args = parse_args(argv)
    config = load_config(args.config) if args.config else load_config()

    weights = project_path(config["model"]["ppe_weights"])
    if not weights.exists():
        fallback = project_path(DEFAULT_WEIGHTS)
        if fallback.exists():
            print(f"PPE model not found: {weights}\nFalling back to the original model: {fallback}")
            weights = fallback
        else:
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

    if args.draw_zone:
        if args.no_display:
            print("--draw-zone needs a window; remove --no-display.")
            return 1
        frame = first_frame(kind, value)
        if frame is None:
            print("Could not read a frame to draw on.")
            return 1
        points = draw_zone(frame, config["restricted_zone"]["polygon"])
        if points is None:
            print("Zone drawing cancelled - keeping the current zone.")
        else:
            config_file = args.config or CONFIG_PATH
            saved = save_zone_polygon(points, config_file)
            config["restricted_zone"]["polygon"] = [list(p) for p in points]
            print(f"New restricted zone saved to {config_file}: {saved}")
    if kind == "images":
        # Each still image is an independent scene: log at once, no cooldown
        config["incidents"]["confirm_frames"] = 1
        config["incidents"]["cooldown_seconds"] = 0

    alert = None if (args.no_alerts or kind == "images") else AlertManager(config)
    verifier = make_verifier(config, args, alert)
    monitor = SafetyMonitor(
        config, detector, save_incident=None if args.no_log else save_incident, alert=alert,
        verifier=verifier,
    )

    live_cfg = config["live"]
    live = LiveWriter(live_cfg["interval_seconds"], live_cfg["max_width"]) \
        if live_cfg.get("enabled", True) else None

    display = not args.no_display
    writer = None
    frame_count = 0
    incidents = 0
    fps = None
    frame_times = deque(maxlen=30)   # FPS over the last 30 frames (ignores model start-up)
    image_delay = int(config["camera"]["image_delay_ms"])
    max_width = int(config["camera"].get("max_input_width", 1280) or 0)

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
            frame = fit_width(frame, max_width)
            annotated, result = monitor.process(frame, source_label=label, fps=fps)

            frame_times.append(time.perf_counter())
            if len(frame_times) >= 3:
                fps = (len(frame_times) - 1) / max(frame_times[-1] - frame_times[0], 1e-6)

            frame_count += 1
            if live is not None:
                try:
                    live.update(annotated, result, label, fps, monitor.required)
                except Exception as error:   # the dashboard feed must never stop monitoring
                    print("Live feed update failed:", error)
            if result.incident_ids:
                incidents += len(result.incident_ids)
                print(f"Incident(s) saved: IDs={result.incident_ids} {result.condition} "
                      f"Frame risk={result.risk_level} {result.risk_score} "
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
        if live is not None:
            live.stop()
        if writer is not None:
            writer.release()
        if display:
            cv2.destroyAllWindows()
        if verifier is not None:
            verifier.close()
            counts = verifier.summary()
            checked = {k: v for k, v in counts.items() if v and k != "skipped"}
            if checked:
                print("AI verification:", ", ".join(f"{k} {v}" for k, v in checked.items()))

    print(f"Industrial Safety System stopped. Frames: {frame_count}, incidents logged: {incidents}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
