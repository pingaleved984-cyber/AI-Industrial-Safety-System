"""
Measure what the AI verification stage adds, on the held-out test images.

    python eval_ai_verifier.py              # uses the model + settings in config.yaml
    python eval_ai_verifier.py --max-calls 40

For every worker the YOLO pipeline finds, each required PPE item gets a
"claim" (worn / missing / unknown). The AI is asked about:
  * every "missing" claim  - does the AI filter out false alarms?
  * "unknown" items        - can the AI fill the gaps YOLO leaves?
Each answer is compared with the hand-made labels of the test set.

Answers are cached in docs/ai_eval_cache.json, so if the free quota runs
out you can simply run the script again later and it continues.
Results: docs/ai_verification_results.md
"""

import argparse
import json
import sys
import time
from pathlib import Path

import cv2

PROJECT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT / "detection"))

from ai_verifier import AIVerifier, crop_worker  # noqa: E402
from config_loader import load_config, project_path  # noqa: E402
from ppe_detector import Detection, PPEDetector, assign_ppe_to_workers  # noqa: E402
from tracker import iou  # noqa: E402

TEST = PROJECT / "datasets" / "test"
CACHE = PROJECT / "docs" / "ai_eval_cache.json"
REPORT = PROJECT / "docs" / "ai_verification_results.md"


def class_names():
    import yaml
    with open(PROJECT / "datasets" / "data.yaml", encoding="utf-8") as handle:
        return yaml.safe_load(handle)["names"]


def gt_workers(label_file, w, h, names):
    persons, ppe = [], []
    for line in open(label_file, encoding="utf-8"):
        parts = line.split()
        if len(parts) != 5:
            continue
        c, cx, cy, bw, bh = int(parts[0]), *map(float, parts[1:])
        box = ((cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h)
        det = Detection(names[c], 1.0, box)
        (persons if names[c] == "Person" else ppe).append(det)
    workers, _ = assign_ppe_to_workers(persons, ppe)
    return workers


def match(gts, preds, threshold=0.5):
    pairs = sorted(((iou(g.box, p.box), gi, pi) for gi, g in enumerate(gts)
                    for pi, p in enumerate(preds)), reverse=True)
    used_g, used_p, result = set(), set(), {}
    for overlap, gi, pi in pairs:
        if overlap < threshold or gi in used_g or pi in used_p:
            continue
        used_g.add(gi); used_p.add(pi); result[pi] = gi
    return result


def collect_claims(config, names):
    model = config["model"]
    detector = PPEDetector(project_path(model["ppe_weights"]), person_conf=model["person_conf"],
                           ppe_conf=model["ppe_conf"], imgsz=model["imgsz"])
    required = list(config["required_ppe"])
    claims = []
    for image_path in sorted((TEST / "images").glob("*.jpg")):
        image = cv2.imread(str(image_path))
        h, w = image.shape[:2]
        gts = gt_workers(TEST / "labels" / (image_path.stem + ".txt"), w, h, names)
        preds, _, _ = detector.detect(image)
        matched = match(gts, preds)
        for pi, worker in enumerate(preds):
            gt = gts[matched[pi]] if pi in matched else None
            for item in required:
                claims.append(dict(
                    key=f"{image_path.name}|{pi}|{item}",
                    image=image_path.name, box=[round(v, 1) for v in worker.box], item=item,
                    yolo=worker.status(item),
                    truth=gt.status(item) if gt is not None else "no_person_label",
                ))
    return claims


def ask_all(claims, verifier, max_calls, rpm):
    cache = json.loads(CACHE.read_text(encoding="utf-8")) if CACHE.exists() else {}
    worker_keys = {}
    for claim in claims:   # one AI call per worker answers all its items
        if claim["yolo"] in ("missing", "unknown"):
            worker_keys.setdefault(f'{claim["image"]}|{tuple(claim["box"])}', []).append(claim)
    # missing-PPE workers first: they matter most
    order = sorted(worker_keys.items(), key=lambda kv: not any(c["yolo"] == "missing" for c in kv[1]))
    calls, gap = 0, 60.0 / max(1, rpm)
    for key, items in order:
        if key in cache:
            continue
        if calls >= max_calls:
            print(f"Stopped after {calls} calls (--max-calls). Run again to continue.")
            break
        image = cv2.imread(str(TEST / "images" / items[0]["image"]))
        missing = [c["item"] for c in items if c["yolo"] == "missing"]
        result = verifier.verify(crop_worker(image, items[0]["box"]),
                                 "PPE_VIOLATION" if missing else "CHECK", missing)
        calls += 1
        if result["verdict"] == "error":
            print("AI error:", result["note"])
            if "429" in result["note"]:
                print("Free quota reached - wait a minute (or until tomorrow) and run again.")
                break
            continue
        cache[key] = result["answer"]
        CACHE.parent.mkdir(exist_ok=True)
        CACHE.write_text(json.dumps(cache, indent=1), encoding="utf-8")
        print(f"[{calls}] {key}: {result['note'][:110]}")
        time.sleep(gap)
    for key, items in worker_keys.items():
        for claim in items:
            answer = cache.get(key)
            if answer is not None:
                claim["ai_person"] = bool(answer.get("is_real_person", True))
                claim["ai"] = answer.get(claim["item"], "not_visible")
    return calls


def summarise(claims):
    lines = []
    missing = [c for c in claims if c["yolo"] == "missing" and "ai" in c]
    judged = [c for c in missing if c["truth"] in ("worn", "missing")]
    kept = [c for c in judged if c["ai_person"] and c["ai"] != "worn"]
    rejected = [c for c in judged if not (c["ai_person"] and c["ai"] != "worn")]
    tp_before = sum(c["truth"] == "missing" for c in judged)
    tp_after = sum(c["truth"] == "missing" for c in kept)
    fa_before = len(judged) - tp_before
    fa_after = len(kept) - tp_after
    lines += [
        "## 1. Filtering false alarms (YOLO said 'missing')",
        "",
        "| | YOLO only | YOLO + AI check |",
        "|---|---|---|",
        f"| Violations raised (with a label to check against) | {len(judged)} | {len(kept)} |",
        f"| Correct (label also says missing) | {tp_before} | {tp_after} |",
        f"| False alarms (label says worn) | {fa_before} | {fa_after} |",
        f"| Violation precision | {tp_before / max(1, len(judged)):.3f} | {tp_after / max(1, len(kept)):.3f} |",
        "",
        f"AI rejected {len(rejected)} claims: {fa_before - fa_after} false alarms removed, "
        f"{tp_before - tp_after} real violations wrongly removed.",
        "",
    ]
    unknown = [c for c in claims if c["yolo"] == "unknown" and "ai" in c and c["truth"] in ("worn", "missing")]
    decided = [c for c in unknown if c["ai"] in ("worn", "missing")]
    correct = sum(c["ai"] == c["truth"] for c in decided)
    newly_found = sum(c["ai"] == "missing" and c["truth"] == "missing" for c in decided)
    new_false = sum(c["ai"] == "missing" and c["truth"] == "worn" for c in decided)
    worn_ok = sum(c["ai"] == "worn" and c["truth"] == "worn" for c in decided)
    worn_bad = sum(c["ai"] == "worn" and c["truth"] == "missing" for c in decided)
    gt_missing = sum(c["truth"] == "missing" for c in claims)
    lines += [
        "## 2. Filling gaps (YOLO said 'unknown')",
        "",
        f"* Items YOLO could not judge (and the label can): {len(unknown)}",
        f"* AI gave an answer for: {len(decided)} ({len(decided) / max(1, len(unknown)):.0%})",
        f"* AI answers that match the label: {correct} / {len(decided)}"
        f" ({correct / max(1, len(decided)):.1%})",
        f"* Real violations found only by the AI: {newly_found}",
        f"* Wrong violations the AI would add (label says worn): {new_false}",
        f"* AI said worn: {worn_ok} correct, {worn_bad} wrong",
        "",
        "## 3. Combined (YOLO violations kept by the AI + violations the AI adds)",
        "",
        f"* Labelled violations among detected workers: {gt_missing}",
        f"* Found by YOLO alone: {tp_before} ({tp_before / max(1, gt_missing):.1%}),"
        f" false alarms {fa_before}",
        f"* Found by YOLO + AI: {tp_after + newly_found} ({(tp_after + newly_found) / max(1, gt_missing):.1%}),"
        f" false alarms {fa_after + new_false}",
        "",
    ]
    return lines, dict(raised_before=len(judged), raised_after=len(kept), tp_before=tp_before,
                       tp_after=tp_after, false_alarms_before=fa_before, false_alarms_after=fa_after,
                       unknown_items=len(unknown), ai_decided=len(decided), ai_correct=correct,
                       new_violations=newly_found, new_false_violations=new_false,
                       ai_worn_correct=worn_ok, ai_worn_wrong=worn_bad, gt_missing=gt_missing)


def main():
    parser = argparse.ArgumentParser(description="Evaluate the AI verification stage")
    parser.add_argument("--max-calls", type=int, default=150, help="AI calls in this run")
    parser.add_argument("--rpm", type=int, default=None, help="AI calls per minute")
    args = parser.parse_args()

    config = load_config()
    verifier = AIVerifier(config)
    if not verifier.ready:
        print("No Gemini API key found - run  python setup_ai.py  first.")
        return 1
    rpm = args.rpm or int(config.get("ai", {}).get("max_requests_per_minute", 10))
    print(f"Model: {verifier.model}. Running YOLO on the test images ...")
    claims = collect_claims(config, class_names())
    print(f"{len(claims)} worker-item claims. Asking the AI (max {args.max_calls} calls, {rpm}/min) ...")
    calls = ask_all(claims, verifier, args.max_calls, rpm)

    lines, numbers = summarise(claims)
    header = [
        "# AI verification results (test split)",
        "",
        f"Detector: `{config['model']['ppe_weights']}` at {config['model']['imgsz']} px. "
        f"AI model: `{verifier.model}`. AI calls this run: {calls}.",
        "Ground truth: labelled Person + PPE boxes; workers matched at IoU >= 0.5.",
        "",
    ]
    REPORT.parent.mkdir(exist_ok=True)
    (PROJECT / "docs" / "ai_eval_claims.json").write_text(
        json.dumps([c for c in claims if "ai" in c], indent=1), encoding="utf-8")
    REPORT.write_text("\n".join(header + lines), encoding="utf-8")
    (PROJECT / "docs" / "ai_verification_results.json").write_text(json.dumps(numbers, indent=1),
                                                                   encoding="utf-8")
    print("\n".join(lines))
    print(f"Saved {REPORT.relative_to(PROJECT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
