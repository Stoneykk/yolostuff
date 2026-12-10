"""Compare YOLO detectors on shared COCO val2017 images using OpenVINO CPU."""

import argparse
import csv
import hashlib
import json
import tempfile
from pathlib import Path
from urllib.request import urlopen

from inference import IMAGE_SIZE, ROOT, load_model

MODEL_NAMES = ("yolov8n", "yolo11n", "yolo26n")
SAMPLE_MANIFEST = ROOT / "samples" / "coco-val2017.json"
SAMPLE_CACHE = ROOT / ".cache" / "coco-val2017"
NMS_IOU = 0.7
MATCH_IOU = 0.5


def download_samples():
    samples = json.loads(SAMPLE_MANIFEST.read_text(encoding="utf-8"))
    SAMPLE_CACHE.mkdir(parents=True, exist_ok=True)
    for sample in samples:
        path = SAMPLE_CACHE / sample["file"]
        expected = sample["sha256"]
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            print(f"Downloading {sample['case']}: {sample['url']}")
            with urlopen(sample["url"], timeout=30) as response:
                data = response.read()
            if hashlib.sha256(data).hexdigest() != expected:
                raise ValueError(f"Image checksum did not match: {sample['url']}")
            with tempfile.TemporaryDirectory(dir=SAMPLE_CACHE) as directory:
                downloaded = Path(directory) / path.name
                downloaded.write_bytes(data)
                downloaded.replace(path)
        yield sample, path


def save_ground_truth(result, objects, path):
    import cv2
    from ultralytics.utils.plotting import Annotator

    annotator = Annotator(result.orig_img.copy(), line_width=2)
    for obj in objects:
        annotator.box_label(obj["box"], obj["label"], color=(30, 150, 30))
    if not cv2.imwrite(str(path), annotator.result()):
        raise OSError(f"Could not save reference image: {path}")


def count_matches(result, objects):
    import torch
    from ultralytics.utils.metrics import box_iou

    boxes = result.boxes
    if not len(boxes) or not objects:
        return 0

    truth_boxes = torch.tensor([obj["box"] for obj in objects], dtype=torch.float32)
    overlaps = box_iou(boxes.xyxy.cpu(), truth_boxes).tolist()
    matched = set()
    for prediction in boxes.conf.argsort(descending=True).tolist():
        label = result.names[int(boxes.cls[prediction])]
        candidates = (
            index
            for index, obj in enumerate(objects)
            if obj["label"] == label and index not in matched and overlaps[prediction][index] >= MATCH_IOU
        )
        best = max(candidates, key=overlaps[prediction].__getitem__, default=None)
        if best is not None:
            matched.add(best)
    return len(matched)


def run_comparison(model_names, conf, yolo26_nms_free):
    samples = list(download_samples())
    runs = ROOT / "runs"
    runs.mkdir(exist_ok=True)
    output = Path(tempfile.mkdtemp(prefix="compare-", dir=runs))
    ground_truth = output / "ground_truth"
    ground_truth.mkdir()
    print(f"Results directory: {output}")

    settings = dict(
        device="cpu", imgsz=IMAGE_SIZE, batch=1, rect=False, conf=conf, iou=NMS_IOU, max_det=300, verbose=False
    )
    rows = []
    for name in model_names:
        nms_free = name == "yolo26n" and yolo26_nms_free
        model = load_model(name, nms_free=nms_free)
        predictions = output / (f"{name}-nms-free" if nms_free else name)
        predictions.mkdir()
        model.predict(str(samples[0][1]), **settings)  # Warm up each model before collecting timings.

        for sample, image in samples:
            result = model.predict(str(image), **settings)[0]
            filename = f"{sample['case']}_{image.name}"
            result.save(filename=str(predictions / filename))
            if name == model_names[0]:
                save_ground_truth(result, sample["objects"], ground_truth / filename)

            total = len(sample["objects"])
            detected = len(result.boxes)
            matches = count_matches(result, sample["objects"])
            rows.append({
                "model": name,
                "head": "nms-free" if nms_free else "nms",
                "image": image.name,
                "case": sample["case"],
                "conf": conf,
                "ground_truth": total,
                "detections": detected,
                "tp_iou50": matches,
                "fp_iou50": detected - matches,
                "fn_iou50": total - matches,
                **{f"{stage}_ms": round(ms, 3) for stage, ms in result.speed.items()},
            })

    summary = output / "summary.csv"
    with summary.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Summary: {summary}")


def main(model_names=MODEL_NAMES):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--conf", type=float, default=0.25, help="Shared confidence threshold (default: 0.25).")
    parser.set_defaults(yolo26_nms_free=False)
    if "yolo26n" in model_names:
        parser.add_argument(
            "--yolo26-nms-free", action="store_true", help="Use the YOLO26 NMS-free head for a separate comparison."
        )
    args = parser.parse_args()
    if not 0 < args.conf < 1:
        parser.error("--conf must be between 0 and 1, exclusive")
    run_comparison(model_names, args.conf, args.yolo26_nms_free)


if __name__ == "__main__":
    main()
