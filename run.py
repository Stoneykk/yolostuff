"""Run YOLO26n object detection on an Intel CPU with OpenVINO."""

import argparse
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MODELS = ROOT / "models"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", nargs="?", type=Path, help="Local image or video. Defaults to the sample image.")
    args = parser.parse_args()
    if args.source is not None and not args.source.is_file():
        parser.error(f"Input file does not exist: {args.source}")

    os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / ".cache" / "ultralytics"))
    os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache" / "matplotlib"))
    os.environ.setdefault("OPENVINO_TELEMETRY_OPTOUT", "1")

    from ultralytics import YOLO
    from ultralytics.utils import ASSETS

    weights = MODELS / "yolo26n.pt"
    openvino_model = MODELS / "yolo26n_openvino_model"
    model_files = ("yolo26n.xml", "yolo26n.bin", "metadata.yaml")
    if not all((openvino_model / filename).is_file() for filename in model_files):
        MODELS.mkdir(exist_ok=True)
        openvino_model = YOLO(str(weights)).export(format="openvino", device="cpu", imgsz=640, nms=False)

    source = args.source or ASSETS / "bus.jpg"
    model = YOLO(str(openvino_model), task="detect")
    results = model.predict(
        source=str(source),
        device="cpu",
        imgsz=640,
        save=True,
        stream=True,
        project=str(ROOT / "runs"),
        name="predict",
    )
    for _ in results:
        pass  # Process and save each result without retaining the video's frames.


if __name__ == "__main__":
    main()
