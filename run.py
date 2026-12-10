"""Run YOLO26n object detection on an Intel CPU with OpenVINO."""

import argparse
from pathlib import Path

from inference import IMAGE_SIZE, ROOT, load_model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", nargs="?", type=Path, help="Local image or video. Defaults to the sample image.")
    args = parser.parse_args()
    if args.source is not None and not args.source.is_file():
        parser.error(f"Input file does not exist: {args.source}")

    model = load_model("yolo26n", nms_free=True)
    from ultralytics.utils import ASSETS

    source = args.source or ASSETS / "bus.jpg"
    results = model.predict(
        source=str(source),
        device="cpu",
        imgsz=IMAGE_SIZE,
        save=True,
        stream=True,
        project=str(ROOT / "runs"),
        name="predict",
    )
    for _ in results:
        pass  # Process and save each result without retaining the video's frames.


if __name__ == "__main__":
    main()
