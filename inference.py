"""Shared OpenVINO CPU setup for the YOLO examples."""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MODELS = ROOT / "models"
IMAGE_SIZE = 640


def load_model(name, *, nms_free=False):
    os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / ".cache" / "ultralytics"))
    os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache" / "matplotlib"))
    os.environ.setdefault("OPENVINO_TELEMETRY_OPTOUT", "1")

    from ultralytics import YOLO

    # Keep the regular YOLO26 export separate from the original demo's NMS-free export.
    model_dir = MODELS / "with-nms" if name == "yolo26n" and not nms_free else MODELS
    openvino_model = model_dir / f"{name}_openvino_model"
    model_files = (f"{name}.xml", f"{name}.bin", "metadata.yaml")
    if not all((openvino_model / filename).is_file() for filename in model_files):
        model_dir.mkdir(parents=True, exist_ok=True)
        openvino_model = YOLO(str(model_dir / f"{name}.pt")).export(
            format="openvino", device="cpu", imgsz=IMAGE_SIZE, nms=False if nms_free else None
        )
    return YOLO(str(openvino_model), task="detect")
