"""Shared OpenVINO CPU setup for the YOLO examples."""

import os
from pathlib import Path

from assets import cache_verified_download

ROOT = Path(__file__).resolve().parent
MODELS = ROOT / "models"
IMAGE_SIZE = 640
WEIGHTS_URL = "https://github.com/ultralytics/assets/releases/download/v8.4.0"
WEIGHTS_SHA256 = {
    "yolov8n": "f59b3d833e2ff32e194b5bb8e08d211dc7c5bdf144b90d2c8412c47ccfc83b36",
    "yolo11n": "0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1",
    "yolo26n": "9b09cc8bf347f0fc8a5f7657480587f25db09b34bf33b0652110fb03a8ad4fef",
}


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
        weights = model_dir / f"{name}.pt"
        other_dir = MODELS if model_dir != MODELS else MODELS / "with-nms"
        local_copy = other_dir / weights.name if name == "yolo26n" else None
        cache_verified_download(
            weights, f"{WEIGHTS_URL}/{weights.name}", WEIGHTS_SHA256[name], local_copy=local_copy
        )
        openvino_model = YOLO(str(weights)).export(
            format="openvino", device="cpu", imgsz=IMAGE_SIZE, nms=False if nms_free else None
        )
    return YOLO(str(openvino_model), task="detect")
