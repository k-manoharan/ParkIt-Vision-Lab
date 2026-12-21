import os
import platform
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional

os.environ.setdefault("YOLO_CONFIG_DIR", r"C:\Users\manoh\Downloads\Parkit Model\ParkIt-Vision-Lab\.ultralytics")
os.makedirs(os.environ["YOLO_CONFIG_DIR"], exist_ok=True)

import torch
from PIL import Image
from ultralytics import YOLO

LAB_DIR = Path(r"C:\Users\manoh\Downloads\Parkit Model\ParkIt-Vision-Lab")
MODELS_DIR = LAB_DIR / "models"

EXPERIMENTS_REGISTRY = {
    "exp_a": {
        "id": "exp_a",
        "name": "Experiment A — YOLOv8n (Custom)",
        "weights": MODELS_DIR / "exp_a_yolov8n_best.pt",
        "description": "YOLOv8n trained 35 epochs (best at 25) on 701 train / 136 val images.",
        "eval_metrics": {
            "val_mAP50": 0.643,
            "val_mAP50_95": 0.527,
            "test_mAP50": 0.597,
            "test_mAP50_95": 0.482,
        },
    },
    "exp_b": {
        "id": "exp_b",
        "name": "Experiment B — Reserved",
        "weights": MODELS_DIR / "exp_b_best.pt",
        "description": "Future experiment slot (not yet trained).",
        "eval_metrics": None,
    },
}

_loaded_models: Dict[str, YOLO] = {}


def get_hardware_info() -> Dict[str, Any]:
    cuda_ok = torch.cuda.is_available()
    return {
        "device": "cuda" if cuda_ok else "cpu",
        "cuda_available": cuda_ok,
        "cpu_threads": torch.get_num_threads(),
        "processor": platform.processor() or "Unknown",
        "python": platform.python_version(),
        "torch": torch.__version__,
    }


def list_experiments() -> List[Dict[str, Any]]:
    out = []
    for key, exp in EXPERIMENTS_REGISTRY.items():
        w: Path = exp["weights"]
        available = w.exists()
        size_mb = round(w.stat().st_size / (1024 * 1024), 2) if available else None
        out.append({
            "id": exp["id"],
            "name": exp["name"],
            "available": available,
            "weights_path": str(w.name),
            "size_mb": size_mb,
            "description": exp["description"],
            "eval_metrics": exp["eval_metrics"],
        })
    return out


def get_model(exp_id: str = "exp_a") -> YOLO:
    if exp_id not in EXPERIMENTS_REGISTRY:
        raise ValueError(f"Unknown experiment: {exp_id}")
    w: Path = EXPERIMENTS_REGISTRY[exp_id]["weights"]
    if not w.exists():
        raise FileNotFoundError(f"Model weights not found: {w}")
    if exp_id not in _loaded_models:
        _loaded_models[exp_id] = YOLO(str(w))
    return _loaded_models[exp_id]


def predict_image(
    img_path: Path,
    exp_id: str = "exp_a",
    conf: float = 0.25,
    iou: float = 0.45,
) -> Dict[str, Any]:
    model = get_model(exp_id)
    with Image.open(img_path) as im:
        width, height = im.size

    t0 = time.perf_counter()
    results = model.predict(source=str(img_path), conf=conf, iou=iou, device="cpu", verbose=False)
    elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)
    fps = round(1000.0 / elapsed_ms, 2) if elapsed_ms > 0 else 0.0

    detections = []
    class_counts = Counter()
    confidences = []

    if results:
        r = results[0]
        names = r.names
        for b in r.boxes:
            cid = int(b.cls[0].item())
            cname = names.get(cid, str(cid))
            score = round(float(b.conf[0].item()), 4)
            x1, y1, x2, y2 = [round(float(v), 2) for v in b.xyxy[0].tolist()]
            detections.append({
                "class_id": cid,
                "class_name": cname,
                "confidence": score,
                "bbox_xyxy": [x1, y1, x2, y2],
            })
            class_counts[cname] += 1
            confidences.append(score)

    w_path: Path = EXPERIMENTS_REGISTRY[exp_id]["weights"]
    return {
        "experiment_id": exp_id,
        "model_name": w_path.name,
        "model_size_mb": round(w_path.stat().st_size / (1024 * 1024), 2),
        "image_width": width,
        "image_height": height,
        "inference_ms": elapsed_ms,
        "fps": fps,
        "total_detections": len(detections),
        "class_counts": dict(class_counts),
        "confidences": confidences,
        "detections": detections,
    }
