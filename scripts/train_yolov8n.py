import argparse
import csv
import json
import os
import shutil
import time
from pathlib import Path

os.environ.setdefault("YOLO_CONFIG_DIR", r"C:\Users\manoh\Downloads\Parkit Model\ParkIt-Vision-Lab\.ultralytics")
os.makedirs(os.environ["YOLO_CONFIG_DIR"], exist_ok=True)

from ultralytics import YOLO

WORKSPACE = Path(r"C:\Users\manoh\Downloads\Parkit Model")
LAB_DIR = WORKSPACE / "ParkIt-Vision-Lab"
MANIFEST_CSV = LAB_DIR / "dataset" / "split_manifest.csv"
LABELS_DIR = LAB_DIR / "annotations" / "labels"
DATASET_DIR = LAB_DIR / "dataset"
DATA_YAML = DATASET_DIR / "data.yaml"
TRAINING_DIR = LAB_DIR / "training"
MODELS_DIR = LAB_DIR / "models"
EVAL_DIR = LAB_DIR / "evaluation"
WEIGHTS_PATH = LAB_DIR / "yolov8n.pt"


def prepare_yolo_dirs():
    """Link/copy labeled images & labels into dataset/images/{split} and dataset/labels/{split}."""
    for split in ("train", "val", "test"):
        (DATASET_DIR / "images" / split).mkdir(parents=True, exist_ok=True)
        (DATASET_DIR / "labels" / split).mkdir(parents=True, exist_ok=True)

    counts = {"train": 0, "val": 0, "test": 0}
    with open(MANIFEST_CSV, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            img_id = row["image_id"]
            split = row["split"]
            lbl_src = LABELS_DIR / f"{img_id}.txt"
            if not lbl_src.exists():
                continue
            img_src = WORKSPACE / row["relative_path"]
            ext = img_src.suffix.lower()
            img_dst = DATASET_DIR / "images" / split / f"{img_id}{ext}"
            lbl_dst = DATASET_DIR / "labels" / split / f"{img_id}.txt"
            if not img_dst.exists():
                shutil.copy2(img_src, img_dst)
            if not lbl_dst.exists():
                shutil.copy2(lbl_src, lbl_dst)
            counts[split] += 1
    print("Prepared YOLO dataset counts (labeled images):", counts)
    return counts


def main():
    parser = argparse.ArgumentParser(description="Train custom YOLOv8n on ParkIt dataset (Experiment A)")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--name", type=str, default="exp_a_yolov8n")
    args = parser.parse_args()

    TRAINING_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    EVAL_DIR.mkdir(parents=True, exist_ok=True)

    counts = prepare_yolo_dirs()
    if counts["train"] == 0 or counts["val"] == 0:
        raise RuntimeError("Insufficient labeled images in train or val. Complete annotations before training.")

    model = YOLO(str(WEIGHTS_PATH) if WEIGHTS_PATH.exists() else "yolov8n.pt")
    model.train(
        data=str(DATA_YAML),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        cache=False,
        workers=args.workers,
        patience=args.patience,
        project=str(TRAINING_DIR),
        name=args.name,
        exist_ok=True,
    )

    best_pt = TRAINING_DIR / args.name / "weights" / "best.pt"
    last_pt = TRAINING_DIR / args.name / "weights" / "last.pt"
    if best_pt.exists():
        shutil.copy2(best_pt, MODELS_DIR / f"{args.name}_best.pt")
    if last_pt.exists():
        shutil.copy2(last_pt, MODELS_DIR / f"{args.name}_last.pt")

    eval_model = YOLO(str(best_pt if best_pt.exists() else last_pt))
    val_metrics = eval_model.val(data=str(DATA_YAML), split="val", device=args.device)
    test_metrics = eval_model.val(data=str(DATA_YAML), split="test", device=args.device) if counts["test"] > 0 else None

    # Measure CPU inference time on one val image
    val_imgs = list((DATASET_DIR / "images" / "val").glob("*"))
    cpu_ms = None
    if val_imgs:
        t0 = time.perf_counter()
        eval_model.predict(source=str(val_imgs[0]), device="cpu", verbose=False)
        cpu_ms = round((time.perf_counter() - t0) * 1000, 2)

    size_mb = round((best_pt.stat().st_size / (1024 * 1024)), 2) if best_pt.exists() else None
    summary = {
        "experiment": args.name,
        "model_size_mb": size_mb,
        "cpu_inference_ms": cpu_ms,
        "val": {
            "precision": float(val_metrics.box.mp),
            "recall": float(val_metrics.box.mr),
            "mAP50": float(val_metrics.box.map50),
            "mAP50_95": float(val_metrics.box.map),
        },
        "test": {
            "precision": float(test_metrics.box.mp),
            "recall": float(test_metrics.box.mr),
            "mAP50": float(test_metrics.box.map50),
            "mAP50_95": float(test_metrics.box.map),
        } if test_metrics else None,
    }
    (EVAL_DIR / f"{args.name}_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
