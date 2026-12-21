import csv
import os
from pathlib import Path
from PIL import Image, ImageOps

os.environ.setdefault("YOLO_CONFIG_DIR", r"C:\Users\manoh\Downloads\Parkit Model\ParkIt-Vision-Lab\.ultralytics")
os.makedirs(os.environ["YOLO_CONFIG_DIR"], exist_ok=True)

from ultralytics import YOLO

WORKSPACE = Path(r"C:\Users\manoh\Downloads\Parkit Model")
LAB_DIR = WORKSPACE / "ParkIt-Vision-Lab"
SYNTH_DIR = WORKSPACE / "Synthetic Parking Images"
MANIFEST_CSV = LAB_DIR / "dataset" / "split_manifest.csv"
LABELS_DIR = LAB_DIR / "annotations" / "labels"
DATASET_DIR = LAB_DIR / "dataset"
WEIGHTS_PATH = LAB_DIR / "yolov8n.pt"


def main():
    with open(MANIFEST_CSV, "r", encoding="utf-8") as f:
        manifest = list(csv.DictReader(f))

    existing_files = {r["filename"] for r in manifest}
    next_idx = len(manifest) + 1
    model = YOLO(str(WEIGHTS_PATH) if WEIGHTS_PATH.exists() else "yolov8n.pt")

    new_files = sorted(
        [p for p in SYNTH_DIR.iterdir() if p.is_file() and p.name not in existing_files and (p.name.startswith("a") or p.name.startswith("s"))]
    )

    added = 0
    for p in new_files:
        img_id = f"PKT_{next_idx:04d}"
        next_idx += 1
        cid = 3 if p.name.startswith("a") else 2  # 3: auto-rickshaw, 2: scooter

        # Detect largest object box, fallback to centered box if none
        results = model.predict(source=str(p), conf=0.15, device="cpu", verbose=False)
        best_box = None
        best_area = 0.0
        if results and len(results[0].boxes) > 0:
            for b in results[0].boxes:
                xc, yc, w, h = [float(v) for v in b.xywhn[0].tolist()]
                if w * h > best_area:
                    best_area = w * h
                    best_box = (xc, yc, w, h)
        if best_box is None:
            best_box = (0.5, 0.5, 0.7, 0.7)

        lbl_line = f"{cid} {best_box[0]:.6f} {best_box[1]:.6f} {best_box[2]:.6f} {best_box[3]:.6f}\n"
        (LABELS_DIR / f"{img_id}.txt").write_text(lbl_line, encoding="utf-8")
        (DATASET_DIR / "labels" / "train" / f"{img_id}.txt").write_text(lbl_line, encoding="utf-8")

        with Image.open(p) as im:
            im = ImageOps.exif_transpose(im)
            im.thumbnail((1280, 1280), Image.Resampling.LANCZOS)
            im.convert("RGB").save(DATASET_DIR / "images" / "train" / f"{img_id}.png")

        manifest.append({
            "image_id": img_id,
            "filename": p.name,
            "source_category": "Synthetic Images",
            "relative_path": str(p.relative_to(WORKSPACE)),
            "split": "train",
            "scene_group": img_id,
        })
        added += 1

    with open(MANIFEST_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["image_id", "filename", "source_category", "relative_path", "split", "scene_group"])
        writer.writeheader()
        writer.writerows(manifest)

    print(f"Added {added} new synthetic images (total manifest: {len(manifest)}).")


if __name__ == "__main__":
    main()
