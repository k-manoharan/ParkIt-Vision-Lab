import csv
import os
from pathlib import Path

os.environ.setdefault("YOLO_CONFIG_DIR", r"C:\Users\manoh\Downloads\Parkit Model\ParkIt-Vision-Lab\.ultralytics")
os.makedirs(os.environ["YOLO_CONFIG_DIR"], exist_ok=True)

from ultralytics import YOLO

WORKSPACE = Path(r"C:\Users\manoh\Downloads\Parkit Model")
LAB_DIR = WORKSPACE / "ParkIt-Vision-Lab"
MANIFEST_CSV = LAB_DIR / "dataset" / "split_manifest.csv"
LABELS_DIR = LAB_DIR / "annotations" / "labels"
WEIGHTS_PATH = LAB_DIR / "yolov8n.pt"

COCO_TO_PARKIT = {2: 0, 3: 1, 5: 4, 7: 6}


def main():
    LABELS_DIR.mkdir(parents=True, exist_ok=True)
    model = YOLO(str(WEIGHTS_PATH) if WEIGHTS_PATH.exists() else "yolov8n.pt")

    with open(MANIFEST_CSV, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    created = skipped = total_boxes = 0
    for idx, row in enumerate(rows, 1):
        img_id = row["image_id"]
        lbl_path = LABELS_DIR / f"{img_id}.txt"
        if lbl_path.exists():
            skipped += 1
            continue

        img_path = WORKSPACE / row["relative_path"]
        results = model.predict(source=str(img_path), conf=0.25, device="cpu", verbose=False)
        lines = []
        if results:
            for b in results[0].boxes:
                coco_id = int(b.cls[0].item())
                if coco_id not in COCO_TO_PARKIT:
                    continue
                cid = COCO_TO_PARKIT[coco_id]
                xc, yc, w, h = [float(v) for v in b.xywhn[0].tolist()]
                lines.append(f"{cid} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}")
        lbl_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        created += 1
        total_boxes += len(lines)
        if idx % 100 == 0:
            print(f"Processed {idx}/{len(rows)}...")

    print(f"Done: created={created}, skipped_existing={skipped}, new_boxes={total_boxes}")


if __name__ == "__main__":
    main()
