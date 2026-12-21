import csv
from collections import Counter, defaultdict
from pathlib import Path

WORKSPACE = Path(r"C:\Users\manoh\Downloads\Parkit Model")
LAB_DIR = WORKSPACE / "ParkIt-Vision-Lab"
MANIFEST_CSV = LAB_DIR / "dataset" / "split_manifest.csv"
LABELS_DIR = LAB_DIR / "annotations" / "labels"
REPORTS_DIR = LAB_DIR / "reports"

CLASSES = ["car", "motorcycle", "scooter", "auto-rickshaw", "bus", "van", "truck"]


def main():
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(MANIFEST_CSV, "r", encoding="utf-8") as f:
        manifest = list(csv.DictReader(f))

    total_images = len(manifest)
    missing_label_files = []
    empty_label_files = []
    malformed_lines = []
    invalid_boxes = []

    box_counts = Counter()
    img_counts_per_class = Counter()
    multi_class_images = 0
    total_boxes = 0
    split_counts = Counter()
    split_labeled = Counter()

    for row in manifest:
        img_id = row["image_id"]
        split = row["split"]
        split_counts[split] += 1
        lbl_path = LABELS_DIR / f"{img_id}.txt"

        if not lbl_path.exists():
            missing_label_files.append((img_id, split, row["source_category"]))
            continue

        split_labeled[split] += 1
        lines = [ln.strip() for ln in lbl_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if not lines:
            empty_label_files.append((img_id, split, row["source_category"]))
            continue

        classes_in_img = set()
        for ln_num, ln in enumerate(lines, 1):
            parts = ln.split()
            if len(parts) != 5:
                malformed_lines.append((img_id, ln_num, ln))
                continue
            try:
                cid = int(parts[0])
                xc, yc, w, h = [float(x) for x in parts[1:]]
            except ValueError:
                malformed_lines.append((img_id, ln_num, ln))
                continue

            if cid < 0 or cid >= len(CLASSES):
                invalid_boxes.append((img_id, ln_num, f"invalid class_id={cid}"))
                continue
            if w <= 0 or h <= 0 or not (0.0 <= xc <= 1.0 and 0.0 <= yc <= 1.0 and w <= 1.0 and h <= 1.0):
                invalid_boxes.append((img_id, ln_num, f"out of range: {xc} {yc} {w} {h}"))
                continue
            if (xc - w / 2) < -1e-4 or (yc - h / 2) < -1e-4 or (xc + w / 2) > 1.0 + 1e-4 or (yc + h / 2) > 1.0 + 1e-4:
                invalid_boxes.append((img_id, ln_num, f"exceeds boundary: {xc} {yc} {w} {h}"))
                continue

            total_boxes += 1
            box_counts[cid] += 1
            classes_in_img.add(cid)

        for cid in classes_in_img:
            img_counts_per_class[cid] += 1
        if len(classes_in_img) > 1:
            multi_class_images += 1

    # Write class_distribution.csv
    dist_csv = REPORTS_DIR / "class_distribution.csv"
    with open(dist_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["class_id", "class_name", "box_count", "image_count"])
        for cid, cname in enumerate(CLASSES):
            writer.writerow([cid, cname, box_counts[cid], img_counts_per_class[cid]])

    underrepresented = [CLASSES[cid] for cid in range(len(CLASSES)) if box_counts[cid] < 20]

    # Write annotation_validation_report.md
    report_md = REPORTS_DIR / "annotation_validation_report.md"
    lines_md = [
        "# ParkIt Phase 2 — Annotation Validation Report",
        "",
        "## 1. Dataset & Label Coverage",
        f"- **Total Images in Manifest:** {total_images}",
        f"- **Images with Label Files:** {total_images - len(missing_label_files)}",
        f"- **Images Missing Label Files:** {len(missing_label_files)}",
        f"- **Empty Label Files (0 boxes):** {len(empty_label_files)}",
        f"- **Malformed Lines:** {len(malformed_lines)}",
        f"- **Invalid Boxes:** {len(invalid_boxes)}",
        "",
        "### Split Coverage",
        "| Split | Total Images | Labeled Images |",
        "|---|---:|---:|",
        f"| train | {split_counts['train']} | {split_labeled['train']} |",
        f"| val | {split_counts['val']} | {split_labeled['val']} |",
        f"| test | {split_counts['test']} | {split_labeled['test']} |",
        "",
        "## 2. Class Distribution",
        f"- **Total Bounding Boxes:** {total_boxes}",
        f"- **Images with Multiple Vehicle Categories:** {multi_class_images}",
        f"- **Underrepresented Classes (< 20 boxes):** {', '.join(underrepresented) if underrepresented else 'None'}",
        "",
        "| Class ID | Class Name | Boxes | Images |",
        "|---:|---|---:|---:|",
    ]
    for cid, cname in enumerate(CLASSES):
        lines_md.append(f"| {cid} | {cname} | {box_counts[cid]} | {img_counts_per_class[cid]} |")

    report_md.write_text("\n".join(lines_md) + "\n", encoding="utf-8")
    print(f"Validation complete: {total_images - len(missing_label_files)}/{total_images} labeled, {total_boxes} boxes, {len(invalid_boxes)} invalid.")


if __name__ == "__main__":
    main()
