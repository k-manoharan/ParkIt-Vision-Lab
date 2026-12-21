import csv
import hashlib
import json
import os
from collections import Counter, defaultdict
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont, ImageOps

WORKSPACE = Path(r"C:\Users\manoh\Downloads\Parkit Model")
OUT_DIR = WORKSPACE / "ParkIt-Vision-Lab"
REPORTS_DIR = OUT_DIR / "reports"
CONTACT_DIR = OUT_DIR / "contact_sheets"
DOCS_DIR = OUT_DIR / "documentation"

SOURCE_FOLDERS = [
    ("Real Images", WORKSPACE / "294 Real Images"),
    ("REC Parking Photos", WORKSPACE / "REC Parking Photos"),
    ("Synthetic Images", WORKSPACE / "Synthetic Parking Images"),
]

SUPPORTED_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tiff", ".tif"}
SMALL_DIM_THRESHOLD = 320


def compute_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_dhash(img: Image.Image, hash_size: int = 8) -> int:
    resized = img.convert("L").resize((hash_size + 1, hash_size), Image.Resampling.LANCZOS)
    pixels = list(resized.getdata())
    diff = []
    for row in range(hash_size):
        row_start = row * (hash_size + 1)
        for col in range(hash_size):
            diff.append(pixels[row_start + col] > pixels[row_start + col + 1])
    return sum((1 << i) for i, v in enumerate(diff) if v)


def hamming_distance(h1: int, h2: int) -> int:
    return (h1 ^ h2).bit_count()


def main():
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    CONTACT_DIR.mkdir(parents=True, exist_ok=True)
    DOCS_DIR.mkdir(parents=True, exist_ok=True)

    inventory = []
    dhashes = {}
    sha_groups = defaultdict(list)
    ext_counter = Counter()
    source_counter = Counter()
    res_counter = Counter()
    corrupted = []
    small_images = []
    unsupported = []

    idx = 1
    for source_cat, folder in SOURCE_FOLDERS:
        if not folder.exists():
            continue
        files = sorted([p for p in folder.rglob("*") if p.is_file()])
        for p in files:
            img_id = f"PKT_{idx:04d}"
            idx += 1
            ext = p.suffix.lower()
            ext_counter[ext] += 1
            source_counter[source_cat] += 1
            size_bytes = p.stat().st_size
            sha256 = compute_sha256(p)
            sha_groups[sha256].append((img_id, source_cat, p.name, str(p.relative_to(WORKSPACE))))

            width = height = 0
            aspect_ratio = ""
            readable = False
            status = "ok"

            if ext not in SUPPORTED_EXTS:
                status = "unsupported_format"
                unsupported.append((img_id, source_cat, p.name, ext))
            else:
                try:
                    with Image.open(p) as im:
                        im.verify()
                    with Image.open(p) as im:
                        im = ImageOps.exif_transpose(im)
                        width, height = im.size
                        aspect_ratio = f"{width / height:.3f}" if height else ""
                        readable = True
                        res_counter[f"{width}x{height}"] += 1
                        dhashes[img_id] = compute_dhash(im)
                        if min(width, height) < SMALL_DIM_THRESHOLD:
                            status = "small_dimensions"
                            small_images.append((img_id, source_cat, p.name, width, height))
                except Exception as e:
                    status = f"corrupted: {type(e).__name__}"
                    corrupted.append((img_id, source_cat, p.name, str(e)))

            inventory.append({
                "image_id": img_id,
                "filename": p.name,
                "source_category": source_cat,
                "original_folder": folder.name,
                "relative_path": str(p.relative_to(WORKSPACE)),
                "extension": ext,
                "width": width,
                "height": height,
                "aspect_ratio": aspect_ratio,
                "file_size_bytes": size_bytes,
                "readable": readable,
                "status": status,
                "sha256": sha256,
            })

    # Write dataset_inventory.csv
    inv_path = REPORTS_DIR / "dataset_inventory.csv"
    with open(inv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(inventory[0].keys()))
        writer.writeheader()
        writer.writerows(inventory)

    # Exact & near-duplicate detection
    dup_rows = []
    exact_dup_count = 0
    for sha, items in sha_groups.items():
        if len(items) > 1:
            exact_dup_count += len(items) - 1
            ref_id = items[0][0]
            for item in items[1:]:
                dup_rows.append({
                    "type": "exact_sha256",
                    "image_id_1": ref_id,
                    "image_id_2": item[0],
                    "source_1": items[0][1],
                    "source_2": item[1],
                    "file_1": items[0][2],
                    "file_2": item[2],
                    "distance": 0,
                })

    # Near duplicates via dhash (hamming distance <= 4, excluding exact sha256)
    id_to_meta = {r["image_id"]: r for r in inventory}
    ids = list(dhashes.keys())
    near_dup_count = 0
    for i in range(len(ids)):
        for j in range(i + 1, len(ids)):
            id1, id2 = ids[i], ids[j]
            if id_to_meta[id1]["sha256"] == id_to_meta[id2]["sha256"]:
                continue
            dist = hamming_distance(dhashes[id1], dhashes[id2])
            if dist <= 4:
                near_dup_count += 1
                dup_rows.append({
                    "type": "similar_dhash",
                    "image_id_1": id1,
                    "image_id_2": id2,
                    "source_1": id_to_meta[id1]["source_category"],
                    "source_2": id_to_meta[id2]["source_category"],
                    "file_1": id_to_meta[id1]["filename"],
                    "file_2": id_to_meta[id2]["filename"],
                    "distance": dist,
                })

    dup_path = REPORTS_DIR / "duplicate_report.csv"
    with open(dup_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["type", "image_id_1", "image_id_2", "source_1", "source_2", "file_1", "file_2", "distance"],
        )
        writer.writeheader()
        writer.writerows(dup_rows)

    # Image quality report
    qual_rows = []
    for r in inventory:
        if r["status"] != "ok":
            qual_rows.append({
                "image_id": r["image_id"],
                "source_category": r["source_category"],
                "filename": r["filename"],
                "width": r["width"],
                "height": r["height"],
                "file_size_bytes": r["file_size_bytes"],
                "issue": r["status"],
            })
    qual_path = REPORTS_DIR / "image_quality_report.csv"
    with open(qual_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["image_id", "source_category", "filename", "width", "height", "file_size_bytes", "issue"],
        )
        writer.writeheader()
        writer.writerows(qual_rows)

    # Manual review template
    tmpl_path = DOCS_DIR / "dataset_review_template.csv"
    with open(tmpl_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "image_id", "source_category", "filename",
            "car", "motorcycle", "scooter", "auto_rickshaw", "bus", "van", "truck", "other_uncertain",
            "occlusion_level", "lighting", "notes"
        ])
        for r in inventory:
            writer.writerow([r["image_id"], r["source_category"], r["filename"], "", "", "", "", "", "", "", "", "", "", ""])

    # Summary JSON
    summary = {
        "total_images": len(inventory),
        "unique_images_sha256": len(sha_groups),
        "exact_duplicate_files": exact_dup_count,
        "similar_image_pairs_dhash": near_dup_count,
        "corrupted_images": len(corrupted),
        "small_dimension_images": len(small_images),
        "unsupported_format_images": len(unsupported),
        "count_per_source": dict(source_counter),
        "format_distribution": dict(ext_counter),
        "top_resolutions": dict(res_counter.most_common(15)),
    }
    with open(REPORTS_DIR / "dataset_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    # Contact sheets (grouped by source_category, 5x5 = 25 per sheet)
    thumb_w, thumb_h = 240, 180
    cols, rows_per_sheet = 5, 5
    per_sheet = cols * rows_per_sheet
    pad = 12
    label_h = 24

    for source_cat, _ in SOURCE_FOLDERS:
        items = [r for r in inventory if r["source_category"] == source_cat and r["readable"]]
        safe_name = source_cat.lower().replace(" ", "_")
        for s_idx in range(0, len(items), per_sheet):
            batch = items[s_idx:s_idx + per_sheet]
            sheet_w = cols * thumb_w + (cols + 1) * pad
            sheet_h = rows_per_sheet * (thumb_h + label_h) + (rows_per_sheet + 1) * pad
            sheet = Image.new("RGB", (sheet_w, sheet_h), (245, 245, 245))
            draw = ImageDraw.Draw(sheet)

            for i, r in enumerate(batch):
                col = i % cols
                row = i // cols
                x = pad + col * (thumb_w + pad)
                y = pad + row * (thumb_h + label_h + pad)
                img_path = WORKSPACE / r["relative_path"]
                try:
                    with Image.open(img_path) as im:
                        im = ImageOps.exif_transpose(im).convert("RGB")
                        im.thumbnail((thumb_w, thumb_h), Image.Resampling.LANCZOS)
                        ox = x + (thumb_w - im.width) // 2
                        oy = y + (thumb_h - im.height) // 2
                        sheet.paste(im, (ox, oy))
                except Exception:
                    pass
                draw.text((x + 4, y + thumb_h + 4), f"{r['image_id']} ({r['width']}x{r['height']})", fill=(20, 20, 20))

            sheet_num = (s_idx // per_sheet) + 1
            sheet.save(CONTACT_DIR / f"{safe_name}_sheet_{sheet_num:02d}.jpg", quality=85)

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
