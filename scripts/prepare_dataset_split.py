import csv
import random
from collections import defaultdict
from pathlib import Path

WORKSPACE = Path(r"C:\Users\manoh\Downloads\Parkit Model")
LAB_DIR = WORKSPACE / "ParkIt-Vision-Lab"
INVENTORY_CSV = LAB_DIR / "reports" / "dataset_inventory.csv"
PAIR_REVIEWS_CSV = LAB_DIR / "documentation" / "similar_pair_reviews.csv"
DATASET_DIR = LAB_DIR / "dataset"
MANIFEST_CSV = DATASET_DIR / "split_manifest.csv"
DATA_YAML = DATASET_DIR / "data.yaml"
LABELS_DIR = LAB_DIR / "annotations" / "labels"
PROGRESS_CSV = LAB_DIR / "annotations" / "annotation_progress.csv"

SEED = 42


def main():
    DATASET_DIR.mkdir(parents=True, exist_ok=True)
    LABELS_DIR.mkdir(parents=True, exist_ok=True)

    with open(INVENTORY_CSV, "r", encoding="utf-8") as f:
        inventory = list(csv.DictReader(f))

    # Build connected components for confirmed same-scene groups
    parent = {r["image_id"]: r["image_id"] for r in inventory}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    if PAIR_REVIEWS_CSV.exists():
        with open(PAIR_REVIEWS_CSV, "r", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if r.get("decision") == "Same scene / consecutive capture":
                    union(r["image_id_1"], r["image_id_2"])

    # Separate synthetic (always train) vs real/REC
    real_groups = defaultdict(list)
    synthetic_rows = []
    for r in inventory:
        if r["source_category"] == "Synthetic Images":
            synthetic_rows.append(r)
        else:
            real_groups[find(r["image_id"])].append(r)

    group_keys = sorted(real_groups.keys())
    rng = random.Random(SEED)
    rng.shuffle(group_keys)

    total_real = sum(len(real_groups[k]) for k in group_keys)
    val_target = int(total_real * 0.15)
    test_target = int(total_real * 0.15)

    split_map = {}
    val_count = test_count = 0
    for k in group_keys:
        items = real_groups[k]
        if val_count < val_target:
            split = "val"
            val_count += len(items)
        elif test_count < test_target:
            split = "test"
            test_count += len(items)
        else:
            split = "train"
        for item in items:
            split_map[item["image_id"]] = split

    for item in synthetic_rows:
        split_map[item["image_id"]] = "train"

    with open(MANIFEST_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["image_id", "filename", "source_category", "relative_path", "split", "scene_group"])
        for r in inventory:
            img_id = r["image_id"]
            writer.writerow([
                img_id, r["filename"], r["source_category"], r["relative_path"],
                split_map[img_id], find(img_id)
            ])

    DATA_YAML.write_text(
        f"path: {DATASET_DIR.as_posix()}\n"
        f"train: images/train\n"
        f"val: images/val\n"
        f"test: images/test\n\n"
        f"nc: 7\n"
        f"names:\n"
        f"  0: car\n"
        f"  1: motorcycle\n"
        f"  2: scooter\n"
        f"  3: auto-rickshaw\n"
        f"  4: bus\n"
        f"  5: van\n"
        f"  6: truck\n",
        encoding="utf-8"
    )

    # Initialize annotation_progress.csv if not present
    if not PROGRESS_CSV.exists():
        with open(PROGRESS_CSV, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["image_id", "filename", "source_category", "annotated", "box_count", "validated"])
            for r in inventory:
                writer.writerow([r["image_id"], r["filename"], r["source_category"], "false", 0, "false"])

    counts = defaultdict(int)
    for s in split_map.values():
        counts[s] += 1
    print("Split counts:", dict(counts))


if __name__ == "__main__":
    main()
