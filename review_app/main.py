import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import List, Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

WORKSPACE = Path(r"C:\Users\manoh\Downloads\Parkit Model")
LAB_DIR = WORKSPACE / "ParkIt-Vision-Lab"
INVENTORY_CSV = LAB_DIR / "reports" / "dataset_inventory.csv"
DUPLICATE_CSV = LAB_DIR / "reports" / "duplicate_report.csv"
RESULTS_CSV = LAB_DIR / "documentation" / "dataset_review_results.csv"
PAIR_RESULTS_CSV = LAB_DIR / "documentation" / "similar_pair_reviews.csv"
SUMMARY_JSON = LAB_DIR / "reports" / "manual_review_summary.json"
STATIC_DIR = LAB_DIR / "review_app" / "static"

REVIEW_FIELDS = [
    "image_id", "filename", "source_category", "original_folder",
    "width", "height", "vehicle_categories", "suitability",
    "occlusion", "lighting", "camera_view", "environment",
    "notes", "reviewed"
]

PAIR_FIELDS = [
    "pair_index", "image_id_1", "image_id_2", "type", "distance",
    "decision", "group_id", "notes"
]

app = FastAPI(title="ParkIt Vision Lab — Manual Dataset Review")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


def load_inventory():
    rows = []
    with open(INVENTORY_CSV, "r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows.append(r)
    return rows


def load_duplicates():
    if not DUPLICATE_CSV.exists():
        return []
    rows = []
    with open(DUPLICATE_CSV, "r", encoding="utf-8") as f:
        for idx, r in enumerate(csv.DictReader(f)):
            r["pair_index"] = str(idx)
            rows.append(r)
    return rows


def load_reviews():
    reviews = {}
    if RESULTS_CSV.exists():
        with open(RESULTS_CSV, "r", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                reviews[r["image_id"]] = r
    return reviews


def save_reviews(reviews_dict, inventory):
    RESULTS_CSV.parent.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=REVIEW_FIELDS)
        writer.writeheader()
        for item in inventory:
            img_id = item["image_id"]
            if img_id in reviews_dict:
                writer.writerow(reviews_dict[img_id])


def load_pair_reviews():
    reviews = {}
    if PAIR_RESULTS_CSV.exists():
        with open(PAIR_RESULTS_CSV, "r", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                reviews[r["pair_index"]] = r
    return reviews


def save_pair_reviews(pair_reviews_dict):
    PAIR_RESULTS_CSV.parent.mkdir(parents=True, exist_ok=True)
    with open(PAIR_RESULTS_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=PAIR_FIELDS)
        writer.writeheader()
        for k in sorted(pair_reviews_dict.keys(), key=lambda x: int(x)):
            writer.writerow(pair_reviews_dict[k])


class ReviewPayload(BaseModel):
    image_id: str
    vehicle_categories: List[str] = []
    suitability: str = ""
    occlusion: str = ""
    lighting: str = ""
    camera_view: str = ""
    environment: str = ""
    notes: str = ""


class PairReviewPayload(BaseModel):
    pair_index: str
    decision: str
    group_id: Optional[str] = ""
    notes: str = ""


@app.get("/", response_class=HTMLResponse)
def index():
    return (STATIC_DIR / "index.html").read_text(encoding="utf-8")


@app.get("/api/images")
def get_images():
    inv = load_inventory()
    revs = load_reviews()
    out = []
    for r in inv:
        rev = revs.get(r["image_id"], {})
        out.append({
            "image_id": r["image_id"],
            "filename": r["filename"],
            "source_category": r["source_category"],
            "original_folder": r["original_folder"],
            "width": int(r["width"] or 0),
            "height": int(r["height"] or 0),
            "reviewed": rev.get("reviewed", "false") == "true",
            "review": rev,
        })
    reviewed_count = sum(1 for x in out if x["reviewed"])
    return {
        "total": len(out),
        "reviewed": reviewed_count,
        "pending": len(out) - reviewed_count,
        "images": out,
    }


@app.get("/api/image/{image_id}")
def get_image_file(image_id: str):
    inv = load_inventory()
    for r in inv:
        if r["image_id"] == image_id:
            img_path = WORKSPACE / r["relative_path"]
            if img_path.exists():
                return FileResponse(str(img_path))
    raise HTTPException(status_code=404, detail="Image not found")


@app.post("/api/review")
def save_image_review(payload: ReviewPayload):
    inv = load_inventory()
    inv_map = {r["image_id"]: r for r in inv}
    if payload.image_id not in inv_map:
        raise HTTPException(status_code=404, detail="Image ID not found")
    item = inv_map[payload.image_id]
    revs = load_reviews()
    revs[payload.image_id] = {
        "image_id": payload.image_id,
        "filename": item["filename"],
        "source_category": item["source_category"],
        "original_folder": item["original_folder"],
        "width": item["width"],
        "height": item["height"],
        "vehicle_categories": ";".join(payload.vehicle_categories),
        "suitability": payload.suitability,
        "occlusion": payload.occlusion,
        "lighting": payload.lighting,
        "camera_view": payload.camera_view,
        "environment": payload.environment,
        "notes": payload.notes,
        "reviewed": "true",
    }
    save_reviews(revs, inv)
    return {"status": "saved", "image_id": payload.image_id}


@app.get("/api/duplicates")
def get_duplicates():
    dups = load_duplicates()
    pair_revs = load_pair_reviews()
    for d in dups:
        d["review"] = pair_revs.get(d["pair_index"], {})
    return {"total": len(dups), "pairs": dups}


@app.post("/api/duplicate_review")
def save_duplicate_review(payload: PairReviewPayload):
    dups = load_duplicates()
    dup_map = {d["pair_index"]: d for d in dups}
    if payload.pair_index not in dup_map:
        raise HTTPException(status_code=404, detail="Pair index not found")
    d = dup_map[payload.pair_index]
    pair_revs = load_pair_reviews()
    group_id = payload.group_id.strip() if payload.group_id else ""
    if payload.decision == "Same scene / consecutive capture" and not group_id:
        existing_groups = {
            v.get("group_id", "") for v in pair_revs.values() if v.get("group_id", "").startswith("GRP_")
        }
        group_id = f"GRP_{len(existing_groups) + 1:03d}"
    pair_revs[payload.pair_index] = {
        "pair_index": payload.pair_index,
        "image_id_1": d["image_id_1"],
        "image_id_2": d["image_id_2"],
        "type": d["type"],
        "distance": d["distance"],
        "decision": payload.decision,
        "group_id": group_id,
        "notes": payload.notes,
    }
    save_pair_reviews(pair_revs)
    return {"status": "saved", "pair_index": payload.pair_index, "group_id": group_id}


@app.get("/api/summary")
def get_summary():
    inv = load_inventory()
    revs = load_reviews()
    pair_revs = load_pair_reviews()

    reviewed = [r for r in revs.values() if r.get("reviewed") == "true"]
    cat_counter = Counter()
    suit_counter = Counter()
    view_counter = Counter()
    env_counter = Counter()
    uncertain_ids = []

    for r in reviewed:
        cats = [c for c in r.get("vehicle_categories", "").split(";") if c]
        for c in cats:
            cat_counter[c] += 1
        if "Uncertain" in cats or r.get("suitability") == "Needs further inspection":
            uncertain_ids.append(r["image_id"])
        if r.get("suitability"):
            suit_counter[r["suitability"]] += 1
        if r.get("camera_view"):
            view_counter[r["camera_view"]] += 1
        if r.get("environment"):
            env_counter[r["environment"]] += 1

    groups = defaultdict(list)
    for pr in pair_revs.values():
        if pr.get("group_id"):
            groups[pr["group_id"]].append(f"{pr['image_id_1']} <-> {pr['image_id_2']}")

    summary = {
        "total_images": len(inv),
        "reviewed_images": len(reviewed),
        "pending_images": len(inv) - len(reviewed),
        "vehicle_category_frequency": dict(cat_counter),
        "suitability_distribution": dict(suit_counter),
        "camera_view_distribution": dict(view_counter),
        "environment_distribution": dict(env_counter),
        "confirmed_similar_groups": dict(groups),
        "uncertain_images": uncertain_ids,
    }
    SUMMARY_JSON.parent.mkdir(parents=True, exist_ok=True)
    SUMMARY_JSON.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
