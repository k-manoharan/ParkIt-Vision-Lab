import csv
import tempfile
from pathlib import Path
from typing import List

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles

from inference import get_hardware_info, list_experiments, predict_image

WORKSPACE = Path(r"C:\Users\manoh\Downloads\Parkit Model")
LAB_DIR = WORKSPACE / "ParkIt-Vision-Lab"
MANIFEST_CSV = LAB_DIR / "dataset" / "split_manifest.csv"
STATIC_DIR = LAB_DIR / "vision_lab" / "static"
ALLOWED_EXTS = {".jpg", ".jpeg", ".png"}

app = FastAPI(title="ParkIt Vision Lab")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


def load_manifest() -> List[dict]:
    if not MANIFEST_CSV.exists():
        return []
    with open(MANIFEST_CSV, "r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


@app.get("/", response_class=HTMLResponse)
def index():
    return (STATIC_DIR / "index.html").read_text(encoding="utf-8")


@app.get("/api/health")
def health():
    return {"status": "ok", "hardware": get_hardware_info(), "experiments": list_experiments()}


@app.get("/api/experiments")
def experiments():
    return {"experiments": list_experiments()}


@app.get("/api/dataset")
def dataset_list(split: str = Query("all"), limit: int = Query(100, ge=1, le=1000)):
    rows = load_manifest()
    if split != "all":
        rows = [r for r in rows if r["split"] == split]
    return {"total": len(rows), "items": rows[:limit]}


@app.get("/api/dataset_image/{image_id}")
def dataset_image(image_id: str):
    for r in load_manifest():
        if r["image_id"] == image_id:
            p = WORKSPACE / r["relative_path"]
            if p.exists():
                return FileResponse(str(p))
    raise HTTPException(status_code=404, detail="Dataset image not found")


@app.post("/api/predict")
async def predict_upload(
    file: UploadFile = File(...),
    exp_id: str = Query("exp_a"),
    conf: float = Query(0.25, ge=0.05, le=0.95),
    iou: float = Query(0.45, ge=0.10, le=0.95),
):
    ext = Path(file.filename or "").suffix.lower()
    if ext not in ALLOWED_EXTS:
        raise HTTPException(status_code=400, detail=f"Unsupported file format '{ext}'. Use JPG, JPEG, or PNG.")

    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tmp:
            tmp.write(await file.read())
            tmp_path = Path(tmp.name)
        return predict_image(tmp_path, exp_id=exp_id, conf=conf, iou=iou)
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Inference failed: {e}")
    finally:
        if tmp_path and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


@app.post("/api/predict_dataset/{image_id}")
def predict_dataset(
    image_id: str,
    exp_id: str = Query("exp_a"),
    conf: float = Query(0.25, ge=0.05, le=0.95),
    iou: float = Query(0.45, ge=0.10, le=0.95),
):
    for r in load_manifest():
        if r["image_id"] == image_id:
            img_path = WORKSPACE / r["relative_path"]
            if not img_path.exists():
                raise HTTPException(status_code=404, detail="Image file missing")
            try:
                res = predict_image(img_path, exp_id=exp_id, conf=conf, iou=iou)
                res["image_id"] = image_id
                res["split"] = r["split"]
                res["source_category"] = r["source_category"]
                return res
            except FileNotFoundError as e:
                raise HTTPException(status_code=404, detail=str(e))
            except Exception as e:
                raise HTTPException(status_code=500, detail=f"Inference failed: {e}")
    raise HTTPException(status_code=404, detail="Image ID not found")


@app.post("/api/benchmark")
def run_benchmark(
    split: str = Query("val"),
    count: int = Query(5, ge=1, le=20),
    exp_id: str = Query("exp_a"),
    conf: float = Query(0.25, ge=0.05, le=0.95),
    iou: float = Query(0.45, ge=0.10, le=0.95),
):
    rows = [r for r in load_manifest() if r["split"] == split][:count]
    if not rows:
        raise HTTPException(status_code=404, detail=f"No images found for split '{split}'")
    results = []
    for r in rows:
        p = WORKSPACE / r["relative_path"]
        if p.exists():
            res = predict_image(p, exp_id=exp_id, conf=conf, iou=iou)
            res["image_id"] = r["image_id"]
            results.append(res)
    avg_ms = round(sum(x["inference_ms"] for x in results) / len(results), 2) if results else 0.0
    avg_fps = round(1000.0 / avg_ms, 2) if avg_ms > 0 else 0.0
    return {
        "split": split,
        "images_tested": len(results),
        "avg_inference_ms": avg_ms,
        "avg_fps": avg_fps,
        "results": results,
    }
