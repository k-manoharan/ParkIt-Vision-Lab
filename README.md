# ParkIt Vision Lab

Research-oriented Indian parking vehicle detection & benchmarking suite.

## Modules
- `vision_lab/inference.py` — Model registry, CPU/hardware detection, and YOLOv8n inference/benchmarking.
- `vision_lab/main.py` — FastAPI backend serving `/api/health`, `/api/predict`, `/api/dataset`, `/api/predict_dataset/{id}`, and `/api/benchmark`.
- `vision_lab/static/index.html` — Research-lab web UI (Overview, Test Model, Dataset Explorer, Benchmark, Experiments).
- `annotation_app/` — AI-assisted YOLO annotation studio.
- `review_app/` — Manual dataset review & duplicate-pair inspection UI.
- `scripts/` — Dataset audit, split manifest, validation, and training scripts.

## Startup
Run from `C:\Users\manoh\Downloads\Parkit Model`:
```powershell
uvicorn main:app --app-dir "ParkIt-Vision-Lab\vision_lab" --port 8002
```
Then open `http://127.0.0.1:8002` in your browser.
