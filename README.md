# BlindNav: indoor spatial awareness from an iPhone camera

Final project for COSC 41001 (Deep Learning for Spatial Analysis) and INFT 41000 (Deploying AI Systems).

An iPhone streams RGB video and LiDAR depth to a laptop. A YOLO model detects and tracks indoor objects
(people, chairs, tables, doors, backpacks, trash cans). The laptop combines each detection with LiDAR
depth and the camera geometry to produce short spoken alerts such as *"person approaching, on your left, 3 meters"*
or *"table ahead, 2 meters"*.

> Research prototype. It is not a replacement for a cane or guide dog and has not been tested with blind or
> low-vision users.

## Architecture

```
iPhone (Record3D, USB)                 Laptop (Windows, Intel Iris Xe, CPU inference)
 RGB + LiDAR depth  ───────────────►  live_pipeline.py
                                        ├─ blindnav.detector   YOLO detect + track
                                        ├─ blindnav.spatial    bearing, depth, closing speed
                                        ├─ blindnav.alerts     alert rules and priority
                                        └─ blindnav.speech     spoken output

Browser ─► Streamlit app (app/) ─► FastAPI (api/) ─► blindnav.detector     (Docker)

Training: AWS GPU VM ─► train/train.py ─► MLflow ─► models/best.pt ─► OpenVINO export
```

Scope, targets and risks are in [docs/SCOPE.md](docs/SCOPE.md).

## Repository layout

| Path | Purpose |
|---|---|
| `blindnav/` | Shared package: config, spatial math, alerts, detector, speech |
| `live_pipeline.py` | Live demo from the iPhone over USB |
| `api/main.py` | FastAPI service (`/health`, `/predict`) |
| `app/streamlit_app.py` | Streamlit front-end that calls the API |
| `train/train.py` | Training with MLflow experiment tracking |
| `scripts/` | Frame extraction, model export, benchmark, load test |
| `data/indoor.yaml` | Dataset config and class list |
| `tests/` | Automated tests (see [docs/TEST_PLAN.md](docs/TEST_PLAN.md)) |
| `docs/` | Scope, data, cloud training, test plan, AI reflection |
| `Dockerfile`, `docker-compose.yml` | Containerised API + app |
| `.github/workflows/ci.yml` | Runs tests and builds the image on every push |

## Setup (Windows, PowerShell)

Requires Python 3.11 (not 3.12+), and iTunes or the Apple Devices app so Windows can see the iPhone.

```powershell
git clone <your-repo-url>
cd blind-nav
py -3.11 -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Run the live demo

1. Plug in the iPhone, unlock it, tap **Trust**.
2. Open **Record3D**, choose **USB streaming**, press the red button until it says *Started, Waiting for Connection*.
3. `python live_pipeline.py` (press `q` in the preview window to quit).

Use your trained weights by setting `$env:BLINDNAV_MODEL = "models/best.pt"` first (or an exported OpenVINO folder).
Without it, the pretrained COCO `yolov8n.pt` is used as a fallback.

## Run the API and web app

```powershell
uvicorn api.main:app --reload                 # http://localhost:8000/docs
streamlit run app/streamlit_app.py            # http://localhost:8501
```

## Docker

```powershell
docker compose up --build
```

Put trained weights in `./models/` and set `BLINDNAV_MODEL=/models/best.pt` to use them. The live USB script is not
containerised, because USB devices do not pass through to Docker on Windows.

## Train (cloud) and track experiments

See [docs/CLOUD_TRAINING.md](docs/CLOUD_TRAINING.md) and [docs/DATA.md](docs/DATA.md).

```bash
python train/train.py --data data/indoor.yaml --model yolov8s.pt --epochs 100 --device 0 --dataset-version v1
mlflow ui          # compare runs at http://localhost:5000
```

## Optimise and benchmark

```powershell
python scripts/export_model.py --weights models/best.pt --format openvino
python scripts/benchmark.py --models models/best.pt models/best_openvino_model --source raw_video/classroom.mp4
```

Record the results table in [docs/RESULTS.md](docs/RESULTS.md).

## Tests

```powershell
pip install -r requirements-dev.txt
pytest -v
python scripts/load_test.py --image tests/sample.jpg --requests 200 --concurrency 10   # API must be running
```

## MLOps practices used

- Git and GitHub with CI (tests and Docker build on every push)
- One shared package used by the live script, the API and the tests (no duplicated logic)
- Experiment tracking with MLflow: parameters, git commit, dataset version, metrics, weights
- Reproducibility: pinned requirements, fixed random seed, dataset split by scene
- Model served behind an API and containerised with Docker
- Test plan covering unit, functional, integration, error handling, regression, performance and load testing
- Model optimisation (OpenVINO, optional INT8) with before/after benchmarks

## Team

| Lindsay | Deployment and quality: FastAPI service, Streamlit app, Docker, GitHub Actions CI, test plan and test results |
|Kirsten| Data and training: filming and extracting frames, Roboflow labeling, class balancing, AWS GPU training, experiment tracking with MLflow |
| Genae | Project lead: scope and requirements, iPhone/Record3D streaming, live pipeline and spoken alerts, final demo |

All members filmed and labeled footage, and each wrote their own section of the report and presentation

## AI assistance

See [docs/AI_REFLECTION.md](docs/AI_REFLECTION.md).
