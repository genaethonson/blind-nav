# Demo and evidence guide

Put every screenshot in `docs/images/` with the names below, and the demo video next to the report (videos are large,
so do not commit them to Git). The checkboxes are for you to tick.

## 1. Demo recording (about 60 to 90 seconds)
Set up: iPhone plugged in, Record3D in **USB Streaming Mode** with recording started, then:

```powershell
cd C:\Users\genae\Documents\blind-nav-repo
..\blind-nav\venv\Scripts\Activate.ps1
$env:BLINDNAV_MODEL = "models/best.pt"
python live_pipeline.py
```

Record the laptop screen with **Win+Alt+R** (Xbox Game Bar). If the spoken alerts are not captured, film the screen
and room with a second phone instead. Practice once without recording.

| Time | What to show | What should happen |
|---|---|---|
| 0:00 | Say the project name and what it does in one sentence | "Navigation assistant ready" is heard |
| 0:10 | Point the phone at a chair about 2 m away | Box on the chair, spoken "chair ahead, about 2 meters" |
| 0:25 | Point at a door, then a table | Door and table announced when closer than 2.5 m |
| 0:40 | A person walks toward the phone from the left | "Person approaching, on your left" with distance |
| 0:55 | The person passes on the right, then leaves | Direction changes to "right", then no alert |
| 1:10 | Unplug the cable (optional) | Script prints "Stream stopped" and exits cleanly |

Tips: good lighting, move slowly, keep objects 1 to 4 m away, and avoid backpacks and trash cans in the demo (the
model is weakest on them). Have the recorded video ready as a backup in case the live demo fails in class.

## 2. Screenshot checklist
| File name | What it shows | Done |
|---|---|---|
| `aws_instance.png` | EC2 page: `blindnav-train`, `g4dn.xlarge`, us-east-2 | [ ] |
| `aws_quota.png` | Service Quotas: Running On-Demand G and VT instances = 8 | [ ] |
| `aws_training.png` | Terminal with the T4 GPU and training epochs | [ ] |
| `train_results.png` | `runs/run1/results.png` (training curves) | [ ] |
| `confusion_matrix.png` | `runs/run1/confusion_matrix_normalized.png` | [ ] |
| `roboflow_dataset.png` | Roboflow dataset page with annotated images | [ ] |
| `class_counts.png` | Output of `python scripts/class_counts.py` | [ ] |
| `pytest.png` | Output of `pytest -v` showing all tests passed | [ ] |
| `api_health.png` | Browser at `http://127.0.0.1:8000/health` and `/docs` | [ ] |
| `streamlit.png` | Streamlit app after uploading `tests/sample.jpg` | [ ] |
| `docker_build.png` | `docker build` finishing, or `docker compose up` running | [ ] |
| `github_actions.png` | Green run in the repo Actions tab | [ ] |
| `live_demo.png` | The "nav" window with boxes on a person and a chair | [ ] |
| `mlflow.png` | MLflow UI with the training run (`mlflow ui --backend-store-uri mlruns_aws`) | [ ] |

Commands for the ones that need running:

```powershell
pytest -v
python scripts/class_counts.py
streamlit run app/streamlit_app.py
docker compose up --build
mlflow ui --backend-store-uri mlruns_aws
```

For Streamlit, the API must be running first in another window (`uvicorn api.main:app`). If Docker is not installed
on the laptop, say so in the report, and use the green GitHub Actions run as the evidence that the image builds.

## 3. Final submission checklist
- [ ] README: team table filled, whiteboard removed, results summary added
- [ ] `docs/SCOPE.md`: instructor confirmation date filled
- [ ] `docs/RESULTS.md`, `docs/TEST_PLAN.md`, `docs/AI_REFLECTION.md` committed
- [ ] `docs/images/` screenshots committed (small files only)
- [ ] AI reflection: exported chat attached as an appendix
- [ ] No model weights, datasets, `.pem` key or `.zip` files in Git (`git status` shows none)
- [ ] AWS instance terminated (or stopped) and a budget alert set
- [ ] Demo video saved, and a copy on a USB stick or cloud drive in case of laptop trouble
- [ ] Presentation slides: problem, hardware, data and training, results, demo, team contributions, AI reflection
