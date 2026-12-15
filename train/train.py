"""Fine-tune YOLO on the indoor dataset and log everything to MLflow.

Typical cloud run (GPU VM):
    python train/train.py --data data/indoor.yaml --model yolov8s.pt --epochs 100 --device 0

View experiments:  mlflow ui   (then open http://localhost:5000)
"""
import argparse
import subprocess
from pathlib import Path

import mlflow
from ultralytics import YOLO

from blindnav.datasets import resolved_data_yaml


def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:  # noqa: BLE001
        return "unknown"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/indoor.yaml")
    p.add_argument("--model", default="yolov8s.pt", help="starting weights (small = good speed/accuracy)")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--device", default="0", help='"0" for the first GPU, "cpu" for CPU')
    p.add_argument("--name", default="indoor")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--dataset-version", default="unversioned", help="e.g. Roboflow version or bucket path")
    args = p.parse_args()
    data_yaml = resolved_data_yaml(args.data)   # absolute dataset path, see blindnav/datasets.py

    mlflow.set_experiment("blindnav-indoor")
    with mlflow.start_run(run_name=args.name):
        mlflow.log_params({**vars(args), "git_commit": git_commit()})

        model = YOLO(args.model)
        model.train(
            data=data_yaml, epochs=args.epochs, imgsz=args.imgsz, batch=args.batch,
            device=args.device, seed=args.seed, deterministic=True, patience=25,
            hsv_v=0.5,        # lighting changes
            degrees=5,        # phone tilt
            fliplr=0.5, mosaic=1.0,
            project="runs", name=args.name, exist_ok=True,
        )
        save_dir = Path(model.trainer.save_dir)
        best = save_dir / "weights" / "best.pt"

        # Evaluate best weights on the held-out TEST split (not the validation split).
        metrics = YOLO(str(best)).val(data=data_yaml, split="test", device=args.device)
        mlflow.log_metrics({
            "test_map50": float(metrics.box.map50),
            "test_map50_95": float(metrics.box.map),
            "test_precision": float(metrics.box.mp),
            "test_recall": float(metrics.box.mr),
        })
        names = YOLO(str(best)).names
        for idx, ap in zip(metrics.box.ap_class_index, metrics.box.ap50):
            mlflow.log_metric(f"test_ap50_{names[int(idx)].replace(' ', '_')}", float(ap))

        mlflow.log_artifact(str(best))
        for extra in ("results.png", "confusion_matrix.png", "args.yaml"):
            if (save_dir / extra).exists():
                mlflow.log_artifact(str(save_dir / extra))
        print(f"Done. Best weights: {best}")


if __name__ == "__main__":
    main()
