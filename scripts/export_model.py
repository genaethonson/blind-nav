"""Export trained weights for faster CPU inference on the Intel laptop.

    python scripts/export_model.py --weights models/best.pt --format openvino
    python scripts/export_model.py --weights models/best.pt --format openvino --int8 --data data/indoor.yaml
    python scripts/export_model.py --weights models/best.pt --format onnx

INT8 quantization needs calibration images, taken from the dataset in --data.
Then use the exported folder/file as BLINDNAV_MODEL and benchmark with scripts/benchmark.py.
"""
import argparse

from ultralytics import YOLO


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--weights", required=True)
    p.add_argument("--format", default="openvino", choices=["openvino", "onnx"])
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--int8", action="store_true")
    p.add_argument("--half", action="store_true", help="FP16 (smaller, often faster)")
    p.add_argument("--data", default="data/indoor.yaml", help="calibration data for --int8")
    args = p.parse_args()

    kwargs = {"format": args.format, "imgsz": args.imgsz}
    if args.int8:
        kwargs.update(int8=True, data=args.data)
    if args.half:
        kwargs["half"] = True
    path = YOLO(args.weights).export(**kwargs)
    print("Exported to:", path)


if __name__ == "__main__":
    main()
