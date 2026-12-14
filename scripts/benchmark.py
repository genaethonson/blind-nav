"""Compare inference speed of several model files on the SAME frames (your before/after table).

    python scripts/benchmark.py --models models/best.pt models/best_openvino_model \
        --source raw_video/classroom.mp4 --frames 200 --imgsz 640

Prints a markdown table and writes benchmark_results.md. Close other apps first for fair numbers.
"""
import argparse
import statistics
import time
from pathlib import Path

import cv2
from ultralytics import YOLO


def load_frames(source: str, n: int):
    cap = cv2.VideoCapture(source)
    frames = []
    while len(frames) < n:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame)
    cap.release()
    if not frames:
        raise SystemExit(f"Could not read any frames from {source}")
    return frames


def bench(model_path: str, frames, imgsz: int, warmup: int = 10):
    model = YOLO(model_path)
    for f in frames[:warmup]:
        model.predict(f, imgsz=imgsz, verbose=False)
    times = []
    for f in frames:
        t0 = time.perf_counter()
        model.predict(f, imgsz=imgsz, verbose=False)
        times.append((time.perf_counter() - t0) * 1000)
    times.sort()
    mean = statistics.mean(times)
    return mean, times[int(0.95 * (len(times) - 1))], 1000 / mean


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--models", nargs="+", required=True)
    p.add_argument("--source", required=True, help="video file used as the test frames")
    p.add_argument("--frames", type=int, default=200)
    p.add_argument("--imgsz", type=int, default=640)
    args = p.parse_args()

    frames = load_frames(args.source, args.frames)
    rows = ["| Model | Mean latency (ms) | p95 latency (ms) | FPS |", "|---|---|---|---|"]
    for m in args.models:
        mean, p95, fps = bench(m, frames, args.imgsz)
        rows.append(f"| {m} | {mean:.1f} | {p95:.1f} | {fps:.1f} |")
    table = "\n".join(rows)
    print(table)
    Path("benchmark_results.md").write_text(table + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
