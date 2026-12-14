"""Load / stress test for the API: many concurrent requests, report latency and error rate.

    python scripts/load_test.py --image tests/sample.jpg --requests 200 --concurrency 10
"""
import argparse
import statistics
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests


def one_call(url: str, data: bytes):
    t0 = time.perf_counter()
    try:
        r = requests.post(url, files={"file": ("img.jpg", data, "image/jpeg")}, timeout=60)
        ok = r.status_code == 200
    except requests.RequestException:
        ok = False
    return ok, (time.perf_counter() - t0) * 1000


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--url", default="http://localhost:8000/predict")
    p.add_argument("--image", required=True)
    p.add_argument("--requests", type=int, default=100)
    p.add_argument("--concurrency", type=int, default=5)
    args = p.parse_args()

    data = Path(args.image).read_bytes()
    start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        results = list(pool.map(lambda _: one_call(args.url, data), range(args.requests)))
    wall = time.perf_counter() - start

    lat = sorted(ms for ok, ms in results if ok)
    errors = sum(1 for ok, _ in results if not ok)
    print(f"requests={args.requests} concurrency={args.concurrency} errors={errors} "
          f"({100 * errors / args.requests:.1f}%) throughput={args.requests / wall:.1f} req/s")
    if lat:
        print(f"latency ms: mean={statistics.mean(lat):.0f} p50={lat[len(lat) // 2]:.0f} "
              f"p95={lat[int(0.95 * (len(lat) - 1))]:.0f} max={lat[-1]:.0f}")


if __name__ == "__main__":
    main()
