# Results

## Training setup
| Item | Value |
|---|---|
| Task | Object detection (6 indoor classes) |
| Starting weights | YOLOv8s (`yolov8s.pt`, COCO pretrained) |
| Cloud platform | AWS EC2 `g4dn.xlarge`, NVIDIA Tesla T4, region us-east-2 (Ohio) |
| Software | Ultralytics 8.4.239, PyTorch 2.14.1 + CUDA 13.0, Python 3.13 |
| Settings | 100 epochs (early-stopping patience 25), image size 640, batch 16, seed 0 |
| Training time | about 15 minutes |
| Experiment tracking | MLflow (run `run1`), plus Ultralytics `results.csv` and curves in `runs/run1/` |
| Dataset | Roboflow version v2, 1,005 images: 704 train / 201 valid / 100 test |

### Dataset class counts (instances)
| Class | Train | Valid | Test |
|---|---|---|---|
| backpack | 38 | 5 | 6 |
| chair | 1116 | 214 | 81 |
| door | 103 | 40 | 40 |
| person | 385 | 97 | 63 |
| table | 258 | 72 | 20 |
| trash_can | 29 | 9 | 3 |

**Split caveat.** The images are frames taken from 25 videos. The final split is a random split over frames
(Roboflow rebalance), so frames from the same video appear in train, valid and test. Neighbouring frames look alike,
so the scores below are likely **optimistic** compared with new rooms. An earlier split by whole video was replaced
because several classes had almost no valid or test examples.

## Detector accuracy (test split, 100 images, 213 boxes, best.pt on the T4)
| Class | Images | Boxes | Precision | Recall | mAP50 | mAP50-95 |
|---|---|---|---|---|---|---|
| person | 43 | 63 | 0.883 | 0.952 | **0.966** | 0.785 |
| chair | 36 | 81 | 0.754 | 0.721 | **0.787** | 0.653 |
| door | 24 | 40 | 0.488 | 0.600 | 0.589 | 0.414 |
| trash_can | 3 | 3 | 0.635 | 0.603 | 0.480 | 0.349 |
| table | 14 | 20 | 0.354 | 0.550 | 0.315 | 0.233 |
| backpack | 6 | 6 | 0.000 | 0.000 | 0.008 | 0.002 |
| **All classes** | 100 | 213 | 0.519 | 0.571 | **0.526** | **0.406** |

Reading the table:
- **Person and chair** are the strong classes. Person is above 90% mAP50, which matters most for the
  "someone is approaching" alert.
- **Door and table** are moderate and need more varied footage.
- **Backpack** failed (38 training boxes) and **trash_can** was scored on only 3 test boxes, so the trash_can number
  is not reliable. These two classes are the main data gaps.
- The overall score is about 53% mAP50, so the ">90%" target was met only for person, not for the whole model.

## Validation split check (laptop, 201 images, 437 boxes)
Run with `yolo val` on the laptop CPU, image size 640.

| Class | PyTorch mAP50 | OpenVINO mAP50 |
|---|---|---|
| person | 0.934 | 0.904 |
| chair | 0.896 | 0.892 |
| door | 0.535 | 0.517 |
| table | 0.356 | 0.376 |
| backpack | 0.360 | 0.356 |
| trash_can | 0.177 | 0.298 |
| **All classes** | **0.543** | **0.563** |
| mAP50-95 (all) | 0.418 | 0.426 |

## Optimisation (laptop CPU, Intel Core i7-1355U, validation images, image size 640)
Speed from the `Speed:` line of `yolo val` (inference time per image only).

| Model | Inference per image (ms) | Approx. FPS | mAP50 (all, valid) |
|---|---|---|---|
| best.pt (PyTorch) | 114.7 | 8.7 | 0.543 |
| OpenVINO FP32 | 257.0 | 3.9 | 0.563 |
| OpenVINO INT8 | not tried | | |

For reference, the same `best.pt` on the cloud T4 ran at 8.8 ms per image.

**Finding.** The OpenVINO export matched PyTorch on accuracy but was **slower** on this laptop (257 ms vs 115 ms,
repeated twice with a similar result). The live demo therefore uses the PyTorch model (`models/best.pt`), which runs at
about 8 to 9 frames per second on the CPU, enough for spoken alerts. Options not tried: INT8 quantisation, a smaller
image size, or a smaller YOLOv8n model.

A video-based `scripts/benchmark.py` run was not used, because decoding the 4K iPhone `.mov` file was too slow on this
laptop.


## Distance accuracy (LiDAR vs tape measure)
Method: an object was placed at a measured distance from the phone camera (tape measure), and the distance
reported by `live_pipeline.py` was compared with it. Individual readings were not recorded; each check was
read directly against the tape measure.

| True distance (tape measure) | App reading | Maximum error observed |
|---|---|---|
| 1 m | within 0.2 m of true | 0.2 m or less |
| 2 m | within 0.2 m of true | 0.2 m or less |
| 3 m | within 0.2 m of true | 0.2 m or less |
| 4 m | within 0.2 m of true | 0.2 m or less |

Result: all readings agreed with the tape measure to within 0.2 m over the 1 to 4 m range.
Limitation: the individual readings and the number of samples per distance were not logged, so a mean error
and spread cannot be reported.

## Load test
_To measure_ with `scripts/load_test.py` against the running API.

Served on the laptop CPU (models/best.pt through FastAPI), 0 errors in 150 requests.
- concurrency=1: 50 requests, 6.3 req/s, latency mean=158 ms, p50=155 ms, p95=165 ms, max=326 ms
- concurrency=5: 100 requests, 6.9 req/s, latency mean=715 ms, p50=725 ms, p95=780 ms, max=885 ms
Throughput saturates near 7 req/s (CPU-bound), so extra concurrency raises latency instead of throughput.
Finding: calling the API as http://localhost:8001 added about 2.1 s per request on Windows (IPv6 tried first, then
IPv4). Using 127.0.0.1 removed the delay.

## Evidence files
- `runs/run1/results.csv`, `results.png`, PR and F1 curves, confusion matrices: training evidence.
- `mlruns_aws/`: MLflow experiment record from the cloud run.
- Screenshots of the EC2 instance (`g4dn.xlarge`, us-east-2) and the approved GPU quota (8 vCPUs for On-Demand G and
  VT instances).
