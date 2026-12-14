# Results (fill in as you measure)

## Detector accuracy (test split, from MLflow)
| Class | AP50 |
|---|---|
| person | |
| chair | |
| table | |
| door | |
| whiteboard | |
| backpack | |
| trash_can | |
| **Overall mAP50 / mAP50-95** | |

Dataset version: ____  Images (train / valid / test): ____

## Optimisation (laptop CPU, same frames)
Paste the table written by `scripts/benchmark.py`.

| Model | Mean latency (ms) | p95 latency (ms) | FPS |
|---|---|---|---|
| best.pt (PyTorch) | | | |
| OpenVINO FP32 | | | |
| OpenVINO INT8 (if used) | | | |

## Distance accuracy (LiDAR vs tape measure)
| True distance | Mean reading | Error |
|---|---|---|
| 1 m | | |
| 2 m | | |
| 3 m | | |
| 4 m | | |

## Load test
requests=____ concurrency=____ errors=____ throughput=____ req/s p95=____ ms
