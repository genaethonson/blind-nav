# Project scope

## Objective
Give spoken, direction-aware warnings about nearby indoor objects and people using an iPhone camera and LiDAR, as a
computer vision deployment project (detection and tracking).

## Hardware
- **iPhone 15 Pro Max** (rear camera + LiDAR) as the sensor, streaming over USB with Record3D.
- **Windows laptop** (Intel Iris Xe, CPU inference) runs the model.
- Instructor confirmed that phone-as-sensor with laptop inference counts as the assigned hardware deployment
  (record the date: ____).
- Model training runs on a cloud platform (GCP, Azure or AWS), as required.

## In scope
- Detect and track: person, chair, table, door, whiteboard, backpack, trash can.
- Direction (left / ahead / right) from the bounding box and camera geometry.
- Distance from LiDAR depth, up to about 5 m.
- "Approaching" alerts for people, from tracked distance over time.
- Spoken output with priority and rate limiting.
- API, Streamlit web app, Docker image, tests, CI, MLflow tracking.
- Optimisation (OpenVINO, optional INT8) with measured before/after latency.
- Demo in a classroom.

## Out of scope
- Outdoor objects (vehicles, bicycles, hydrants, benches, signs).
- Crosswalks and pedestrian signals (removed by decision; the design is documented in the project chat and can be
  revisited as future work).
- Route planning or navigation.
- Running the model on the phone itself (Core ML would need a Mac and Xcode).
- Testing with blind or low-vision users.
- Use as a safety device.

## Proposed success targets (confirm or adjust with your team)
| Metric | Target | How measured |
|---|---|---|
| Detector mAP50 on the held-out test split | at least 0.90 overall; report per class | `train/train.py` (MLflow) |
| Inference speed after optimisation | at least 10 FPS on the laptop | `scripts/benchmark.py` |
| Distance error vs tape measure at 1, 2, 3, 4 m | within about 0.15 m | manual test, 10 readings each |
| Direction correctness | at least 95% in a left / ahead / right test | manual test |
| API error rate under load | 0% at 10 concurrent clients | `scripts/load_test.py` |

## Risks
| Risk | Mitigation |
|---|---|
| USB connection to the iPhone is unreliable | Fix early; fall back to Record3D Wi-Fi streaming; keep a recorded demo video |
| Cloud GPU quota is zero on a new account | Request quota on day one |
| Too little labeled data for door and whiteboard | Film the demo room; combine with public datasets |
| LiDAR degrades in bright sun or on glass | Demo away from windows |
| Laptop too slow for real time | OpenVINO export, lower image size, skip frames |
