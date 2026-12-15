# Test plan

Run automated tests with `pytest -v`. CI runs them on every push.

| Test type | What it checks | Where | Automated |
|---|---|---|---|
| Unit | Bearing, direction words, depth sampling, closing speed, alert rules | `tests/test_spatial.py`, `tests/test_alerts_config.py` | Yes |
| Functional | `/predict` returns the correct schema, spoken names, directions | `tests/test_api.py` | Yes |
| Integration | API + detector interface (stubbed model); dataset classes match the alert config | `tests/test_api.py`, `tests/test_alerts_config.py` | Yes |
| Error handling | Empty file, non-image, missing file, oversize, bad field of view, model failure | `tests/test_api.py` | Yes |
| Regression | Frozen direction outputs for known inputs | `tests/test_regression.py`, `tests/golden/` | Yes |
| Performance | API overhead per request; model FPS and latency before and after optimisation | `tests/test_api.py`, `scripts/benchmark.py` | Partly |
| Load / stress | Concurrent clients, error rate, throughput | `scripts/load_test.py` | Run by hand |
| System (end to end) | Phone to laptop to speech in the classroom | Checklist below | Manual |

## System test checklist (manual, with the iPhone)
- [ ] Alert "Navigation assistant ready" is heard at startup.
- [x] Distance at 1, 2, 3 and 4 m: every reading within 0.2 m of the tape measure (see `docs/RESULTS.md`).
- [ ] Person standing 3 m away: label correct.
- [ ] Person at left, centre and right: direction words match.
- [ ] Person walking toward the phone: "approaching" is spoken.
- [ ] Table, chair and door within 2.5 m are announced; none beyond that.
- [ ] Unplug the cable mid-run: the script reports "Stream stopped" and exits, with no hang.
- [ ] Run for 5 minutes: no crash, memory stable.

## Results (run 14 to 15 December 2026)
| Test type | Result | Evidence / notes |
|---|---|---|
| Unit, functional, integration, error handling, regression | **Pass**: 56 tests passed on the laptop (Python 3.11.9), 1 harmless Starlette deprecation warning | `pytest -v` output (re-run and save a screenshot before submitting) |
| Performance (model) | **Pass**, with a finding: PyTorch 114.7 ms per image on the laptop CPU, OpenVINO FP32 257.0 ms (slower, same accuracy). The T4 GPU ran the model at 8.8 ms per image | `yolo val` Speed lines, `docs/RESULTS.md` |
| Load / stress | **Pass**: 150 requests, 0 errors. 1 client: 6.3 req/s, p95 165 ms. 5 clients: 6.9 req/s, p95 780 ms | `scripts/load_test.py`, `docs/RESULTS.md` |
| Model accuracy | Overall mAP50 0.526, person 0.966, chair 0.787 (test split). Backpack and trash can are too rare to trust | `docs/RESULTS.md` |
| System (phone to laptop to speech) | **Partly done**: USB streaming, detection and spoken alerts work; distance readings within 0.2 m. Remaining checklist items above are to be ticked after the classroom run | Demo recording, `docs/DEMO_EVIDENCE.md` |

### Defects found by testing
| Problem found | How it was found | Fix |
|---|---|---|
| Text-to-speech spoke only once | System test with the live script | Switched to Windows SAPI speech |
| `ModuleNotFoundError: blindnav` when running `train.py` | Smoke training run | Repo root added to the import path (`PYTHONPATH=.` on the server) |
| Dataset class names did not match the Roboflow export order | Checking `data.yaml` against `indoor.yaml` | Class order made alphabetical to match |
| Load test showed about 2.3 s per request | Concurrency 1 had the same latency as concurrency 5 | `localhost` on Windows tried IPv6 first; using `127.0.0.1` gave 158 ms |
| Benchmark froze the laptop | Running `benchmark.py` on a 4K `.mov` | Used `yolo val` for the speed comparison |
| OpenCV window error (`imshow not implemented`) | Running the live script | Reinstalled the full `opencv-python` instead of the headless build |

### Known limitations
- The test split has only 3 trash-can and 6 backpack boxes, so those scores are unreliable.
- Limited data in comparison to real world use 
- Not tested with blind or low-vision users
