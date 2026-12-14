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
- [ ] Person standing 3 m away: label and distance within 0.15 m of the tape measure.
- [ ] Person at left, centre and right: direction words match.
- [ ] Person walking toward the phone: "approaching" is spoken.
- [ ] Table, chair and door within 2.5 m are announced; none beyond that.
- [ ] Unplug the cable mid-run: the script reports "Stream stopped" and exits, with no hang.
- [ ] Run for 5 minutes: no crash, memory stable.

## Record results
Add a pass/fail table and the dates in your report. Save the output of `pytest -v`, the benchmark table and the load
test numbers.
