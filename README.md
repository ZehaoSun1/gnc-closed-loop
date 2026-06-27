# Closed-Loop GNC for a Model Rocket

A capstone project building a complete **Guidance–Navigation–Control** system,
synthesizing prior work in 6-DOF flight simulation and Kalman-filter state
estimation into a single closed-loop system that plans an optimal trajectory,
estimates its own state from noisy sensors, and corrects for disturbances in
real time.

See [`PROJECT_SPEC.md`](PROJECT_SPEC.md) for the full specification and motivation.

---

## Progress

- [x] Phase 1: Vehicle model and open-loop baseline
- [ ] Phase 2: Trajectory optimization (Guidance)
- [ ] Phase 3: State estimation in the loop (Navigation)
- [ ] Phase 4: Closed-loop feedback control (Control)
- [ ] Phase 5: Monte Carlo robustness analysis
- [ ] Phase 6: Sensitivity / failure boundary (stretch)
- [ ] Phase 7: Polish and documentation

---

## Setup

```bash
python -m venv venv
# Windows:
venv\Scripts\activate
# macOS / Linux:
source venv/bin/activate

pip install -r requirements.txt
```

## Running Phase 1

```bash
python scripts/phase1_open_loop.py
```

## Running tests

```bash
pytest tests/ -v
```
