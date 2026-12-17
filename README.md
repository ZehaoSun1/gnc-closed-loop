# Closed-Loop GNC for a Model Rocket

A capstone project building a complete **Guidance–Navigation–Control** system for a
2D model rocket. The system plans an optimal trajectory, estimates its own state from
noisy sensors, and corrects for disturbances in real time using a feedback controller
— all validated with a 300-run Monte Carlo analysis and a failure-boundary sweep.

This is the third project in a three-part arc:

| Project | Layer | What it proves |
|---|---|---|
| [rocket-sim](https://github.com/ZehaoSun1/rocket-sim) | True physics | Perfect-knowledge flight dynamics |
| [kalman-sensor-fusion](https://github.com/ZehaoSun1/kalman-sensor-fusion) | Estimation | Recovering state from noisy sensors |
| **gnc-closed-loop** (this repo) | Full GNC loop | Closing the loop: planning + estimating + correcting |

The throughline across all three: a perfect simulation assumes perfect knowledge and
perfect execution. Real systems have neither — they estimate, plan, and continuously
correct. This project adds the final piece.

---

## The GNC Loop

```
┌─────────────────────────────────────────────────────────────────┐
│                                                                 │
│  Reference      ┌──────────┐    u_corrected    ┌────────────┐  │
│  trajectory ───►│   LQR    │──────────────────►│    True    │  │
│                 │controller│                   │  dynamics  │  │
│           ▲     └──────────┘                   │ (+ wind)   │  │
│           │          ▲                         └─────┬──────┘  │
│           │          │ x_est                         │         │
│           │     ┌────┴─────┐    noisy sensors        │         │
│           │     │   EKF    │◄────────────────────────┘         │
│           │     │ (6-state)│                                   │
│           │     └──────────┘                                   │
│           │                                                     │
│  Phase 2  │  Phase 3/4 Navigation              Phase 1 Dynamics│
│  Guidance │  Phase 4 Control                                    │
└─────────────────────────────────────────────────────────────────┘
```

At every 50 ms timestep: the LQR computes a correction from the EKF's state estimate,
the corrected control is applied to the true (wind-disturbed) dynamics, and the resulting
noisy sensor measurements update the EKF for the next step.

---

## Results at a Glance

**Single run (5 m/s crosswind, Phase 4):**

| Scenario | Miss distance |
|---|---|
| Open-loop (constant gimbal) | +37 m |
| Optimal open-loop (Phase 2 plan, no feedback) | +34 m |
| **Full closed-loop (EKF + LQR)** | **+23 m** |
| Oracle: LQR with true state (upper bound) | −0.3 m |

**Monte Carlo (300 runs, wind ~ N(0, 4 m/s), thrust ±3%, Phase 5):**

| Metric | Optimal open-loop | Closed-loop | Improvement |
|---|---|---|---|
| Mean \|miss\| | 24.3 m | **18.7 m** | −23% |
| Median \|miss\| | 21.3 m | **15.4 m** | −28% |
| 90th percentile | 45.5 m | **37.7 m** | −17% |
| Within 25 m | 58% | **72%** | +14 pp |
| Within 50 m | 91% | **96%** | +5 pp |

**Wind sensitivity (Phase 6):**
- Consistent **21–29% improvement** over open-loop for all winds 2–20 m/s
- **Zero-wind deadband**: at 0 m/s wind, closed-loop hurts (6.9 m vs 0.4 m) — see below
- No saturation cliff found up to 20 m/s

---

## Vehicle Model (Phase 1)

A 2D (vertical plane) model rocket with controllable thrust-vector gimbal:

```
State:    s = [x, z, vx, vz, mass]
Controls: u = [thrust (N), gimbal angle (rad)]
```

**Parameters (mid-power model rocket):**
- Dry mass 1.0 kg, propellant 0.3 kg, T_max = 40 N, Isp = 100 s
- Drag: Cd = 0.5, A_ref = 0.004 m² (≈ 7 cm diameter)
- Burn duration ≈ 7 s at full throttle, coast ≈ 22 s to landing

**Drag is computed against relative air velocity**, not ground velocity:
```
v_rel_x = vx − wind_x
drag = −½ · ρ(z) · Cd · A · |v_rel|² · (v_rel / |v_rel|)
```
This is what makes a crosswind physically meaningful: it changes the drag direction
and magnitude, not just the lateral drift.

**Open-loop baseline** (constant 2.5° gimbal, 5 m/s crosswind): misses by +37 m.
This establishes the baseline that each subsequent phase must improve on.

---

## Trajectory Optimization — Guidance (Phase 2)

**Direct single-shooting transcription**: discretize the trajectory into N=20 control
nodes, each held constant for 2 s, and pose the flight as a constrained nonlinear
optimization solved by `scipy.optimize.minimize` (SLSQP).

**Cost function (Bryson weighting):**
```
J = w_fuel · (mass_initial − mass_final) / mass_prop
  + w_miss · (x_landing − x_target)²
```

**Constraints:**
- `0 ≤ thrust ≤ T_max` (physical engine limits)
- `|gimbal| ≤ 15°` (structural limit)
- `peak_accel ≤ 10 g` (structural G-limit)

**Result (no wind):** Lands at x = 199.6 m using 178 g of propellant.
This plan is optimal under calm conditions but degrades when flown in wind — it
misses by +34 m under 5 m/s crosswind with no feedback. That gap is what the
controller in Phase 4 must close.

---

## State Estimation — Navigation (Phase 3)

An **Extended Kalman Filter** estimates the 5-element state `[x, z, vx, vz, mass]`
in real time from three sensor types:

| Sensor | Measurement | Rate | Noise (1σ) |
|---|---|---|---|
| GPS | x, z position | 1 Hz | 3 m |
| Barometer | z altitude | 10 Hz | 1 m |
| Accelerometer | specific force [ax, az] | 20 Hz | 0.5 m/s² |

**Why EKF, not plain Kalman?** Drag is quadratic in velocity, mass appears in the
denominator of acceleration, and air density is exponential in altitude — the
dynamics are nonlinear. The EKF linearizes them at each step via numerical Jacobians.

**The EKF two-step per timestep:**
```
Predict:  x̂_{k|k-1} = RK4(x̂_{k-1}, u_k)          (nonlinear propagation)
          P_{k|k-1}  = Fk P_{k-1} Fk^T + Q          (linearized covariance)

Update:   ν   = z − h(x̂)                             (innovation)
          K   = P H^T (H P H^T + R)^{-1}             (Kalman gain)
          x̂  ← x̂ + K ν                              (state correction)
          P   ← (I−KH) P (I−KH)^T + K R K^T         (Joseph form)
```

---

## Closed-Loop Control — The Control Problem (Phase 4)

### The LQR

A **time-varying Linear Quadratic Regulator** computes a correction to the nominal
control at each step:

```
δx_k = x̂_k − x_ref_k          (deviation from reference trajectory)
δu_k = −K_k · δx_k             (LQR correction)
u_k  = clip(u_ref_k + δu_k)    (total control, clipped to physical limits)
```

K_k is found by sweeping the **discrete-time Riccati equation** backwards from
the terminal time N to step 0:

```
P_N = Q_f
for k = N-1, ..., 0:
    K_k = (R + Bk^T P_{k+1} Bk)^{-1} Bk^T P_{k+1} Ak
    P_k = Q + (Ak − Bk K_k)^T P_{k+1} (Ak − Bk K_k) + K_k^T R K_k
```

where Ak = ∂f/∂x and Bk = ∂f/∂u are computed by central finite differences
along the reference trajectory.

**Note on the Q/R naming conflict:** Both the EKF and the LQR use matrices called
Q and R, but they are completely different quantities:
- EKF Q/R: process noise covariance / sensor noise covariance (units: m², m²/s²)
- LQR Q/R: state error cost / control effort cost (dimensionless weights)

**Tuning (Bryson's rule):**
```python
Q = diag([0.04, 0, 0, 0, 0])    # 1/(5 m)² on x position only
R = diag([100, 13000])           # very expensive gimbal corrections (≤ 0.5° per step)
```
Only x position is penalized in Q. Penalizing vx or vz directly creates a
vx→gimbal coupling that saturates corrections for any realistic wind error.

---

### The Debugging Story

The first four LQR tuning attempts all made landing **worse** than open-loop:

| Attempt | Q/R | Miss |
|---|---|---|
| 1 (Bryson with vx penalty) | Q non-zero on vx | +66 m |
| 2 (manual tuning) | various | +56 m |
| 3 (x-only Q, large R) | Q[0,0]=0.04 | +60 m |
| 4 (wind-compensated reference) | same | +66 m |
| **Open-loop baseline** | — | **+34 m** |

**Root cause diagnosis:** Step-level diagnostics revealed the EKF was producing
a systematically biased velocity estimate. The cause: the EKF's accelerometer
prediction used `wind_x = 0` internally, but the true rocket flew in `wind_x = 5 m/s`.

The discrepancy in drag:
```
True drag:      f(vx − 5.0)   (less deceleration, since relative speed is lower)
EKF predicted:  f(vx − 0.0)   (more deceleration than actually occurred)
```
The EKF's Kalman gain for vx from this accelerometer residual is negative
(in the model, higher vx causes more drag, so a positive drag residual implies
vx is too high). The filter therefore **decreased** its vx estimate by ~0.025 m/s
per step, accumulating a ~3.5 m/s bias by end-of-burn.

The time-varying LQR gain ramps up near end-of-burn (correct behavior: these
are the last steps with gimbal authority). Combined with the 3.5 m/s vx error,
the gimbal command spiked to **+13°** (rightward) at step ~120 — the wrong
direction, since the rocket was already going to land right of target. The extra
rightward velocity persisted through the 22 s coast, producing a +66 m miss.

**Isolating the fault:** Bypassing the EKF and feeding true state directly to
the LQR landed at **199.7 m (−0.3 m miss)**, proving the LQR algorithm and
Riccati gains were correct. The EKF was the sole cause of failure.

---

### The Wind-Augmented EKF Fix

The EKF state was extended from 5 to **6 elements** by adding `wind_x` as a
learned state:

```
State: [x, z, vx, vz, mass, wind_x]
```

**Wind dynamics model:** `wind_x_{k+1} = wind_x_k` (constant wind, small process noise).

**Why this works — the observability argument:** Wind changes the drag force at
every step. With wind_x in the state, the predicted accelerometer reading now
depends on the current wind estimate:
```
h_acc_pred = specific_force(state[:5], u, wind_x=state[5])
```
The accelerometer Jacobian H gains a new column:
```
∂h_acc / ∂wind_x ≠ 0   (drag depends on relative velocity = vx − wind_x)
```
Random sensor noise averages to zero over many steps; a consistent wind produces
a consistent same-sign residual every step. After ~20–50 steps (1–2.5 seconds
of flight), the Kalman gain drives state[5] toward the true wind.

**Initial condition:** `wind_x = 0` with P[5,5] = 25 m²/s² (5 m/s 1-sigma prior),
reflecting complete ignorance of the wind at launch.

**Result:** EKF converged to 5.29 m/s estimate (true: 5.0 m/s, error: +0.29 m/s).
Miss distance: **22.7 m** vs 34.1 m open-loop — 11.5 m improvement.

The remaining 22.7 m gap (vs. 0.3 m oracle) reflects the convergence latency:
for the first ~5 seconds of the 7-second burn, the EKF's wind estimate is still
imprecise, and early corrections are slightly wrong. Higher-rate or less-noisy
accelerometers, or a wind prior from a ground anemometer, would close this gap.

---

## Monte Carlo Robustness Analysis (Phase 5)

A single successful Phase 4 run could be lucky. The Monte Carlo proves the
improvement is structural.

**Setup:**
- N = 300 independent runs
- Per run: `wind_x ~ N(0, 4 m/s)`, `thrust_factor ~ clip(N(1, 3%), ±12%)`,
  unique sensor noise seed
- All three scenarios evaluated under the same disturbance draw
- **Same no-wind reference for all scenarios** (fair/realistic: the controller
  has no advance knowledge of the wind)

**Full results:**

| Metric | A. Simple OL | B. Optimal OL | C. Closed-loop |
|---|---|---|---|
| Mean \|miss\| | 86.5 m | 24.3 m | **18.7 m** |
| Std of miss | 81.3 m | 30.3 m | **23.2 m** |
| Median \|miss\| | 78.5 m | 21.3 m | **15.4 m** |
| 90th pct \|miss\| | 167.7 m | 45.5 m | **37.7 m** |
| Within 10 m | 7% | 23% | **30%** |
| Within 25 m | 17% | 58% | **72%** |
| Within 50 m | 33% | 91% | **96%** |

The 86.5 m mean miss for the simple open-loop (Scenario A) reflects how badly a
constant-gimbal plan performs when the wind sign is unknown — a −5.6 m/s leftward
wind pushed a rightward-aimed rocket 178 m left of target in one run.

---

## Failure Boundary (Phase 6)

**Setup:** Wind swept from 0 to 20 m/s in 2 m/s steps, 40 sensor-noise seeds per
level, nominal thrust. Only Scenarios B and C compared.

**Results:**

| Wind | B mean \|miss\| | C mean \|miss\| | Ratio C/B |
|---|---|---|---|
| 0 m/s | 0.4 m | 6.9 m | 16.9 — **C loses** |
| 2 m/s | 13.6 m | 11.3 m | 0.83 |
| 4 m/s | 27.4 m | 19.4 m | 0.71 |
| 8 m/s | 54.6 m | 40.4 m | 0.74 |
| 14 m/s | 94.4 m | 74.8 m | 0.79 |
| 20 m/s | 135.4 m | 102.7 m | 0.76 |

**The zero-wind deadband (0 m/s):** When there is no wind, the no-wind optimal
plan is already perfect — open-loop lands within 0.4 m. The closed-loop controller
still applies corrections because the EKF interprets accelerometer noise as a small
wind signal and the LQR acts on it, introducing ~7 m of unnecessary scatter.

This is a fundamental property of feedback controllers: in a zero-disturbance
environment, a controller with no deadband can only degrade performance by reacting
to noise. Real autopilots address this with explicit deadbands or minimum-wind
thresholds before engaging corrections.

**No saturation cliff found up to 20 m/s.** The ratio C/B stays flat at 0.71–0.83
across the entire 2–20 m/s range. Two reasons:
1. The EKF converges *faster* at higher winds (residuals are larger, SNR improves
   with wind magnitude), so state estimates are more accurate at 20 m/s than at 2 m/s.
2. The conservative LQR gains (R[gimbal] = 13 000) keep gimbal corrections sub-degree
   even at large wind errors, preventing saturation.

**Operational envelope:** The closed-loop system provides consistent benefit for
winds ≥ ~2 m/s. Below that threshold it is counterproductive. The upper wind limit,
if it exists, is above 20 m/s and was not found in this sweep.

---

## Connection to Prior Projects

### rocket-sim (Project 1)

rocket-sim built a 6-DOF flight dynamics model (3D, full rotational dynamics) and
showed that without any corrections, small launch-angle errors or wind gusts cause
large trajectory divergence. It established the simulation framework and the physical
intuition for how drag, thrust, and gravity interact during flight.

This project re-implements a simplified 2D version of those dynamics
(`src/dynamics.py`) — self-contained, no dependency on the prior repo — and
adds two things rocket-sim deliberately excluded: controllable thrust direction
(gimbal) and feedback correction.

### kalman-sensor-fusion (Project 2)

kalman-sensor-fusion built the estimation layer: given noisy GPS, barometer, and
accelerometer readings, an EKF recovers the vehicle's state from what the sensors
actually measure. The key lesson from that project was **observability** — not every
state can be identified from every sensor, and which sensors observe which states is
determined by the structure of the measurement Jacobian H.

That observability question returned in Phase 4 of this project. Adding `wind_x` as
a 6th EKF state is viable only because the accelerometer has a non-zero `∂h/∂wind_x`
column — wind changes drag, drag changes the specific force the accelerometer reads.
If that Jacobian column were zero (e.g., if drag depended only on altitude, not on
velocity), wind would be unobservable and the augmentation would fail.

This project extends the EKF from kalman-sensor-fusion by augmenting the state with
a latent environmental variable (wind) that is never directly measured, but is
identifiable from the physics residuals in a sensor that observes something wind
affects. The same principle applies to estimating atmospheric density, ballistic
coefficient, or actuator bias in real vehicles.

### This project (Project 3)

Closes the loop. The question this project answers is not "what is the state?" (P2)
or "what will the trajectory be if I execute this plan?" (P1), but: "given only a
noisy, delayed estimate of where I am, can I steer myself back onto the optimal plan
in real time?" The answer is yes — but only if the estimation layer is accurate
enough that corrections go in the right direction, which Phase 4's debugging arc
demonstrated is non-trivial.

---

## Code Structure

```
src/
  dynamics.py     — 2D rocket equations of motion, RK4 integrator
  simulation.py   — full-flight runner, open-loop control builder
  optimizer.py    — direct single-shooting trajectory optimizer
  estimator.py    — 6-state wind-augmented EKF, sensor simulation
  controller.py   — time-varying LQR, backward Riccati sweep

scripts/
  phase1_open_loop.py        — open-loop baseline and disturbance demo
  phase2_trajectory_opt.py   — trajectory optimization and validation
  phase3_estimation.py       — EKF-in-the-loop state estimation demo
  phase4_closed_loop.py      — full GNC loop: EKF + LQR under crosswind
  phase5_monte_carlo.py      — 300-run Monte Carlo robustness analysis
  phase6_wind_sensitivity.py — wind sweep, failure boundary characterization

tests/
  test_dynamics.py    — energy conservation, mass depletion, drag signs
  test_estimator.py   — EKF predict/update, covariance positivity
  test_controller.py  — Riccati recursion, gain sign check
  test_optimizer.py   — optimizer convergence on zero-wind baseline
```

---

## Setup and Running

```bash
python -m venv venv

# Windows
venv\Scripts\activate
# macOS / Linux
source venv/bin/activate

pip install -r requirements.txt
```

**Run all phases in order:**

```bash
python scripts/phase1_open_loop.py
python scripts/phase2_trajectory_opt.py
python scripts/phase3_estimation.py
python scripts/phase4_closed_loop.py      # ~30 s
python scripts/phase5_monte_carlo.py      # ~5 min (300 runs)
python scripts/phase6_wind_sensitivity.py # ~5 min (440 runs)
```

Plots are saved to `results/` (gitignored; created on first run).

**Run tests:**

```bash
pytest tests/ -v
```

---

## Key Equations

**Rocket equations of motion:**
```
ẋ   = vx
ż   = vz
v̇x  = (T·sin(δ) − ½ρ·Cd·A·|v_rel|·(vx−wind_x)) / m
v̇z  = (T·cos(δ) − ½ρ·Cd·A·|v_rel|·vz) / m − g
ṁ   = −T / (Isp · g)
```

**EKF covariance prediction (Joseph form):**
```
P_{k|k} = (I − KH) P_{k|k-1} (I − KH)^T + K R K^T
```
The Joseph form is used instead of the simpler `P = (I−KH)P` because it
preserves symmetry under floating-point arithmetic, preventing the covariance
from becoming non-positive-definite over long flights.

**LQR gain (finite-horizon discrete-time):**
```
K_k = (R + Bk^T P_{k+1} Bk)^{-1} · Bk^T P_{k+1} · Ak
```

**Wind observability via accelerometer Jacobian:**
```
∂(specific_force_x) / ∂wind_x
  = ∂/∂wind_x [ (T·sin(δ) + drag_x(vx−wind_x)) / m ]
  = ½ · ρ · Cd · A · (vx − wind_x) / m   ≠ 0  during powered flight
```
This non-zero entry in H is what makes wind_x identifiable from the accelerometer.

---

## Limitations

- **2D model only.** Real rockets have 6 DOF; roll, pitch, and yaw dynamics are
  not modeled. The gimbal acts directly in the vertical plane with no lag or
  actuator dynamics.
- **Constant wind model.** Wind is assumed constant in time and space. Gusts,
  wind shear, or turbulence would require a more sophisticated wind model or a
  larger wind process-noise covariance.
- **EKF convergence latency.** The wind estimate converges in ~5 seconds, most of
  the 7-second burn window. A wind anemometer on the launch pad providing a prior
  estimate would eliminate this cold-start cost.
- **No actuator saturation in the Riccati sweep.** The LQR is designed for a
  linear unconstrained system; clipping the gimbal to ±15° is a post-hoc
  approximation. At very high winds the clipping may cause the closed-loop system
  to diverge from the Riccati-optimal solution.
- **Upper wind limit not found.** The Phase 6 sweep ran to 20 m/s without finding
  a saturation cliff. Extending to 30–40 m/s would locate the true upper limit.
# Closed-Loop GNC for a Model Rocket

A capstone project building a complete **Guidance–Navigation–Control** system for a
2D model rocket. The system plans an optimal trajectory, estimates its own state from
noisy sensors, and corrects for disturbances in real time using a feedback controller
— all validated with a 300-run Monte Carlo analysis and a failure-boundary sweep.

This is the third project in a three-part arc:

| Project | Layer | What it proves |
|---|---|---|
| [rocket-sim](https://github.com/zehaosun/rocket-sim) | True physics | Perfect-knowledge flight dynamics |
| [kalman-sensor-fusion](https://github.com/zehaosun/kalman-sensor-fusion) | Estimation | Recovering state from noisy sensors |
| **gnc-closed-loop** (this repo) | Full GNC loop | Closing the loop: planning + estimating + correcting |

The throughline across all three: a perfect simulation assumes perfect knowledge and
perfect execution. Real systems have neither — they estimate, plan, and continuously
correct. This project adds the final piece.

---

## The GNC Loop

```
┌─────────────────────────────────────────────────────────────────┐
│                                                                 │
│  Reference      ┌──────────┐    u_corrected    ┌────────────┐  │
│  trajectory ───►│   LQR    │──────────────────►│    True    │  │
│                 │controller│                   │  dynamics  │  │
│           ▲     └──────────┘                   │ (+ wind)   │  │
│           │          ▲                         └─────┬──────┘  │
│           │          │ x_est                         │         │
│           │     ┌────┴─────┐    noisy sensors        │         │
│           │     │   EKF    │◄────────────────────────┘         │
│           │     │ (6-state)│                                   │
│           │     └──────────┘                                   │
│           │                                                     │
│  Phase 2  │  Phase 3/4 Navigation              Phase 1 Dynamics│
│  Guidance │  Phase 4 Control                                    │
└─────────────────────────────────────────────────────────────────┘
```

At every 50 ms timestep: the LQR computes a correction from the EKF's state estimate,
the corrected control is applied to the true (wind-disturbed) dynamics, and the resulting
noisy sensor measurements update the EKF for the next step.

---

## Results at a Glance

**Single run (5 m/s crosswind, Phase 4):**

| Scenario | Miss distance |
|---|---|
| Open-loop (constant gimbal) | +37 m |
| Optimal open-loop (Phase 2 plan, no feedback) | +34 m |
| **Full closed-loop (EKF + LQR)** | **+23 m** |
| Oracle: LQR with true state (upper bound) | −0.3 m |

**Monte Carlo (300 runs, wind ~ N(0, 4 m/s), thrust ±3%, Phase 5):**

| Metric | Optimal open-loop | Closed-loop | Improvement |
|---|---|---|---|
| Mean \|miss\| | 24.3 m | **18.7 m** | −23% |
| Median \|miss\| | 21.3 m | **15.4 m** | −28% |
| 90th percentile | 45.5 m | **37.7 m** | −17% |
| Within 25 m | 58% | **72%** | +14 pp |
| Within 50 m | 91% | **96%** | +5 pp |

**Wind sensitivity (Phase 6):**
- Consistent **21–29% improvement** over open-loop for all winds 2–20 m/s
- **Zero-wind deadband**: at 0 m/s wind, closed-loop hurts (6.9 m vs 0.4 m) — see below
- No saturation cliff found up to 20 m/s

---

## Vehicle Model (Phase 1)

A 2D (vertical plane) model rocket with controllable thrust-vector gimbal:

```
State:    s = [x, z, vx, vz, mass]
Controls: u = [thrust (N), gimbal angle (rad)]
```

**Parameters (mid-power model rocket):**
- Dry mass 1.0 kg, propellant 0.3 kg, T_max = 40 N, Isp = 100 s
- Drag: Cd = 0.5, A_ref = 0.004 m² (≈ 7 cm diameter)
- Burn duration ≈ 7 s at full throttle, coast ≈ 22 s to landing

**Drag is computed against relative air velocity**, not ground velocity:
```
v_rel_x = vx − wind_x
drag = −½ · ρ(z) · Cd · A · |v_rel|² · (v_rel / |v_rel|)
```
This is what makes a crosswind physically meaningful: it changes the drag direction
and magnitude, not just the lateral drift.

**Open-loop baseline** (constant 2.5° gimbal, 5 m/s crosswind): misses by +37 m.
This establishes the baseline that each subsequent phase must improve on.

---

## Trajectory Optimization — Guidance (Phase 2)

**Direct single-shooting transcription**: discretize the trajectory into N=20 control
nodes, each held constant for 2 s, and pose the flight as a constrained nonlinear
optimization solved by `scipy.optimize.minimize` (SLSQP).

**Cost function (Bryson weighting):**
```
J = w_fuel · (mass_initial − mass_final) / mass_prop
  + w_miss · (x_landing − x_target)²
```

**Constraints:**
- `0 ≤ thrust ≤ T_max` (physical engine limits)
- `|gimbal| ≤ 15°` (structural limit)
- `peak_accel ≤ 10 g` (structural G-limit)

**Result (no wind):** Lands at x = 199.6 m using 178 g of propellant.
This plan is optimal under calm conditions but degrades when flown in wind — it
misses by +34 m under 5 m/s crosswind with no feedback. That gap is what the
controller in Phase 4 must close.

---

## State Estimation — Navigation (Phase 3)

An **Extended Kalman Filter** estimates the 5-element state `[x, z, vx, vz, mass]`
in real time from three sensor types:

| Sensor | Measurement | Rate | Noise (1σ) |
|---|---|---|---|
| GPS | x, z position | 1 Hz | 3 m |
| Barometer | z altitude | 10 Hz | 1 m |
| Accelerometer | specific force [ax, az] | 20 Hz | 0.5 m/s² |

**Why EKF, not plain Kalman?** Drag is quadratic in velocity, mass appears in the
denominator of acceleration, and air density is exponential in altitude — the
dynamics are nonlinear. The EKF linearizes them at each step via numerical Jacobians.

**The EKF two-step per timestep:**
```
Predict:  x̂_{k|k-1} = RK4(x̂_{k-1}, u_k)          (nonlinear propagation)
          P_{k|k-1}  = Fk P_{k-1} Fk^T + Q          (linearized covariance)

Update:   ν   = z − h(x̂)                             (innovation)
          K   = P H^T (H P H^T + R)^{-1}             (Kalman gain)
          x̂  ← x̂ + K ν                              (state correction)
          P   ← (I−KH) P (I−KH)^T + K R K^T         (Joseph form)
```

---

## Closed-Loop Control — The Control Problem (Phase 4)

### The LQR

A **time-varying Linear Quadratic Regulator** computes a correction to the nominal
control at each step:

```
δx_k = x̂_k − x_ref_k          (deviation from reference trajectory)
δu_k = −K_k · δx_k             (LQR correction)
u_k  = clip(u_ref_k + δu_k)    (total control, clipped to physical limits)
```

K_k is found by sweeping the **discrete-time Riccati equation** backwards from
the terminal time N to step 0:

```
P_N = Q_f
for k = N-1, ..., 0:
    K_k = (R + Bk^T P_{k+1} Bk)^{-1} Bk^T P_{k+1} Ak
    P_k = Q + (Ak − Bk K_k)^T P_{k+1} (Ak − Bk K_k) + K_k^T R K_k
```

where Ak = ∂f/∂x and Bk = ∂f/∂u are computed by central finite differences
along the reference trajectory.

**Note on the Q/R naming conflict:** Both the EKF and the LQR use matrices called
Q and R, but they are completely different quantities:
- EKF Q/R: process noise covariance / sensor noise covariance (units: m², m²/s²)
- LQR Q/R: state error cost / control effort cost (dimensionless weights)

**Tuning (Bryson's rule):**
```python
Q = diag([0.04, 0, 0, 0, 0])    # 1/(5 m)² on x position only
R = diag([100, 13000])           # very expensive gimbal corrections (≤ 0.5° per step)
```
Only x position is penalized in Q. Penalizing vx or vz directly creates a
vx→gimbal coupling that saturates corrections for any realistic wind error.

---

### The Debugging Story

The first four LQR tuning attempts all made landing **worse** than open-loop:

| Attempt | Q/R | Miss |
|---|---|---|
| 1 (Bryson with vx penalty) | Q non-zero on vx | +66 m |
| 2 (manual tuning) | various | +56 m |
| 3 (x-only Q, large R) | Q[0,0]=0.04 | +60 m |
| 4 (wind-compensated reference) | same | +66 m |
| **Open-loop baseline** | — | **+34 m** |

**Root cause diagnosis:** Step-level diagnostics revealed the EKF was producing
a systematically biased velocity estimate. The cause: the EKF's accelerometer
prediction used `wind_x = 0` internally, but the true rocket flew in `wind_x = 5 m/s`.

The discrepancy in drag:
```
True drag:      f(vx − 5.0)   (less deceleration, since relative speed is lower)
EKF predicted:  f(vx − 0.0)   (more deceleration than actually occurred)
```
The EKF's Kalman gain for vx from this accelerometer residual is negative
(in the model, higher vx causes more drag, so a positive drag residual implies
vx is too high). The filter therefore **decreased** its vx estimate by ~0.025 m/s
per step, accumulating a ~3.5 m/s bias by end-of-burn.

The time-varying LQR gain ramps up near end-of-burn (correct behavior: these
are the last steps with gimbal authority). Combined with the 3.5 m/s vx error,
the gimbal command spiked to **+13°** (rightward) at step ~120 — the wrong
direction, since the rocket was already going to land right of target. The extra
rightward velocity persisted through the 22 s coast, producing a +66 m miss.

**Isolating the fault:** Bypassing the EKF and feeding true state directly to
the LQR landed at **199.7 m (−0.3 m miss)**, proving the LQR algorithm and
Riccati gains were correct. The EKF was the sole cause of failure.

---

### The Wind-Augmented EKF Fix

The EKF state was extended from 5 to **6 elements** by adding `wind_x` as a
learned state:

```
State: [x, z, vx, vz, mass, wind_x]
```

**Wind dynamics model:** `wind_x_{k+1} = wind_x_k` (constant wind, small process noise).

**Why this works — the observability argument:** Wind changes the drag force at
every step. With wind_x in the state, the predicted accelerometer reading now
depends on the current wind estimate:
```
h_acc_pred = specific_force(state[:5], u, wind_x=state[5])
```
The accelerometer Jacobian H gains a new column:
```
∂h_acc / ∂wind_x ≠ 0   (drag depends on relative velocity = vx − wind_x)
```
Random sensor noise averages to zero over many steps; a consistent wind produces
a consistent same-sign residual every step. After ~20–50 steps (1–2.5 seconds
of flight), the Kalman gain drives state[5] toward the true wind.

**Initial condition:** `wind_x = 0` with P[5,5] = 25 m²/s² (5 m/s 1-sigma prior),
reflecting complete ignorance of the wind at launch.

**Result:** EKF converged to 5.29 m/s estimate (true: 5.0 m/s, error: +0.29 m/s).
Miss distance: **22.7 m** vs 34.1 m open-loop — 11.5 m improvement.

The remaining 22.7 m gap (vs. 0.3 m oracle) reflects the convergence latency:
for the first ~5 seconds of the 7-second burn, the EKF's wind estimate is still
imprecise, and early corrections are slightly wrong. Higher-rate or less-noisy
accelerometers, or a wind prior from a ground anemometer, would close this gap.

---

## Monte Carlo Robustness Analysis (Phase 5)

A single successful Phase 4 run could be lucky. The Monte Carlo proves the
improvement is structural.

**Setup:**
- N = 300 independent runs
- Per run: `wind_x ~ N(0, 4 m/s)`, `thrust_factor ~ clip(N(1, 3%), ±12%)`,
  unique sensor noise seed
- All three scenarios evaluated under the same disturbance draw
- **Same no-wind reference for all scenarios** (fair/realistic: the controller
  has no advance knowledge of the wind)

**Full results:**

| Metric | A. Simple OL | B. Optimal OL | C. Closed-loop |
|---|---|---|---|
| Mean \|miss\| | 86.5 m | 24.3 m | **18.7 m** |
| Std of miss | 81.3 m | 30.3 m | **23.2 m** |
| Median \|miss\| | 78.5 m | 21.3 m | **15.4 m** |
| 90th pct \|miss\| | 167.7 m | 45.5 m | **37.7 m** |
| Within 10 m | 7% | 23% | **30%** |
| Within 25 m | 17% | 58% | **72%** |
| Within 50 m | 33% | 91% | **96%** |

The 86.5 m mean miss for the simple open-loop (Scenario A) reflects how badly a
constant-gimbal plan performs when the wind sign is unknown — a −5.6 m/s leftward
wind pushed a rightward-aimed rocket 178 m left of target in one run.

---

## Failure Boundary (Phase 6)

**Setup:** Wind swept from 0 to 20 m/s in 2 m/s steps, 40 sensor-noise seeds per
level, nominal thrust. Only Scenarios B and C compared.

**Results:**

| Wind | B mean \|miss\| | C mean \|miss\| | Ratio C/B |
|---|---|---|---|
| 0 m/s | 0.4 m | 6.9 m | 16.9 — **C loses** |
| 2 m/s | 13.6 m | 11.3 m | 0.83 |
| 4 m/s | 27.4 m | 19.4 m | 0.71 |
| 8 m/s | 54.6 m | 40.4 m | 0.74 |
| 14 m/s | 94.4 m | 74.8 m | 0.79 |
| 20 m/s | 135.4 m | 102.7 m | 0.76 |

**The zero-wind deadband (0 m/s):** When there is no wind, the no-wind optimal
plan is already perfect — open-loop lands within 0.4 m. The closed-loop controller
still applies corrections because the EKF interprets accelerometer noise as a small
wind signal and the LQR acts on it, introducing ~7 m of unnecessary scatter.

This is a fundamental property of feedback controllers: in a zero-disturbance
environment, a controller with no deadband can only degrade performance by reacting
to noise. Real autopilots address this with explicit deadbands or minimum-wind
thresholds before engaging corrections.

**No saturation cliff found up to 20 m/s.** The ratio C/B stays flat at 0.71–0.83
across the entire 2–20 m/s range. Two reasons:
1. The EKF converges *faster* at higher winds (residuals are larger, SNR improves
   with wind magnitude), so state estimates are more accurate at 20 m/s than at 2 m/s.
2. The conservative LQR gains (R[gimbal] = 13 000) keep gimbal corrections sub-degree
   even at large wind errors, preventing saturation.

**Operational envelope:** The closed-loop system provides consistent benefit for
winds ≥ ~2 m/s. Below that threshold it is counterproductive. The upper wind limit,
if it exists, is above 20 m/s and was not found in this sweep.

---

## Connection to Prior Projects

### rocket-sim (Project 1)

rocket-sim built a 6-DOF flight dynamics model (3D, full rotational dynamics) and
showed that without any corrections, small launch-angle errors or wind gusts cause
large trajectory divergence. It established the simulation framework and the physical
intuition for how drag, thrust, and gravity interact during flight.

This project re-implements a simplified 2D version of those dynamics
(`src/dynamics.py`) — self-contained, no dependency on the prior repo — and
adds two things rocket-sim deliberately excluded: controllable thrust direction
(gimbal) and feedback correction.

### kalman-sensor-fusion (Project 2)

kalman-sensor-fusion built the estimation layer: given noisy GPS, barometer, and
accelerometer readings, an EKF recovers the vehicle's state from what the sensors
actually measure. The key lesson from that project was **observability** — not every
state can be identified from every sensor, and which sensors observe which states is
determined by the structure of the measurement Jacobian H.

That observability question returned in Phase 4 of this project. Adding `wind_x` as
a 6th EKF state is viable only because the accelerometer has a non-zero `∂h/∂wind_x`
column — wind changes drag, drag changes the specific force the accelerometer reads.
If that Jacobian column were zero (e.g., if drag depended only on altitude, not on
velocity), wind would be unobservable and the augmentation would fail.

This project extends the EKF from kalman-sensor-fusion by augmenting the state with
a latent environmental variable (wind) that is never directly measured, but is
identifiable from the physics residuals in a sensor that observes something wind
affects. The same principle applies to estimating atmospheric density, ballistic
coefficient, or actuator bias in real vehicles.

### This project (Project 3)

Closes the loop. The question this project answers is not "what is the state?" (P2)
or "what will the trajectory be if I execute this plan?" (P1), but: "given only a
noisy, delayed estimate of where I am, can I steer myself back onto the optimal plan
in real time?" The answer is yes — but only if the estimation layer is accurate
enough that corrections go in the right direction, which Phase 4's debugging arc
demonstrated is non-trivial.

---

## Code Structure

```
src/
  dynamics.py     — 2D rocket equations of motion, RK4 integrator
  simulation.py   — full-flight runner, open-loop control builder
  optimizer.py    — direct single-shooting trajectory optimizer
  estimator.py    — 6-state wind-augmented EKF, sensor simulation
  controller.py   — time-varying LQR, backward Riccati sweep

scripts/
  phase1_open_loop.py        — open-loop baseline and disturbance demo
  phase2_trajectory_opt.py   — trajectory optimization and validation
  phase3_estimation.py       — EKF-in-the-loop state estimation demo
  phase4_closed_loop.py      — full GNC loop: EKF + LQR under crosswind
  phase5_monte_carlo.py      — 300-run Monte Carlo robustness analysis
  phase6_wind_sensitivity.py — wind sweep, failure boundary characterization

tests/
  test_dynamics.py    — energy conservation, mass depletion, drag signs
  test_estimator.py   — EKF predict/update, covariance positivity
  test_controller.py  — Riccati recursion, gain sign check
  test_optimizer.py   — optimizer convergence on zero-wind baseline
```

---

## Setup and Running

```bash
python -m venv venv

# Windows
venv\Scripts\activate
# macOS / Linux
source venv/bin/activate

pip install -r requirements.txt
```

**Run all phases in order:**

```bash
python scripts/phase1_open_loop.py
python scripts/phase2_trajectory_opt.py
python scripts/phase3_estimation.py
python scripts/phase4_closed_loop.py      # ~30 s
python scripts/phase5_monte_carlo.py      # ~5 min (300 runs)
python scripts/phase6_wind_sensitivity.py # ~5 min (440 runs)
```

Plots are saved to `results/` (gitignored; created on first run).

**Run tests:**

```bash
pytest tests/ -v
```

---

## Key Equations

**Rocket equations of motion:**
```
ẋ   = vx
ż   = vz
v̇x  = (T·sin(δ) − ½ρ·Cd·A·|v_rel|·(vx−wind_x)) / m
v̇z  = (T·cos(δ) − ½ρ·Cd·A·|v_rel|·vz) / m − g
ṁ   = −T / (Isp · g)
```

**EKF covariance prediction (Joseph form):**
```
P_{k|k} = (I − KH) P_{k|k-1} (I − KH)^T + K R K^T
```
The Joseph form is used instead of the simpler `P = (I−KH)P` because it
preserves symmetry under floating-point arithmetic, preventing the covariance
from becoming non-positive-definite over long flights.

**LQR gain (finite-horizon discrete-time):**
```
K_k = (R + Bk^T P_{k+1} Bk)^{-1} · Bk^T P_{k+1} · Ak
```

**Wind observability via accelerometer Jacobian:**
```
∂(specific_force_x) / ∂wind_x
  = ∂/∂wind_x [ (T·sin(δ) + drag_x(vx−wind_x)) / m ]
  = ½ · ρ · Cd · A · (vx − wind_x) / m   ≠ 0  during powered flight
```
This non-zero entry in H is what makes wind_x identifiable from the accelerometer.

---

## Limitations

- **2D model only.** Real rockets have 6 DOF; roll, pitch, and yaw dynamics are
  not modeled. The gimbal acts directly in the vertical plane with no lag or
  actuator dynamics.
- **Constant wind model.** Wind is assumed constant in time and space. Gusts,
  wind shear, or turbulence would require a more sophisticated wind model or a
  larger wind process-noise covariance.
- **EKF convergence latency.** The wind estimate converges in ~5 seconds, most of
  the 7-second burn window. A wind anemometer on the launch pad providing a prior
  estimate would eliminate this cold-start cost.
- **No actuator saturation in the Riccati sweep.** The LQR is designed for a
  linear unconstrained system; clipping the gimbal to ±15° is a post-hoc
  approximation. At very high winds the clipping may cause the closed-loop system
  to diverge from the Riccati-optimal solution.
- **Upper wind limit not found.** The Phase 6 sweep ran to 20 m/s without finding
  a saturation cliff. Extending to 30–40 m/s would locate the true upper limit.
