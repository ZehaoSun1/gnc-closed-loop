# Phase 4 Debugging Log

## What's been tried and what happened

| Run | Q/R config | Reference | Landing | Miss |
|-----|-----------|-----------|---------|------|
| Attempt 1 (Bryson) | Q=diag(1/5², 1/5², 1/3², 1/3², 0), R=diag(1/40², 1/0.26²) | No-wind Phase 2 | 266 m | +66 m |
| Attempt 2 | Q=diag(1.0, 0.1, 1.0, 0.1, 0), R=diag(5, 0.5) | No-wind Phase 2 | 256 m | +56 m |
| Attempt 3 | Q=diag(0.04, 0, 0, 0, 0), R=diag(100, 13000) — K[d,x]=0.0017, sat threshold 146 m | No-wind Phase 2 | 260 m | +60 m |
| Attempt 4 | Same Q/R as Attempt 3 | Wind-compensated reference | 266 m | +66 m |
| Open-loop baseline (B) | — | — | 234 m | +34 m |

Every attempt has made things **worse** than open-loop, not better.

---

## Root cause

It is **not** a tuning or gain-magnitude problem. Step-level diagnostics from Attempt 3
revealed three compounding issues:

### 1. The burn trajectory runs left of the no-wind reference

During the burn (steps 0–139), the true rocket is **behind** the no-wind reference in x
(x\_true < x\_ref). The 5 m/s wind changes the drag profile (relative velocity determines
drag direction and magnitude), so the burn-phase trajectory is not simply a shifted copy of
the no-wind trajectory. However, the wind drift during the 15 s **coast** creates a +34 m
overshoot at landing. The sign of the position error flips between burn and coast:
burn → x\_true < x\_ref, landing → x\_true > x\_ref + 34 m.

### 2. The EKF systematically underestimates vx

The accelerometer update (`update_accel`) compares:

- **Measured** specific-force: computed from true state with `wind_x = 5.0 m/s`
- **Predicted** specific-force: computed from EKF state with `wind_x = 0.0` (no wind)

The residual is positive in x (true drag is less decelerating than EKF predicts, because
relative velocity is smaller with wind). The EKF's Kalman gain for vx from this accel
residual is negative (in the EKF model, higher vx causes more drag, so positive accel
residual implies vx must be lower). The EKF therefore **decreases** its vx estimate each
step, accumulating a bias of roughly 3–4 m/s by the end of the burn.

### 3. Large gain at burn/coast transition amplifies the vx error into a large spike

The time-varying Riccati gain K ramps up near the end of the burn — correct LQR behavior,
because these are the last timesteps where the gimbal has any authority. Combined with a
vx error of ~3.5 m/s, the gimbal command spikes to **+13°** (rightward) at step ~120 (end
of burn). This is the wrong direction: the rocket is already going to land right of target,
and the LQR pushes it further right.

After the spike, the extra rightward velocity persists through the 22 s coast,
producing a +66 m landing error — nearly double the open-loop miss.

The wind-compensated reference (Attempt 4) does not fix this because the vx
underestimation mechanism operates identically regardless of which reference is used.

---

## Confirmed next experiment

**Bypass the EKF for the LQR input.** Change one line in the closed-loop loop:

```python
# Change:
u = controller.compute_control(i, ekf.state)

# To:
u = controller.compute_control(i, state_true)
```

Keep everything else identical — same Q/R, wind-compensated reference, same wind, same
seed. If this lands near 200 m it **proves** the LQR algorithm and Riccati gains are
correct, and the EKF is the sole cause of failure. If it still overshoots badly, the
problem is in the LQR formulation itself.

---

## Likely fix (once the experiment above confirms EKF is the cause)

Augment the EKF state with a wind estimate: state = [x, z, vx, vz, mass, wind\_x].

- Wind dynamics: `wind_x_{k+1} = wind_x_k` (constant, with small process noise)
- Accelerometer and dynamics Jacobians extended to include `∂/∂wind_x` column
- EKF predicts and updates using `wind_x = state[5]` instead of hardcoded 0

With an accurate wind estimate, the EKF's predicted specific-force matches the measured
value, eliminating the vx bias. The LQR corrections then stay small and correctly directed.

**Caveat**: the wind signal in the accelerometer is weak (~0.025 m/s² for 5 m/s wind vs.
0.5 m/s² sensor noise, SNR ≈ 0.05). Wind convergence may take 5–10 s of flight — barely
within the 7 s burn window. A fallback is to use GPS position residuals over successive
1 Hz updates to infer the lateral drift rate and back-calculate the wind.
