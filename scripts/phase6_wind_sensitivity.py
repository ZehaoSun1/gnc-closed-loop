"""
Phase 6 — Wind sensitivity analysis: failure-boundary characterization.

SCOPE (intentionally tight)
────────────────────────────
Sweep wind speed from 0 to 20 m/s in 2 m/s steps.  At each wind level run
N_PER_LEVEL simulations with different sensor-noise seeds to get a mean and
spread.  Wind magnitude is the ONLY thing varied — thrust is nominal, initial
conditions are perfect.

Two scenarios per run (same wind, same seed):
  B. Optimal open-loop  : no-wind Phase 2 controls applied exactly, no feedback
  C. Full closed-loop   : same no-wind plan as reference + wind-augmented EKF+LQR

The same LQR controller built in Phase 4/5 is reused here — it was built once
against the no-wind reference and is used unchanged.

WHAT WE ARE LOOKING FOR
─────────────────────────
  1. At what wind speed does C stop meaningfully outperforming B?
     (the "advantage crossover point")
  2. At what wind speed does C's miss distance grow sharply?
     (the "saturation cliff" where gimbal limits are hit every step)
  3. Any sign flip in the mean miss (C correcting in the wrong direction)

These define the controller's operational envelope: useful roughly below the
crossover point, unreliable above.

OUTPUT
──────
  results/phase6_wind_sensitivity.png — three panels:
    A. Mean |miss| vs wind speed with ±1σ band (B and C)
    B. Improvement ratio C/B vs wind speed (drops to 1 = no benefit)
    C. Signed mean miss vs wind speed (detects over/under-correction)
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from src.dynamics import RocketParams, rk4_step
from src.simulation import run_simulation, make_open_loop_controls
from src.optimizer import TrajProblem, load_or_optimize, make_initial_guess
from src.estimator import EKF, SensorParams, generate_measurements
from src.controller import LQRController


# ── Configuration ─────────────────────────────────────────────────────────────

params   = RocketParams()
sp       = SensorParams()
dt       = 0.05
X_TARGET = 200.0

WIND_LEVELS  = np.arange(0, 22, 2, dtype=float)   # 0, 2, 4, ..., 20 m/s
N_PER_LEVEL  = 40                                  # seeds per wind level

Q_lqr = np.diag([0.04, 0.0, 0.0, 0.0, 0.0])
R_lqr = np.diag([100.0, 13000.0])

print("=" * 65)
print("  Phase 6: Wind Sensitivity / Failure Boundary")
print(f"  Wind: {WIND_LEVELS[0]:.0f}–{WIND_LEVELS[-1]:.0f} m/s in "
      f"{WIND_LEVELS[1]-WIND_LEVELS[0]:.0f} m/s steps  |  "
      f"{N_PER_LEVEL} seeds/level")
print("=" * 65)


# ── Pre-compute plan and controller (once) ────────────────────────────────────

print("\n[1] Computing no-wind optimal plan ...")
prob = TrajProblem(
    params=params, dt=dt, n_nodes=20, control_dt=2.0,
    target_x=X_TARGET, w_fuel=0.1, w_miss=1e-3, G_max=10.0, wind_x=0.0,
)
u0 = make_initial_guess(prob, initial_gimbal_deg=2.5)
opt_res = load_or_optimize(prob, u0, "nowind")
opt_ctrl_fine = np.repeat(opt_res['controls'], prob.n_per_node, axis=0)
print(f"    No-wind plan: x_land = {opt_res['x_landing']:.1f} m")

print("\n[2] Building LQR controller (no-wind reference) ...")
ref_traj = run_simulation(params, opt_ctrl_fine, dt=dt, wind_x=0.0)
N_ref    = len(ref_traj['t']) - 1
ref_states   = np.column_stack([
    ref_traj['x'], ref_traj['z'], ref_traj['vx'], ref_traj['vz'], ref_traj['mass'],
])
ref_controls = opt_ctrl_fine[:N_ref]
controller   = LQRController(params, ref_states, ref_controls, dt,
                             Q_lqr, R_lqr, Q_f=Q_lqr)
print(f"    Reference: {N_ref} steps, apogee = {max(ref_traj['z']):.0f} m")


# ── Helper: run one open-loop and one closed-loop at the same (wind, seed) ────

def run_open_loop_miss(wind_x: float) -> float:
    traj = run_simulation(params, opt_ctrl_fine, dt=dt, wind_x=wind_x)
    return traj['x'][-1] - X_TARGET


def run_closed_loop_miss(wind_x: float, seed: int) -> float:
    rng        = np.random.default_rng(seed)
    state_true = np.array([0., 0., 0., 0., params.mass_initial])
    ekf = EKF(
        params=params, sp=sp, dt=dt,
        initial_state=np.array([0., 0., 0., 0., params.mass_initial, 0.]),
        initial_P=np.diag([0.1, 0.1, 0.5, 0.5, 1e-4, 25.0]),
    )

    t_now     = 0.0
    landing_x = None

    for i in range(N_ref):
        u = controller.compute_control(i, ekf.state[:5])
        ekf.predict(u)

        state_true = rk4_step(state_true, t_now, dt, u, params, wind_x=wind_x)
        if state_true[4] <= params.mass_dry:
            state_true[4] = params.mass_dry

        meas = generate_measurements(
            state_true, u, params, sp, rng, step=i, dt=dt, wind_x=wind_x,
        )
        if 'gps'  in meas: ekf.update_gps(meas['gps'])
        if 'baro' in meas: ekf.update_baro(meas['baro'])
        ekf.update_accel(meas['accel'], u)

        t_now += dt

        if i > 10 and state_true[1] <= 0.0:
            landing_x = state_true[0]
            break

    if landing_x is None:
        landing_x = state_true[0]

    return landing_x - X_TARGET


# ── Sweep ─────────────────────────────────────────────────────────────────────

print(f"\n[3] Sweeping wind from {WIND_LEVELS[0]:.0f} to {WIND_LEVELS[-1]:.0f} m/s ...")
print()

n_levels = len(WIND_LEVELS)
miss_B_all = np.zeros((n_levels, N_PER_LEVEL))
miss_C_all = np.zeros((n_levels, N_PER_LEVEL))

for li, wind in enumerate(WIND_LEVELS):
    for seed in range(N_PER_LEVEL):
        # Open-loop doesn't use sensor noise, so seed only affects closed-loop.
        # Re-use same seed index for pairing: each pair (B[i], C[i]) shares wind.
        miss_B_all[li, seed] = run_open_loop_miss(wind)
        miss_C_all[li, seed] = run_closed_loop_miss(wind, seed=2000 + li * N_PER_LEVEL + seed)

    mean_b = np.mean(np.abs(miss_B_all[li]))
    mean_c = np.mean(np.abs(miss_C_all[li]))
    ratio  = mean_c / mean_b if mean_b > 0 else 1.0
    print(f"  wind = {wind:4.0f} m/s  |  "
          f"B mean|miss| = {mean_b:5.1f} m  |  "
          f"C mean|miss| = {mean_c:5.1f} m  |  "
          f"ratio C/B = {ratio:.2f}")


# ── Statistics ─────────────────────────────────────────────────────────────────

mean_abs_B  = np.mean(np.abs(miss_B_all), axis=1)
mean_abs_C  = np.mean(np.abs(miss_C_all), axis=1)
std_B       = np.std(miss_B_all, axis=1)
std_C       = np.std(miss_C_all, axis=1)
mean_sign_B = np.mean(miss_B_all, axis=1)
mean_sign_C = np.mean(miss_C_all, axis=1)
ratio_C_B   = mean_abs_C / np.maximum(mean_abs_B, 0.1)

# Failure boundary: first wind level where ratio >= 0.90 (C is <10% better than B)
crossover_idx = np.argmax(ratio_C_B >= 0.90)
if ratio_C_B[crossover_idx] < 0.90:
    crossover_wind = None   # never reaches 0.90 in the tested range
else:
    crossover_wind = WIND_LEVELS[crossover_idx]

print("\n" + "=" * 65)
print("  FAILURE BOUNDARY SUMMARY")
print("=" * 65)
print(f"  Ratio C/B at each wind level:")
for wind, r in zip(WIND_LEVELS, ratio_C_B):
    marker = " <-- crossover" if crossover_wind is not None and wind == crossover_wind else ""
    print(f"    {wind:4.0f} m/s  ->  {r:.3f}{marker}")
if crossover_wind is not None:
    print(f"\n  Crossover at ~{crossover_wind:.0f} m/s: "
          f"closed-loop advantage drops below 10%.")
else:
    print("\n  Closed-loop maintains >10% advantage throughout 0-20 m/s range.")

# Gimbal saturation indicator: at high wind, the LQR correction demand may
# clip at gimbal_max = 15 deg every step.  We detect this post-hoc from the
# large and rapid growth in miss_C_all std at high winds.
print(f"\n  Std of miss_C at 0 m/s:  {std_C[0]:.1f} m  (mostly sensor noise)")
print(f"  Std of miss_C at 20 m/s: {std_C[-1]:.1f} m")
if std_C[-1] > 3 * std_C[0]:
    print("  => Large std growth: corrections likely saturating or diverging.")
else:
    print("  => Std growth modest: controller remains proportional at 20 m/s.")
print("=" * 65)


# ── Plot ──────────────────────────────────────────────────────────────────────

colors = {'B': '#E53935', 'C': '#2E7D32'}

fig, axes = plt.subplots(1, 3, figsize=(15, 5))
fig.suptitle(
    "Phase 6: Wind Sensitivity — Closed-Loop Failure Boundary\n"
    f"({N_PER_LEVEL} sensor-noise seeds per wind level, nominal thrust)",
    fontsize=12, fontweight='bold',
)

# ── Panel A: Mean |miss| with ±1σ band ───────────────────────────────────────
ax = axes[0]
for key, m, s in [('B', mean_abs_B, std_B), ('C', mean_abs_C, std_C)]:
    label = (f"B. Optimal open-loop" if key == 'B'
             else f"C. Closed-loop (EKF+LQR)")
    ax.plot(WIND_LEVELS, m, 'o-', color=colors[key], lw=2.0, ms=5, label=label)
    ax.fill_between(WIND_LEVELS, m - s, m + s, alpha=0.18, color=colors[key])

if crossover_wind is not None:
    ax.axvline(crossover_wind, color='k', ls=':', lw=1.5,
               label=f'Crossover ~{crossover_wind:.0f} m/s')

ax.set_xlabel('Wind speed  (m/s)')
ax.set_ylabel('Mean |miss distance|  (m)')
ax.set_title('A.  Miss distance vs wind speed\n(shaded = ±1σ across seeds)')
ax.legend(fontsize=9)
ax.grid(True, alpha=0.3)
ax.set_xlim(-0.5, WIND_LEVELS[-1] + 0.5)
ax.set_ylim(bottom=0)

# ── Panel B: Improvement ratio C/B ───────────────────────────────────────────
ax = axes[1]
ax.plot(WIND_LEVELS, ratio_C_B, 'o-', color='#1565C0', lw=2.0, ms=5,
        label='C/B ratio (mean |miss|)')
ax.axhline(1.0, color='k', ls='--', lw=1.0, label='Ratio = 1 (no benefit)')
ax.axhline(0.9, color='gray', ls=':', lw=1.0, label='Ratio = 0.9 (10% better)')

if crossover_wind is not None:
    ax.axvline(crossover_wind, color='k', ls=':', lw=1.5,
               label=f'Crossover ~{crossover_wind:.0f} m/s')

ax.set_xlabel('Wind speed  (m/s)')
ax.set_ylabel('Mean |miss_C| / Mean |miss_B|')
ax.set_title('B.  Improvement ratio (C/B)\n(<1 = closed-loop wins; <0.9 = meaningful)')
ax.legend(fontsize=9)
ax.grid(True, alpha=0.3)
ax.set_xlim(-0.5, WIND_LEVELS[-1] + 0.5)
ax.set_ylim(0, max(ratio_C_B.max() * 1.1, 1.2))

# ── Panel C: Signed mean miss (detects systematic over/under-correction) ──────
ax = axes[2]
ax.plot(WIND_LEVELS, mean_sign_B, 'o-', color=colors['B'], lw=2.0, ms=5,
        label='B. Optimal open-loop')
ax.plot(WIND_LEVELS, mean_sign_C, 'o-', color=colors['C'], lw=2.0, ms=5,
        label='C. Closed-loop (EKF+LQR)')
ax.axhline(0, color='k', lw=1.0, ls='--')
ax.fill_between(WIND_LEVELS, mean_sign_B, mean_sign_C, alpha=0.15, color='purple',
                label='LQR correction region')

ax.set_xlabel('Wind speed  (m/s)')
ax.set_ylabel('Mean signed miss  (m)  [+ = right of target]')
ax.set_title('C.  Signed mean miss\n(shows direction of systematic error)')
ax.legend(fontsize=9)
ax.grid(True, alpha=0.3)
ax.set_xlim(-0.5, WIND_LEVELS[-1] + 0.5)

plt.tight_layout()

out_dir  = os.path.join(os.path.dirname(__file__), '..', 'results')
os.makedirs(out_dir, exist_ok=True)
out_path = os.path.join(out_dir, 'phase6_wind_sensitivity.png')
plt.savefig(out_path, dpi=150, bbox_inches='tight')
plt.close('all')
print(f"\nPlot saved: {os.path.normpath(out_path)}")
