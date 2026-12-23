"""
Phase 5 — Monte Carlo robustness analysis.

MOTIVATION
──────────
Phase 4 showed the wind-learning filter cutting the closed-loop miss from 66 m
to 23 m for ONE specific 5 m/s crosswind run.  That could be luck.  Monte Carlo
proves the improvement is *statistically real*: run 300 independent draws from
the disturbance distribution; if the closed-loop system wins on most draws,
the improvement is structural, not coincidental.

WHAT IS RANDOMISED EACH RUN
─────────────────────────────
  wind_x       ~ N(0, σ_wind)         m/s   crosswind (zero-mean: no bias)
  thrust_factor~ clip(N(1, σ_T), ...)       motor thrust ±3% from rated
  sensor_seed  = run index                   unique sensor noise per run

Each run evaluates THREE scenarios under THE SAME disturbances, so the
comparison is fair:

  A. Simple open-loop   : constant 2.5° gimbal, no optimisation, no feedback
  B. Optimal open-loop  : Phase 2 (no-wind) controls applied exactly, no feedback
  C. Full closed-loop   : same no-wind plan as reference + wind-augmented EKF + LQR

All three use the SAME pre-computed no-wind plan (Option 1: fair/realistic).
The closed-loop controller has NO advance knowledge of the wind — it learns
it from the accelerometer during flight.

WHY THE NO-WIND REFERENCE FOR THE LQR?
────────────────────────────────────────
In real life the wind is unknown before launch.  Using the no-wind reference
as the LQR baseline is honest: the controller must correct an unknown, randomly
drawn wind purely through its in-flight estimate.  This is harder than giving
the LQR a wind-compensated reference (which would require knowing the wind
ahead of time), but it is what a real system must do.

OUTPUT
──────
  results/phase5_monte_carlo.png — four-panel summary:
    A. KDE of signed miss distance (all three scenarios)
    B. CDF of |miss distance|
    C. Scatter of miss vs. wind_x
    D. Bar chart: mean |miss| ± std, with success rates
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import dataclasses
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import gaussian_kde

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

N_MC         = 300           # number of Monte Carlo runs
WIND_STD     = 4.0           # m/s — 1-sigma crosswind; 95% of runs within ±8 m/s
THRUST_STD   = 0.03          # fractional — 3% motor-to-motor thrust variation
THRUST_CLIP  = 0.12          # clip thrust factor to [1-clip, 1+clip] = [0.88, 1.12]

# Success threshold — a "precision landing" is within this distance of target
SUCCESS_THRESHOLDS = [10.0, 25.0, 50.0]   # metres

# LQR cost matrices (same as Phase 4)
Q_lqr = np.diag([0.04, 0.0, 0.0, 0.0, 0.0])
R_lqr = np.diag([100.0, 13000.0])

print("=" * 65)
print("  Phase 5: Monte Carlo Robustness Analysis")
print(f"  N = {N_MC} runs  |  wind ~ N(0, {WIND_STD} m/s)  |  "
      f"thrust ±{THRUST_STD*100:.0f}%")
print("=" * 65)


# ── Step 1: Pre-compute plans and controller (once, before the MC loop) ───────
#
# The LQR controller is expensive to build (Riccati sweep over 578 steps).
# The reference trajectory and gain matrices are constant across all MC runs
# because we use the no-wind plan as the LQR reference for ALL runs.

print("\n[1] Computing no-wind optimal plan ...")
prob = TrajProblem(
    params=params, dt=dt, n_nodes=20, control_dt=2.0,
    target_x=X_TARGET, w_fuel=0.1, w_miss=1e-3, G_max=10.0, wind_x=0.0,
)
u0 = make_initial_guess(prob, initial_gimbal_deg=2.5)
opt_res = load_or_optimize(prob, u0, "nowind")
opt_ctrl_fine = np.repeat(opt_res['controls'], prob.n_per_node, axis=0)
print(f"    No-wind plan: x_land = {opt_res['x_landing']:.1f} m (no wind), "
      f"fuel = {opt_res['fuel_used']*1e3:.0f} g")

# Simple plan (Scenario A): fixed 2.5° gimbal, same as Phase 4
simple_ctrl = make_open_loop_controls(params, dt, t_total=60.0, gimbal_deg=2.5)

# Reference trajectory for the LQR: no-wind plan flown in no-wind conditions
print("\n[2] Building reference trajectory and LQR controller ...")
ref_traj = run_simulation(params, opt_ctrl_fine, dt=dt, wind_x=0.0)
N_ref    = len(ref_traj['t']) - 1
ref_states   = np.column_stack([
    ref_traj['x'], ref_traj['z'], ref_traj['vx'], ref_traj['vz'], ref_traj['mass'],
])
ref_controls = opt_ctrl_fine[:N_ref]

controller = LQRController(
    params, ref_states, ref_controls, dt,
    Q_lqr, R_lqr, Q_f=Q_lqr,
)
print(f"    Reference: {N_ref} steps, x_land = {ref_traj['x'][-1]:.1f} m, "
      f"apogee = {max(ref_traj['z']):.0f} m")


# ── Helper: scale controls to simulate motor thrust variation ─────────────────

def scale_thrust(controls: np.ndarray, factor: float) -> np.ndarray:
    """
    Return a copy of controls with the thrust column scaled by factor.

    Models motor batch variation: the engine is rated at T_max but produces
    factor × T_max due to manufacturing tolerance.  The controller still
    commands T_max (it doesn't know about the variation) — so this is a real
    unmodelled disturbance.
    """
    c = controls.copy()
    c[:, 0] *= factor
    return c


# ── Helper: run one open-loop scenario ───────────────────────────────────────

def run_open_loop_miss(controls: np.ndarray,
                       true_params: RocketParams,
                       wind_x: float) -> float:
    """
    Simulate one open-loop run and return signed miss distance (m).

    Positive miss = landed right (east) of target.
    """
    traj = run_simulation(true_params, controls, dt=dt, wind_x=wind_x)
    return traj['x'][-1] - X_TARGET


# ── Helper: run one closed-loop scenario ─────────────────────────────────────

def run_closed_loop_miss(true_params: RocketParams,
                         thrust_factor: float,
                         wind_x: float,
                         seed: int) -> float:
    """
    Simulate one closed-loop run (EKF + LQR) and return signed miss distance.

    The EKF uses NOMINAL params (no knowledge of thrust variation or wind).
    True dynamics uses true_params and applies thrust_factor to the commanded
    thrust, so there is a real plant-model mismatch the EKF must absorb.
    """
    rng        = np.random.default_rng(seed)
    state_true = np.array([0., 0., 0., 0., params.mass_initial])
    ekf = EKF(
        params=params, sp=sp, dt=dt,
        initial_state=np.array([0., 0., 0., 0., params.mass_initial, 0.]),
        initial_P=np.diag([0.1, 0.1, 0.5, 0.5, 1e-4, 25.0]),
    )

    landing_x    = None
    t_now        = 0.0

    for i in range(N_ref):
        # LQR control from 5-element EKF physics estimate
        u = controller.compute_control(i, ekf.state[:5])

        # EKF predict with COMMANDED control (nominal model, no wind knowledge)
        ekf.predict(u)

        # True dynamics: engine applies thrust_factor; wind pushes the rocket
        u_true = np.array([u[0] * thrust_factor, u[1]])
        state_true = rk4_step(state_true, t_now, dt, u_true, true_params, wind_x=wind_x)
        if state_true[4] <= true_params.mass_dry:
            state_true[4] = true_params.mass_dry

        # Sensor measurements from TRUE state (accelerometer sees true thrust + wind)
        meas = generate_measurements(
            state_true, u_true, params, sp, rng,
            step=i, dt=dt, wind_x=wind_x,
        )

        # EKF update with COMMANDED control (EKF doesn't know about thrust variation)
        if 'gps'  in meas: ekf.update_gps(meas['gps'])
        if 'baro' in meas: ekf.update_baro(meas['baro'])
        ekf.update_accel(meas['accel'], u)

        t_now += dt

        if i > 10 and state_true[1] <= 0.0:
            landing_x = state_true[0]
            break

    if landing_x is None:
        landing_x = state_true[0]   # flight ended at N_ref steps without z≤0

    return landing_x - X_TARGET


# ── Step 2: Monte Carlo loop ──────────────────────────────────────────────────

print(f"\n[3] Running {N_MC} Monte Carlo simulations ...")
print("    (each run: scenario A + B + C under the same wind and thrust draw)")
print()

rng_mc = np.random.default_rng(0)   # master RNG for disturbance draws

winds          = rng_mc.normal(0.0, WIND_STD, N_MC)
thrust_factors = np.clip(rng_mc.normal(1.0, THRUST_STD, N_MC),
                         1.0 - THRUST_CLIP, 1.0 + THRUST_CLIP)

miss_A = np.zeros(N_MC)
miss_B = np.zeros(N_MC)
miss_C = np.zeros(N_MC)

for run in range(N_MC):
    wind   = winds[run]
    tfac   = thrust_factors[run]
    seed   = 1000 + run    # unique sensor seed per run, independent of wind draw

    # Create true rocket params with the drawn thrust variation
    true_params = dataclasses.replace(params, T_max=params.T_max * tfac)

    # ── Scenario A: simple open-loop (constant 2.5° gimbal) ──────────────────
    miss_A[run] = run_open_loop_miss(scale_thrust(simple_ctrl, tfac), true_params, wind)

    # ── Scenario B: optimal open-loop (Phase 2 no-wind plan, no feedback) ────
    miss_B[run] = run_open_loop_miss(scale_thrust(opt_ctrl_fine, tfac), true_params, wind)

    # ── Scenario C: full closed-loop (wind-augmented EKF + LQR) ──────────────
    miss_C[run] = run_closed_loop_miss(true_params, tfac, wind, seed)

    if (run + 1) % 50 == 0 or run == N_MC - 1:
        print(f"    Run {run+1:3d}/{N_MC}  |  "
              f"wind={wind:+5.1f} m/s, thrust={tfac:.3f}  |  "
              f"miss: A={miss_A[run]:+6.1f}  B={miss_B[run]:+6.1f}  C={miss_C[run]:+6.1f}  m")


# ── Step 3: Summary statistics ────────────────────────────────────────────────

def stats(miss: np.ndarray, label: str) -> dict:
    """Compute and print summary statistics for a miss-distance array."""
    absmiss = np.abs(miss)
    d = {
        'mean_signed': np.mean(miss),
        'mean_abs':    np.mean(absmiss),
        'std':         np.std(miss),
        'p50':         np.percentile(absmiss, 50),
        'p90':         np.percentile(absmiss, 90),
        'p95':         np.percentile(absmiss, 95),
    }
    d['success'] = {t: np.mean(absmiss <= t) * 100 for t in SUCCESS_THRESHOLDS}
    print(f"\n  {label}:")
    print(f"    Mean miss (signed):  {d['mean_signed']:+6.1f} m")
    print(f"    Mean |miss|:         {d['mean_abs']:5.1f} m")
    print(f"    Std of miss:         {d['std']:5.1f} m")
    print(f"    Median |miss|:       {d['p50']:5.1f} m   (50th pct)")
    print(f"    90th pct |miss|:     {d['p90']:5.1f} m")
    print(f"    95th pct |miss|:     {d['p95']:5.1f} m")
    for t, pct in d['success'].items():
        print(f"    Within {t:4.0f} m:         {pct:4.1f}%")
    return d

print("\n" + "=" * 65)
print("  MONTE CARLO RESULTS  —  N =", N_MC)
print("=" * 65)
sA = stats(miss_A, "A. Simple open-loop")
sB = stats(miss_B, "B. Optimal open-loop (Phase 2, no feedback)")
sC = stats(miss_C, "C. Full closed-loop (wind-augmented EKF + LQR)")

print("\n" + "-" * 65)
print("  IMPROVEMENT  (B -> C, same baseline disturbances)")
print(f"    Mean |miss| reduction: {sB['mean_abs'] - sC['mean_abs']:+.1f} m  "
      f"({(1 - sC['mean_abs']/sB['mean_abs'])*100:.0f}% relative)")
print(f"    90th pct reduction:    {sB['p90'] - sC['p90']:+.1f} m")
print(f"    Within {SUCCESS_THRESHOLDS[1]:.0f} m improvement: "
      f"{sC['success'][SUCCESS_THRESHOLDS[1]] - sB['success'][SUCCESS_THRESHOLDS[1]]:+.1f} pp")
print("=" * 65)


# ── Step 4: Plotting ──────────────────────────────────────────────────────────

colors = {
    'A': '#BF360C',    # deep orange
    'B': '#E53935',    # red
    'C': '#2E7D32',    # dark green
}
labels = {
    'A': f"A. Simple open-loop\n(mean |miss|={sA['mean_abs']:.1f} m)",
    'B': f"B. Optimal open-loop\n(mean |miss|={sB['mean_abs']:.1f} m)",
    'C': f"C. Closed-loop (EKF+LQR)\n(mean |miss|={sC['mean_abs']:.1f} m)",
}

fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle(
    f"Phase 5: Monte Carlo Robustness  —  N={N_MC} runs\n"
    f"wind ~ N(0, {WIND_STD} m/s),  thrust ±{THRUST_STD*100:.0f}%,  target x = {X_TARGET:.0f} m",
    fontsize=12, fontweight='bold',
)

# ── Panel A: KDE of signed miss distance ─────────────────────────────────────
ax = axes[0, 0]
x_grid = np.linspace(min(miss_A.min(), miss_B.min(), miss_C.min()) - 5,
                     max(miss_A.max(), miss_B.max(), miss_C.max()) + 5, 400)

for key, miss in [('A', miss_A), ('B', miss_B), ('C', miss_C)]:
    kde = gaussian_kde(miss, bw_method='scott')
    ax.fill_between(x_grid, kde(x_grid), alpha=0.25, color=colors[key])
    ax.plot(x_grid, kde(x_grid), color=colors[key], lw=2.0, label=labels[key])

ax.axvline(0, color='k', lw=1.5, ls='--', label='Target (miss = 0)')
ax.set_xlabel('Signed miss distance  (m)  [+ = right of target]')
ax.set_ylabel('Probability density')
ax.set_title('A.  Distribution of miss distance\n(tighter = more robust)', fontweight='bold')
ax.legend(fontsize=8, loc='upper right')
ax.grid(True, alpha=0.3)

# ── Panel B: CDF of |miss distance| ─────────────────────────────────────────
ax = axes[0, 1]
for key, miss in [('A', miss_A), ('B', miss_B), ('C', miss_C)]:
    absmiss_sorted = np.sort(np.abs(miss))
    cdf = np.arange(1, N_MC + 1) / N_MC
    ax.plot(absmiss_sorted, cdf, color=colors[key], lw=2.0, label=labels[key])

for t in SUCCESS_THRESHOLDS:
    ax.axvline(t, color='gray', lw=0.8, ls=':', alpha=0.7)
    ax.text(t + 0.5, 0.05, f'{t:.0f} m', fontsize=7, color='gray', rotation=90)

ax.set_xlabel('|Miss distance|  (m)')
ax.set_ylabel('Cumulative fraction of runs')
ax.set_title('B.  CDF of |miss distance|\n(higher = better; C should dominate)', fontweight='bold')
ax.legend(fontsize=8, loc='lower right')
ax.grid(True, alpha=0.3)
ax.set_xlim(left=0)
ax.set_ylim(0, 1.02)

# ── Panel C: Miss vs wind_x scatter ──────────────────────────────────────────
ax = axes[1, 0]
alpha = 0.45
ms    = 18
ax.scatter(winds, miss_A, c=colors['A'], s=ms, alpha=alpha, label='A. Simple OL')
ax.scatter(winds, miss_B, c=colors['B'], s=ms, alpha=alpha, label='B. Optimal OL')
ax.scatter(winds, miss_C, c=colors['C'], s=ms, alpha=alpha, label='C. Closed-loop')

# Trend lines (linear regression per scenario)
for key, miss in [('A', miss_A), ('B', miss_B), ('C', miss_C)]:
    m_coef = np.polyfit(winds, miss, 1)
    x_line = np.linspace(winds.min(), winds.max(), 50)
    ax.plot(x_line, np.polyval(m_coef, x_line), color=colors[key], lw=1.8, ls='--')

ax.axhline(0, color='k', lw=1.0, ls='--')
ax.axvline(0, color='gray', lw=0.6, ls=':')
ax.set_xlabel('Wind speed  wind_x  (m/s)')
ax.set_ylabel('Signed miss distance  (m)')
ax.set_title('C.  Miss distance vs wind\n(slope = wind sensitivity; closed-loop should be flatter)',
             fontweight='bold')
ax.legend(fontsize=8)
ax.grid(True, alpha=0.3)

# ── Panel D: Summary bar chart ────────────────────────────────────────────────
ax = axes[1, 1]
scenario_labels = ['A. Simple\nopen-loop', 'B. Optimal\nopen-loop', 'C. Closed-loop\n(EKF+LQR)']
mean_abs  = [sA['mean_abs'],  sB['mean_abs'],  sC['mean_abs']]
std_vals  = [sA['std'],       sB['std'],        sC['std']]
p90_vals  = [sA['p90'],       sB['p90'],        sC['p90']]
bar_colors = [colors['A'], colors['B'], colors['C']]

x_pos = np.arange(3)
width = 0.3

bars_mean = ax.bar(x_pos - width/2, mean_abs, width, label='Mean |miss|',
                   color=bar_colors, alpha=0.85, edgecolor='k', linewidth=0.8)
bars_p90  = ax.bar(x_pos + width/2, p90_vals,  width, label='90th pct |miss|',
                   color=bar_colors, alpha=0.45, edgecolor='k', linewidth=0.8,
                   hatch='//')

# Error bars on mean bars showing ±1 std
ax.errorbar(x_pos - width/2, mean_abs, yerr=std_vals,
            fmt='none', ecolor='k', capsize=4, lw=1.5)

for bar, val in zip(bars_mean, mean_abs):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
            f'{val:.1f}', ha='center', va='bottom', fontsize=8, fontweight='bold')
for bar, val in zip(bars_p90, p90_vals):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
            f'{val:.1f}', ha='center', va='bottom', fontsize=8)

ax.set_xticks(x_pos)
ax.set_xticklabels(scenario_labels, fontsize=9)
ax.set_ylabel('|Miss distance|  (m)')
ax.set_title('D.  Summary statistics\n(solid = mean±std, hatched = 90th pct)', fontweight='bold')
ax.legend(fontsize=8)
ax.grid(True, alpha=0.3, axis='y')
ax.set_ylim(0, max(p90_vals) * 1.2)

plt.tight_layout()

out_dir  = os.path.join(os.path.dirname(__file__), '..', 'results')
os.makedirs(out_dir, exist_ok=True)
out_path = os.path.join(out_dir, 'phase5_monte_carlo.png')
plt.savefig(out_path, dpi=150, bbox_inches='tight')
plt.close('all')
print(f"\nPlot saved: {os.path.normpath(out_path)}")
