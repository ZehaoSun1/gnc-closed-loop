"""
Phase 4 — Closed-loop feedback control (the Control problem).

This script implements and demonstrates the FULL GNC loop:

    true dynamics → noisy sensors → EKF estimate → LQR correction
         ↑                                                 ↓
         └────────── corrected control input ──────────────┘

At every timestep:
  1. Compute a corrected control:  u = u_ref + (-K_k)(x_est - x_ref)
  2. EKF predict with that control.
  3. Advance the TRUE state with that control and the crosswind disturbance.
  4. Generate noisy sensor measurements from the new true state.
  5. EKF update with those measurements.
  6. Repeat.

CENTRAL CLAIM OF THIS PHASE:
Under the SAME 5 m/s crosswind that caused large drift in Phase 3, the
closed-loop controller (using only the EKF estimate, never the true state)
steers the vehicle back toward the reference trajectory in real time.

OUTPUT:
  results/phase4_closed_loop.png — the "proof plot" comparing three scenarios
  under the same disturbance:

    A. Simple open-loop  : Phase 1 style — constant-gimbal plan, no feedback
    B. Optimal open-loop : Phase 2 plan applied exactly, no feedback (Phase 3)
    C. Full closed-loop  : Phase 2 reference + EKF + LQR (Phase 4)
    (Reference)          : Phase 2 plan, no wind — what we're aiming for

  The x-landing miss distances tell the story at a glance.
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

from src.dynamics import RocketParams, rk4_step
from src.simulation import run_simulation, make_open_loop_controls
from src.optimizer import TrajProblem, load_or_optimize, make_initial_guess
from src.estimator import EKF, SensorParams, generate_measurements
from src.controller import LQRController


# ── Shared parameters ─────────────────────────────────────────────────────────

params   = RocketParams()
sp       = SensorParams()
dt       = 0.05         # integration timestep (s)
RNG_SEED = 42           # same seed across all three scenarios for fair comparison
WIND_X   = 5.0          # m/s crosswind (same disturbance as Phase 3)
X_TARGET = 200.0        # m lateral target (same as Phase 2)

print("=" * 65)
print("  Phase 4: Closed-Loop Feedback Control (EKF + LQR)")
print("=" * 65)


# ── Step 1: Two optimised trajectories ────────────────────────────────────────
#
#   1a. No-wind plan — used as the open-loop baselines (Scenarios A and B).
#       This is what Phase 2 produced: optimal controls for a calm day.
#
#   1b. Wind-compensated plan — used as the LQR reference (Scenario C).
#       Re-running the same optimiser with wind_x = WIND_X finds controls that
#       land at x = 200 m DESPITE the crosswind.  This is what a real mission
#       planner does when the wind forecast is available.
#
#   WHY DO WE NEED THE WIND-COMPENSATED REFERENCE FOR LQR?
#   ────────────────────────────────────────────────────────
#   The no-wind reference trajectory runs slightly BEHIND the reference x
#   position during the burn (because drag changes with wind) but overshoots
#   by 34 m at landing (coast drift).  The LQR sees negative delta_x during
#   the burn and tries to correct RIGHTWARD — the WRONG direction.
#
#   With the wind-compensated reference, the true trajectory tracks the
#   reference closely (both account for the wind).  delta_x stays near zero,
#   so the LQR applies only SMALL corrections for EKF noise, never saturating.

print("\n[1a] Phase 2 baseline (no wind) ...")
prob = TrajProblem(
    params=params, dt=dt, n_nodes=20, control_dt=2.0,
    target_x=X_TARGET, w_fuel=0.1, w_miss=1e-3, G_max=10.0, wind_x=0.0,
)
u0         = make_initial_guess(prob, initial_gimbal_deg=2.5)
opt_res    = load_or_optimize(prob, u0, "nowind")
n_per_node = prob.n_per_node
opt_ctrl_fine = np.repeat(opt_res['controls'], n_per_node, axis=0)
print(f"    No-wind plan  : x_land = {opt_res['x_landing']:.1f} m (no wind), "
      f"fuel = {opt_res['fuel_used']*1e3:.0f} g")

print(f"\n[1b] Wind-compensated optimisation (wind_x = {WIND_X} m/s) ...")
prob_wind = TrajProblem(
    params=params, dt=dt, n_nodes=20, control_dt=2.0,
    target_x=X_TARGET, w_fuel=0.1, w_miss=1e-3, G_max=10.0, wind_x=WIND_X,
)
u0_wind        = make_initial_guess(prob_wind, initial_gimbal_deg=2.5)
opt_res_wind   = load_or_optimize(prob_wind, u0_wind, "wind5")
opt_ctrl_wind_fine = np.repeat(opt_res_wind['controls'], n_per_node, axis=0)
print(f"    Wind-comp plan: x_land = {opt_res_wind['x_landing']:.1f} m "
      f"(with {WIND_X} m/s wind), fuel = {opt_res_wind['fuel_used']*1e3:.0f} g")


# ── Step 2: Reference trajectory for LQR (wind-compensated controls, with wind) ─

print(f"\n[2] Computing LQR reference trajectory "
      f"(wind-compensated controls, wind_x = {WIND_X} m/s) ...")
ref_traj = run_simulation(params, opt_ctrl_wind_fine, dt=dt, wind_x=WIND_X)
N_ref    = len(ref_traj['t']) - 1

ref_states = np.column_stack([
    ref_traj['x'], ref_traj['z'], ref_traj['vx'], ref_traj['vz'], ref_traj['mass'],
])                              # shape: (N_ref+1, 5)
ref_controls = opt_ctrl_wind_fine[:N_ref]  # shape: (N_ref, 2)

print(f"    LQR reference: x_land = {ref_traj['x'][-1]:.1f} m, "
      f"apogee = {max(ref_traj['z']):.0f} m, "
      f"flight time = {ref_traj['t'][-1]:.1f} s  ({N_ref} steps)")


# ── Step 3: Build the LQR controller ─────────────────────────────────────────

print("\n[3] Building LQR controller ...")

# Q and R matrices — design rationale:
#
#   WHAT WENT WRONG WITH EARLIER TUNINGS
#   ─────────────────────────────────────
#   Penalising vx (Q[2,2] > 0) creates a large K[gimbal, vx] gain because
#   gimbal directly and immediately changes vx (via thrust vectoring).  That
#   coupling drives K[gimbal, x] large too (since x = ∫vx dt in the linearised
#   dynamics), causing the gimbal to clip to ±15° for any x error above ~0.5 m.
#   The controller then bangbangs at maximum deflection and lands FURTHER from
#   target than open-loop.
#
#   THE FIX — only penalise x position, make control very expensive
#   ────────────────────────────────────────────────────────────────
#   Setting Q[2,2] = Q[3,3] = 0 removes the direct vx→gimbal coupling.
#   The Riccati recursion still accounts for vx when it asks "how does a gimbal
#   correction at step k change x at landing?" — it propagates that second-order
#   effect correctly.  The result is K values ~100× smaller.
#
#   Bryson sizing:
#     σ_x     = 5 m        → Q[0,0] = 1/25 = 0.04
#     Δ_thrust = 10 N      → R[0,0] = 1/100  (large: prevents engine from zeroing)
#     Δ_gimbal = 0.5°      → R[1,1] = 1/(0.5°)² = 1/0.000076 ≈ 13 000
#       (choosing a tiny max correction forces the Riccati to spread the
#        correction over many burn steps, keeping it proportional to the error)
Q_lqr = np.diag([
    0.04,  # x position   — σ_x = 5 m (the only cost that matters for landing)
    0.0,   # z altitude   — unconstrained; rocket goes where physics takes it
    0.0,   # vx           — NOT penalised directly (see note above)
    0.0,   # vz           — NOT penalised directly
    0.0,   # mass         — uncontrollable
])
R_lqr = np.diag([
    100.0,    # thrust   — very expensive: K[0,0] tiny, thrust never clips
    13000.0,  # gimbal   — Bryson Δ_gimbal = 0.5°: corrections stay sub-degree
])

controller = LQRController(
    params, ref_states, ref_controls, dt,
    Q_lqr, R_lqr,
    Q_f=Q_lqr,    # terminal cost = same as stage cost
)

# ── Gain diagnostic ──────────────────────────────────────────────────────────
# Good gains satisfy two conditions:
#   (a) K[gimbal, x] × max_expected_x_error  <  gimbal_max
#   (b) K[thrust, x] × max_expected_x_error  <<  T_max
# With max expected x_error ≈ 40 m and gimbal_max = 15° = 0.262 rad:
#   target K[gimbal, x] < 0.262/40 = 0.0065 rad/m
k_diag = 50   # step 50, well inside the burn phase
delta_x_right = np.array([10.0, 0.0, 0.0, 0.0, 0.0])
correction_diag = -controller._K[k_diag] @ delta_x_right
saturation_x = params.gimbal_max / max(abs(controller._K[k_diag][1, 0]), 1e-9)
print(f"\n  [Gain diagnostic] step {k_diag}  (t = {k_diag * dt:.1f} s, burn phase)")
print(f"    K[thrust, x] = {controller._K[k_diag][0, 0]:+.6f}  N/m")
print(f"    K[gimbal, x] = {controller._K[k_diag][1, 0]:+.6f}  rad/m")
print(f"    Saturation threshold: |x_error| > {saturation_x:.1f} m clips gimbal")
print(f"    Correction for +10 m x error:  "
      f"thrust = {correction_diag[0]:+.3f} N,  "
      f"gimbal = {np.degrees(correction_diag[1]):+.4f}°")
sign_ok = correction_diag[1] < 0
print(f"    Gimbal sign: {'OK (negative = tilts left)' if sign_ok else 'WRONG (positive = tilts further right)'}")
if saturation_x < 5.0:
    print(f"    WARNING: gain too large — saturates for errors > {saturation_x:.1f} m")
else:
    print(f"    Gain looks proportional for realistic wind errors up to {saturation_x:.0f} m")


# ── Step 4: Scenario A — simple open-loop (Phase 1 baseline) ─────────────────

print("\n[4] Scenario A: Simple open-loop (Phase 1 style, constant gimbal) ...")
# A naive fixed plan: full thrust during burn, constant gimbal = 2.5° to aim
# roughly toward the lateral target.  No optimisation, no feedback.
simple_ctrl = make_open_loop_controls(params, dt, t_total=60.0, gimbal_deg=2.5)
traj_A = run_simulation(params, simple_ctrl, dt=dt, wind_x=WIND_X)
print(f"    Landing x = {traj_A['x'][-1]:.1f} m  "
      f"(miss = {traj_A['x'][-1] - X_TARGET:+.1f} m)")


# ── Step 5: Scenario B — optimal open-loop (Phase 3 baseline) ─────────────────

print("\n[5] Scenario B: Optimal open-loop (Phase 2 controls, no feedback) ...")
# The Phase 2 optimised controls applied exactly, with the same crosswind.
# This is identical to the "True trajectory" line from Phase 3.
traj_B = run_simulation(params, opt_ctrl_fine, dt=dt, wind_x=WIND_X)
print(f"    Landing x = {traj_B['x'][-1]:.1f} m  "
      f"(miss = {traj_B['x'][-1] - X_TARGET:+.1f} m)")


# ── Step 6: Scenario C — full closed-loop (EKF + LQR) ────────────────────────

print("\n[6] Scenario C: Full closed-loop (EKF + LQR, same wind, same seed) ...")

rng        = np.random.default_rng(RNG_SEED)
state_true = np.array([0., 0., 0., 0., params.mass_initial])
ekf = EKF(
    params=params, sp=sp, dt=dt,
    # 6-element initial state: physics state + wind_x = 0 (no prior knowledge)
    initial_state=np.array([0., 0., 0., 0., params.mass_initial, 0.]),
    # 6×6 initial covariance; P[5,5] = 25 → 5 m/s 1-sigma wind uncertainty
    initial_P=np.diag([0.1, 0.1, 0.5, 0.5, 1e-4, 25.0]),
)

# Storage (pre-allocate for the length of the reference; trim at landing)
n_alloc = N_ref + 1
t_C        = np.zeros(n_alloc)
x_C        = np.zeros(n_alloc)
z_C        = np.zeros(n_alloc)
vx_C       = np.zeros(n_alloc)
vz_C       = np.zeros(n_alloc)
u_C        = np.zeros((N_ref, 2))   # applied controls, for plotting
x_est_C    = np.zeros(n_alloc)      # EKF x estimate (for comparison)
wind_est_C = np.zeros(n_alloc)      # EKF wind_x estimate (shows convergence)

# Initial state
x_C[0] = state_true[0];  z_C[0]  = state_true[1]
x_est_C[0] = ekf.state[0]

landing_step_C = N_ref   # default; updated when the rocket hits z = 0

for i in range(N_ref):

    # ── Compute LQR control from CURRENT EKF estimate ────────────────────────
    # Pass only the 5-element physics state to the controller; the LQR gain
    # matrices are 2×5 (built against [x,z,vx,vz,mass] references).
    # The wind estimate lives in ekf.state[5] but is not part of the LQR cost.
    u = controller.compute_control(i, ekf.state[:5])
    u_C[i] = u

    # ── EKF predict with the control we're about to apply ────────────────────
    # (Uses nominal dynamics model — no wind knowledge — exactly as in Phase 3)
    ekf.predict(u)

    # ── Advance TRUE state with crosswind ─────────────────────────────────────
    state_true = rk4_step(state_true, t_C[i], dt, u, params, wind_x=WIND_X)
    if state_true[4] <= params.mass_dry:
        state_true[4] = params.mass_dry

    # ── Generate noisy sensor measurements from TRUE state ────────────────────
    meas = generate_measurements(
        state_true, u, params, sp, rng,
        step=i, dt=dt, wind_x=WIND_X,
    )

    # ── EKF measurement updates ───────────────────────────────────────────────
    if 'gps'  in meas: ekf.update_gps(meas['gps'])
    if 'baro' in meas: ekf.update_baro(meas['baro'])
    ekf.update_accel(meas['accel'], u)

    # ── Record ────────────────────────────────────────────────────────────────
    t_C[i+1]        = t_C[i] + dt
    x_C[i+1]        = state_true[0]
    z_C[i+1]        = state_true[1]
    vx_C[i+1]       = state_true[2]
    vz_C[i+1]       = state_true[3]
    x_est_C[i+1]    = ekf.state[0]
    wind_est_C[i+1] = ekf.state[5]

    if i > 10 and state_true[1] <= 0.0:
        landing_step_C = i + 1
        break

sl_C = slice(0, landing_step_C + 1)
print(f"    Landing x = {x_C[landing_step_C]:.1f} m  "
      f"(miss = {x_C[landing_step_C] - X_TARGET:+.1f} m)")


# ── Step 7: Summary statistics ────────────────────────────────────────────────

print("\n" + "=" * 65)
print("  SUMMARY  —  landing position vs target (x = 200 m)")
print("=" * 65)
miss_A  = traj_A['x'][-1] - X_TARGET
miss_B  = traj_B['x'][-1] - X_TARGET
miss_C  = x_C[landing_step_C] - X_TARGET
miss_ref = ref_traj['x'][-1] - X_TARGET

print(f"  Reference (no wind, perfect): x = {ref_traj['x'][-1]:6.1f} m  "
      f"(miss = {miss_ref:+5.1f} m)")
print(f"  A. Simple open-loop         : x = {traj_A['x'][-1]:6.1f} m  "
      f"(miss = {miss_A:+6.1f} m)")
print(f"  B. Optimal open-loop        : x = {traj_B['x'][-1]:6.1f} m  "
      f"(miss = {miss_B:+6.1f} m)")
print(f"  C. Full closed-loop (EKF+LQR): x = {x_C[landing_step_C]:6.1f} m  "
      f"(miss = {miss_C:+5.1f} m)")
print()
# Wind convergence diagnostic: how well did the EKF learn the crosswind?
wind_final = wind_est_C[landing_step_C]
print(f"  EKF wind estimate at landing:  {wind_final:.2f} m/s  "
      f"(true = {WIND_X:.1f} m/s,  error = {wind_final - WIND_X:+.2f} m/s)")
print()
if abs(miss_C) < abs(miss_B):
    improvement = abs(miss_B) - abs(miss_C)
    print(f"  Closed-loop improved miss distance by {improvement:.1f} m "
          f"vs optimal-but-open-loop.")
else:
    print("  WARNING: closed-loop did NOT improve over optimal open-loop. "
          "Consider retuning Q/R.")
print("=" * 65)


# ── Step 8: Plotting ──────────────────────────────────────────────────────────

colors = {
    'ref': '#1565C0',      # dark blue
    'A':   '#BF360C',      # deep orange
    'B':   '#E53935',      # red
    'C':   '#2E7D32',      # dark green
}

fig = plt.figure(figsize=(16, 10))
fig.suptitle(
    "Phase 4: Full Closed-Loop GNC  —  EKF + LQR vs open-loop baselines\n"
    f"All scenarios: {WIND_X} m/s crosswind, target x = {X_TARGET:.0f} m",
    fontsize=12, fontweight='bold',
)
gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.48, wspace=0.35)

# ── Panel A: Trajectory (x–z plane) — the central "proof" panel ──────────────
ax_a = fig.add_subplot(gs[0, :2])

# Reference (what we aim for)
ax_a.plot(ref_traj['x'], ref_traj['z'], '--',
          color=colors['ref'], lw=1.8, alpha=0.7,
          label=f"LQR reference (wind-comp. plan, {WIND_X} m/s wind)  x_land={ref_traj['x'][-1]:.0f} m")

# Scenario A: simple open-loop
ax_a.plot(traj_A['x'], traj_A['z'], '-',
          color=colors['A'], lw=1.8,
          label=f"A. Simple open-loop  →  x={traj_A['x'][-1]:.0f} m  "
                f"(miss {miss_A:+.0f} m)")

# Scenario B: optimal open-loop (Phase 3)
ax_a.plot(traj_B['x'], traj_B['z'], '-',
          color=colors['B'], lw=2.0,
          label=f"B. Optimal open-loop  →  x={traj_B['x'][-1]:.0f} m  "
                f"(miss {miss_B:+.0f} m)")

# Scenario C: closed-loop
ax_a.plot(x_C[sl_C], z_C[sl_C], '-',
          color=colors['C'], lw=2.5,
          label=f"C. Closed-loop (EKF+LQR)  →  x={x_C[landing_step_C]:.0f} m  "
                f"(miss {miss_C:+.0f} m)")

# Target marker
ax_a.scatter([X_TARGET], [0], color='black', marker='*', s=250, zorder=6,
             label=f'Target  x = {X_TARGET:.0f} m')

ax_a.axhline(0, color='k', lw=0.6, ls=':')
ax_a.set_xlabel('Horizontal position  x  (m)')
ax_a.set_ylabel('Altitude  z  (m)')
ax_a.set_title('A.  Flight trajectories  (x–z plane)  —  "proof plot"', fontweight='bold')
ax_a.legend(fontsize=8.5, loc='upper right')
ax_a.grid(True, alpha=0.3)

# ── Panel B: Miss distance bar chart ─────────────────────────────────────────
ax_b = fig.add_subplot(gs[0, 2])

labels  = ['A.\nSimple\nopen-loop',
           'B.\nOptimal\nopen-loop',
           'C.\nClosed-loop\n(EKF+LQR)']
misses  = [miss_A, miss_B, miss_C]
bar_colors = [colors['A'], colors['B'], colors['C']]

bars = ax_b.bar(labels, [abs(m) for m in misses], color=bar_colors,
                width=0.5, edgecolor='k', linewidth=0.8)
for bar, miss in zip(bars, misses):
    ax_b.text(bar.get_x() + bar.get_width()/2,
              bar.get_height() + 1.0,
              f'{miss:+.0f} m', ha='center', va='bottom', fontsize=9, fontweight='bold')

ax_b.set_ylabel('|Miss distance|  (m)')
ax_b.set_title('B.  Miss distance from target\n(lower is better)', fontweight='bold')
ax_b.grid(True, alpha=0.3, axis='y')
ax_b.set_ylim(0, max(abs(m) for m in misses) * 1.25)

# ── Panel C: Horizontal position vs time ──────────────────────────────────────
ax_c = fig.add_subplot(gs[1, 0])

t_ref = ref_traj['t']
t_A   = traj_A['t']
t_B   = traj_B['t']
t_C_  = t_C[sl_C]

ax_c.plot(t_ref, ref_traj['x'], '--', color=colors['ref'], lw=1.5, label='Reference')
ax_c.plot(t_A,   traj_A['x'],   '-',  color=colors['A'],   lw=1.8, label='A. Simple OL')
ax_c.plot(t_B,   traj_B['x'],   '-',  color=colors['B'],   lw=1.8, label='B. Optimal OL')
ax_c.plot(t_C_,  x_C[sl_C],     '-',  color=colors['C'],   lw=2.2, label='C. Closed-loop')
ax_c.axhline(X_TARGET, color='k', ls=':', lw=1.0, label=f'Target {X_TARGET:.0f} m')

ax_c.set_xlabel('Time (s)')
ax_c.set_ylabel('x  (m)')
ax_c.set_title('C.  Horizontal position vs time')
ax_c.legend(fontsize=8, loc='upper left')
ax_c.grid(True, alpha=0.3)

# ── Panel D: Altitude vs time ─────────────────────────────────────────────────
ax_d = fig.add_subplot(gs[1, 1])

ax_d.plot(t_ref, ref_traj['z'], '--', color=colors['ref'], lw=1.5, label='Reference')
ax_d.plot(t_A,   traj_A['z'],   '-',  color=colors['A'],   lw=1.8, label='A. Simple OL')
ax_d.plot(t_B,   traj_B['z'],   '-',  color=colors['B'],   lw=1.8, label='B. Optimal OL')
ax_d.plot(t_C_,  z_C[sl_C],     '-',  color=colors['C'],   lw=2.2, label='C. Closed-loop')

ax_d.set_xlabel('Time (s)')
ax_d.set_ylabel('Altitude  z  (m)')
ax_d.set_title('D.  Altitude vs time')
ax_d.legend(fontsize=8)
ax_d.grid(True, alpha=0.3)

# ── Panel E: Wind estimate convergence ───────────────────────────────────────
ax_e = fig.add_subplot(gs[1, 2])

ax_e.plot(t_C[sl_C], wind_est_C[sl_C], '-', color=colors['C'], lw=2.0,
          label='EKF wind estimate')
ax_e.axhline(WIND_X, color='k', ls='--', lw=1.5, label=f'True wind ({WIND_X} m/s)')
ax_e.axhline(0, color='gray', lw=0.6, ls=':')

ax_e.set_xlabel('Time (s)')
ax_e.set_ylabel('wind_x  (m/s)')
ax_e.set_title('E.  EKF wind estimate vs time\n'
               '(shows how fast the filter learns the crosswind)')
ax_e.legend(fontsize=8)
ax_e.grid(True, alpha=0.3)

# ── Save ──────────────────────────────────────────────────────────────────────
out_dir  = os.path.join(os.path.dirname(__file__), '..', 'results')
os.makedirs(out_dir, exist_ok=True)
out_path = os.path.join(out_dir, 'phase4_closed_loop.png')
plt.savefig(out_path, dpi=150, bbox_inches='tight')
print(f"\nPlot saved: {os.path.normpath(out_path)}")
plt.close('all')
