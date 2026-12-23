"""
Phase 3 — State estimation in the loop (the Navigation problem).

The vehicle executes the Phase 2 optimal plan OPEN-LOOP (no feedback).
Its only "knowledge" of where it is during flight comes from the EKF —
not from the true state.  We compare three things:

  REFERENCE  : the Phase 2 optimal plan, perfectly executed (no wind, no noise)
  TRUE       : what actually happens (5 m/s crosswind, true physics)
  ESTIMATED  : what the EKF thinks is happening (noisy sensors, wind unknown)

Three divergences appear:
  True  vs Reference  →  effect of the wind disturbance on the actual flight
  Est.  vs True       →  estimation error from sensor noise + unmodeled wind
  Est.  vs Reference  →  total error the Phase 4 feedback controller must correct

Key insight of Phase 3:
  The EKF gives us good real-time knowledge of where we ARE (or close to it).
  But knowing your position doesn't help if you're flying open-loop — there's
  no mechanism to ACT on that knowledge.  Phase 4 closes this loop.
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

from src.dynamics import RocketParams, rk4_step
from src.simulation import run_simulation
from src.optimizer import TrajProblem, load_or_optimize, make_initial_guess
from src.estimator import EKF, SensorParams, generate_measurements

# ── Parameters ────────────────────────────────────────────────────────────────

params = RocketParams()
sp     = SensorParams()
dt     = 0.05
RNG_SEED   = 42
WIND_X     = 5.0      # m/s crosswind — same disturbance as Phase 1 & 2
X_TARGET   = 200.0    # lateral target — same as Phase 2 nontrivial scenario

print("=" * 60)
print("  Phase 3: State Estimation in the Loop")
print("=" * 60)

# ── Step 1: Recover Phase 2 optimal controls ──────────────────────────────────
# Re-run the same optimization from Phase 2 (lateral target, x=200 m).
print("\n  Re-optimizing Phase 2 lateral target plan ...")
prob = TrajProblem(
    params=params, dt=dt, n_nodes=20, control_dt=2.0,
    target_x=X_TARGET, w_fuel=0.1, w_miss=1e-3, G_max=10.0,
)
u0      = make_initial_guess(prob, initial_gimbal_deg=2.5)
opt_res = load_or_optimize(prob, u0, "nowind")

# Expand to fine timesteps for the simulation loop
n_per_node      = prob.n_per_node
opt_ctrl_coarse = opt_res['controls']            # (20, 2)
opt_ctrl_fine   = np.repeat(opt_ctrl_coarse, n_per_node, axis=0)   # (N_fine, 2)

print(f"  Optimal plan: x_land = {opt_res['x_landing']:.1f} m (no-wind), "
      f"fuel = {opt_res['fuel_used']*1e3:.0f} g")

# ── Step 2: Compute the REFERENCE trajectory ──────────────────────────────────
# Perfectly executed optimal plan, no wind, no noise — what Phase 2 promised.
ref_traj = run_simulation(params, opt_ctrl_fine, dt=dt, wind_x=0.0)
print(f"  Reference   : x_land = {ref_traj['x'][-1]:.1f} m, "
      f"apogee = {max(ref_traj['z']):.0f} m")

# ── Step 3: Simulate the TRUE trajectory + EKF in parallel ───────────────────
# True dynamics include the crosswind; EKF doesn't know about it.

rng    = np.random.default_rng(RNG_SEED)
n_ctrl = len(opt_ctrl_fine)

# Storage arrays
t_hist      = np.zeros(n_ctrl + 1)
true_x      = np.zeros(n_ctrl + 1)
true_z      = np.zeros(n_ctrl + 1)
true_vx     = np.zeros(n_ctrl + 1)
true_vz     = np.zeros(n_ctrl + 1)
est_x       = np.zeros(n_ctrl + 1)
est_z       = np.zeros(n_ctrl + 1)
est_vx      = np.zeros(n_ctrl + 1)
est_vz      = np.zeros(n_ctrl + 1)
std_x       = np.zeros(n_ctrl + 1)
std_z       = np.zeros(n_ctrl + 1)

# Initialize true state and EKF
true_state = np.array([0., 0., 0., 0., params.mass_initial])
ekf = EKF(
    params=params,
    sp=sp,
    dt=dt,
    # The EKF now carries wind as a 6th state (Phase 4 fix). Phase 3 shows the
    # filter BEFORE that fix, so the wind state is frozen at zero here.
    initial_state=np.array([0., 0., 0., 0., params.mass_initial, 0.]),
    initial_P=np.diag([0.1, 0.1, 0.5, 0.5, 1e-4, 0.0]),
)
ekf.Q[5, 5] = 0.0

# Record initial state
true_x[0]  = true_state[0];  true_z[0]  = true_state[1]
true_vx[0] = true_state[2];  true_vz[0] = true_state[3]
est_x[0]   = ekf.state[0];   est_z[0]   = ekf.state[1]
est_vx[0]  = ekf.state[2];   est_vz[0]  = ekf.state[3]
std_x[0]   = ekf.std[0];     std_z[0]   = ekf.std[1]

landing_step = n_ctrl   # default; updated when rocket hits ground

print(f"\n  Running EKF simulation (wind = {WIND_X} m/s, seed = {RNG_SEED}) ...")

for i, ctrl in enumerate(opt_ctrl_fine):
    # ── EKF prediction ────────────────────────────────────────────────────────
    # EKF uses its nominal dynamics model (wind_x=0) even though the true
    # vehicle is flying in wind.  The wind error grows until sensors correct it.
    ekf.predict(ctrl)

    # ── True state advances (with crosswind) ──────────────────────────────────
    true_state = rk4_step(true_state, t_hist[i], dt, ctrl, params, wind_x=WIND_X)
    if true_state[4] <= params.mass_dry:
        true_state[4] = params.mass_dry

    # ── Generate noisy sensor measurements from the new true state ────────────
    meas = generate_measurements(
        true_state, ctrl, params, sp, rng,
        step=i, dt=dt, wind_x=WIND_X,   # measurements come from TRUE physics
    )

    # ── EKF measurement updates ───────────────────────────────────────────────
    # Each sensor that fires this step provides a correction.
    # GPS fires every 20 steps (1 Hz); barometer every 2 steps (10 Hz);
    # accelerometer fires every step (20 Hz).
    if 'gps'  in meas: ekf.update_gps(meas['gps'])
    if 'baro' in meas: ekf.update_baro(meas['baro'])
    ekf.update_accel(meas['accel'], ctrl)

    # ── Record ────────────────────────────────────────────────────────────────
    t_hist[i+1]  = t_hist[i] + dt
    true_x[i+1]  = true_state[0];  true_z[i+1]  = true_state[1]
    true_vx[i+1] = true_state[2];  true_vz[i+1] = true_state[3]
    est_x[i+1]   = ekf.state[0];   est_z[i+1]   = ekf.state[1]
    est_vx[i+1]  = ekf.state[2];   est_vz[i+1]  = ekf.state[3]
    std_x[i+1]   = ekf.std[0];     std_z[i+1]   = ekf.std[1]

    if i > 10 and true_state[1] <= 0.0:
        landing_step = i + 1
        break

# ── Summary statistics ────────────────────────────────────────────────────────
sl = slice(0, landing_step + 1)
t_fl   = t_hist[sl]
n_land = landing_step

# Position error at landing
x_err_at_landing  = true_x[n_land]  - ref_traj['x'][-1]    # true vs plan
x_est_err_landing = est_x[n_land]   - true_x[n_land]       # estimate vs true
rms_x_err  = np.sqrt(np.mean((true_x[sl] - ref_traj['x'][:len(t_fl)])**2))
rms_est_err = np.sqrt(np.mean((est_x[sl] - true_x[sl])**2))

print(f"\n  Results at landing (t = {t_fl[-1]:.1f} s):")
print(f"    Reference x         : {ref_traj['x'][-1]:.1f} m  (Phase 2 target: {X_TARGET:.0f} m)")
print(f"    True x              : {true_x[n_land]:.1f} m  (wind-disturbed)")
print(f"    Estimated x (EKF)   : {est_x[n_land]:.1f} m  (filter estimate)")
print(f"    True  vs Reference  : {x_err_at_landing:+.1f} m  (wind drift, open-loop failure)")
print(f"    Est.  vs True       : {x_est_err_landing:+.1f} m  (EKF estimation error)")
print(f"    Est.  vs Reference  : {est_x[n_land] - ref_traj['x'][-1]:+.1f} m  (total, Phase 4 must correct)")
print(f"    RMS position error  : {rms_x_err:.2f} m  (plan vs truth, over flight)")
print(f"    RMS estimation error: {rms_est_err:.2f} m  (EKF vs truth, over flight)")


# ── Plotting ──────────────────────────────────────────────────────────────────

# Trim reference trajectory to same length as the flight
ref_x_trim = ref_traj['x'][:len(t_fl)]
ref_z_trim = ref_traj['z'][:len(t_fl)]

fig = plt.figure(figsize=(15, 10))
fig.suptitle("Phase 3: State Estimation in the Loop\n"
             "Reference plan (optimal, no wind) vs True trajectory (5 m/s wind) "
             "vs EKF estimate",
             fontsize=12, fontweight='bold')
gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.45, wspace=0.35)

colors = {'ref': '#2196F3', 'true': '#E53935', 'est': '#43A047'}

# ── Panel A: Trajectory (x–z plane) ──────────────────────────────────────────
ax_a = fig.add_subplot(gs[0, :2])   # wide top-left

ax_a.plot(ref_x_trim, ref_z_trim, '-',  color=colors['ref'],  lw=2.0,
          label='Reference (Phase 2 plan, no wind)')
ax_a.plot(true_x[sl], true_z[sl], '-',  color=colors['true'], lw=2.0,
          label=f'True trajectory ({WIND_X} m/s crosswind)')
ax_a.plot(est_x[sl],  est_z[sl],  '--', color=colors['est'],  lw=1.8,
          label='EKF estimate (from noisy sensors)')

ax_a.scatter([X_TARGET], [0], color='black', marker='*', s=200, zorder=6,
             label=f'Target  x = {X_TARGET:.0f} m')
ax_a.scatter([true_x[n_land]], [0], color=colors['true'], marker='X', s=120, zorder=6,
             label=f'True landing  x = {true_x[n_land]:.0f} m')
ax_a.axhline(0, color='k', lw=0.6, ls=':')
ax_a.set_xlabel('Horizontal position  x  (m)')
ax_a.set_ylabel('Altitude  z  (m)')
ax_a.set_title('A.  Flight trajectory (x–z)')
ax_a.legend(fontsize=8, loc='upper right')
ax_a.grid(True, alpha=0.35)

# ── Panel B: Horizontal position vs time ──────────────────────────────────────
ax_b = fig.add_subplot(gs[0, 2])

ax_b.plot(t_fl, ref_x_trim,  '-',  color=colors['ref'],  lw=2.0, label='Reference')
ax_b.plot(t_fl, true_x[sl],  '-',  color=colors['true'], lw=2.0, label='True')
ax_b.plot(t_fl, est_x[sl],   '--', color=colors['est'],  lw=1.8, label='EKF estimate')
# 2-sigma uncertainty band on EKF estimate
ax_b.fill_between(t_fl,
                   est_x[sl] - 2*std_x[sl],
                   est_x[sl] + 2*std_x[sl],
                   alpha=0.2, color=colors['est'], label='EKF ±2σ')
ax_b.axhline(X_TARGET, color='k', ls=':', lw=1.0, label=f'Target {X_TARGET:.0f} m')
ax_b.set_xlabel('Time (s)')
ax_b.set_ylabel('x  (m)')
ax_b.set_title('B.  Horizontal position vs time')
ax_b.legend(fontsize=8)
ax_b.grid(True, alpha=0.35)

# ── Panel C: Altitude vs time ─────────────────────────────────────────────────
ax_c = fig.add_subplot(gs[1, 0])

ax_c.plot(t_fl, ref_z_trim,  '-',  color=colors['ref'],  lw=2.0, label='Reference')
ax_c.plot(t_fl, true_z[sl],  '-',  color=colors['true'], lw=2.0, label='True')
ax_c.plot(t_fl, est_z[sl],   '--', color=colors['est'],  lw=1.8, label='EKF estimate')
ax_c.fill_between(t_fl,
                   est_z[sl] - 2*std_z[sl],
                   est_z[sl] + 2*std_z[sl],
                   alpha=0.2, color=colors['est'])
ax_c.set_xlabel('Time (s)')
ax_c.set_ylabel('Altitude  z  (m)')
ax_c.set_title('C.  Altitude vs time')
ax_c.legend(fontsize=8)
ax_c.grid(True, alpha=0.35)

# ── Panel D: x estimation error (EKF vs true) over time ──────────────────────
ax_d = fig.add_subplot(gs[1, 1])

est_err_x = est_x[sl] - true_x[sl]
ax_d.plot(t_fl, est_err_x, '-', color=colors['est'], lw=1.8,
          label='EKF x error (est − true)')
ax_d.fill_between(t_fl, -2*std_x[sl], 2*std_x[sl],
                   alpha=0.25, color=colors['est'], label='EKF ±2σ predicted')
ax_d.axhline(0, color='k', lw=0.7, ls=':')
ax_d.set_xlabel('Time (s)')
ax_d.set_ylabel('x error  (m)')
ax_d.set_title('D.  EKF estimation error in x\n(true − estimate; ±2σ band is filter\'s own uncertainty)')
ax_d.legend(fontsize=8)
ax_d.grid(True, alpha=0.35)

# ── Panel E: Divergence breakdown at landing ──────────────────────────────────
ax_e = fig.add_subplot(gs[1, 2])
ax_e.axis('off')

summary = [
    "THREE-WAY DIVERGENCE AT LANDING",
    "─" * 36,
    "",
    f"Reference x  : {ref_traj['x'][-1]:+7.1f} m  (Phase 2 plan)",
    f"True x       : {true_x[n_land]:+7.1f} m  (5 m/s wind)",
    f"EKF est. x   : {est_x[n_land]:+7.1f} m  (noisy sensors)",
    "",
    "Divergences:",
    f"  True vs Ref  : {x_err_at_landing:+.1f} m   ← wind drift",
    f"  Est  vs True : {x_est_err_landing:+.1f} m  ← sensor noise",
    f"  Est  vs Ref  : {est_x[n_land]-ref_traj['x'][-1]:+.1f} m  ← total",
    "",
    f"RMS plan error : {rms_x_err:.1f} m  (over flight)",
    f"RMS filter err : {rms_est_err:.1f} m  (over flight)",
    "",
    "─" * 36,
    "What Phase 3 shows:",
    " • EKF tracks truth reasonably well",
    "   (small est vs true gap)",
    " • But plan vs truth diverges badly",
    "   (large true vs ref gap)",
    " • No feedback → no correction",
    "",
    "What Phase 4 adds:",
    " • Use EKF estimate to detect",
    "   deviation from plan in real time",
    " • Apply corrective control inputs",
    " • Close the loop: estimate → act",
]
ax_e.text(0.03, 0.97, "\n".join(summary),
          transform=ax_e.transAxes, fontsize=8.5,
          verticalalignment='top', fontfamily='monospace',
          bbox=dict(boxstyle='round', facecolor='#FFF9C4', alpha=0.9))
ax_e.set_title('E.  Summary', fontsize=10)

# ── Save ─────────────────────────────────────────────────────────────────────
out_dir  = os.path.join(os.path.dirname(__file__), '..', 'results')
os.makedirs(out_dir, exist_ok=True)
out_path = os.path.join(out_dir, 'phase3_estimation.png')
plt.savefig(out_path, dpi=150, bbox_inches='tight')
print(f"\nPlot saved: {os.path.normpath(out_path)}")
plt.show()
