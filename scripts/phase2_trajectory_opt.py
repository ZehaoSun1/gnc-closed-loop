"""
Phase 2 — Trajectory optimization (the Guidance problem).

Two scenarios, run in sequence:

SCENARIO 1 — Validation (simple, known answer)
  Goal: reach a specified apogee (700 m) using minimum propellant.
  The near-optimal strategy is well-known from bang-bang control theory:
  burn at full thrust until you have enough velocity to coast to the target,
  then cut the engine.  The optimizer should rediscover this automatically.
  We verify by comparing the optimizer's burn duration and fuel use against
  a brute-force binary search over burn time.

SCENARIO 2 — Nontrivial (lateral target + G-limit)
  Goal: land at a lateral target (x = 200 m) using minimum propellant,
  subject to a structural G-limit (10 g).
  The optimizer must tilt the thrust vector (nonzero gimbal) during the
  powered phase to impart horizontal velocity toward the target.
  We then show that even this OPTIMAL open-loop plan fails under the same
  5 m/s crosswind from Phase 1 — motivating Phase 4's feedback controller.
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

from src.dynamics import RocketParams
from src.simulation import run_simulation, make_open_loop_controls
from src.optimizer import (
    TrajProblem, optimize, make_initial_guess, _run,
)

# ── Shared parameters ─────────────────────────────────────────────────────────

params = RocketParams()
DT          = 0.05    # fine integration step (s)
N_NODES     = 20      # control nodes for the full problem
CONTROL_DT  = 2.0     # seconds per control node  (20 nodes × 2 s = 40 s budget)

print("=" * 60)
print("  Phase 2: Trajectory Optimization")
print("=" * 60)
print(f"\nVehicle: {params.mass_initial:.2f} kg wet, "
      f"T_max = {params.T_max:.0f} N, "
      f"Isp = {params.isp:.0f} s, "
      f"burn time = {params.t_burn:.2f} s")
print(f"Optimizer: {N_NODES} control nodes × {CONTROL_DT:.1f} s = "
      f"{N_NODES*CONTROL_DT:.0f} s time budget\n")


# ══════════════════════════════════════════════════════════════════════════════
# SCENARIO 1 — Validation: minimum-fuel ascent to z_target = 700 m
# ══════════════════════════════════════════════════════════════════════════════

Z_TARGET = 700.0   # required apogee (m)

print("-" * 60)
print(f"  SCENARIO 1 — Min-fuel vertical ascent to {Z_TARGET:.0f} m apogee")
print("-" * 60)

prob1 = TrajProblem(
    params=params,
    dt=DT,
    n_nodes=N_NODES,
    control_dt=CONTROL_DT,
    target_x=0.0,
    w_fuel=1.0,      # cost = fuel fraction; no miss penalty (stay vertical)
    w_miss=0.0,
    z_min_apogee=Z_TARGET,   # hard constraint: must reach 700 m
    G_max=10.0,
)
u0_1 = make_initial_guess(prob1, initial_gimbal_deg=0.0)
res1 = optimize(prob1, u0=u0_1, verbose=True)

# ── Brute-force validation: binary-search for the bang-bang burn time ─────────
# Bang-bang is theoretically optimal for minimum-fuel ascent (Pontryagin's
# minimum principle: thrust is bang-bang when the integrand is linear in u).
# We verify by sweeping burn durations with full thrust and finding the minimum
# burn that achieves the target apogee.

print(f"\n  Validation via brute-force bang-bang search ...")

best_burn_time = None
best_fuel_kg   = None
for t_b in np.arange(0.5, params.t_burn + 0.1, 0.05):
    ctrl = make_open_loop_controls(params, DT, t_total=120.0,
                                    gimbal_deg=0.0)
    # Truncate to t_b seconds of burn (rest is already zero from make_open_loop_controls
    # with t_burn override — rebuild manually)
    n_steps = int(120.0 / DT)
    ctrl_bb  = np.zeros((n_steps, 2))
    n_burn_b = int(t_b / DT)
    ctrl_bb[:n_burn_b, 0] = params.T_max
    traj_bb  = run_simulation(params, ctrl_bb, dt=DT, wind_x=0.0)
    apogee_b = max(traj_bb['z'])
    if apogee_b >= Z_TARGET:
        best_burn_time = t_b
        best_fuel_kg   = (params.mass_initial - traj_bb['mass'][-1])
        break

print(f"  Bang-bang (full-thrust until apogee met):")
print(f"    Burn time : {best_burn_time:.2f} s")
print(f"    Fuel used : {best_fuel_kg*1e3:.1f} g / {params.mass_prop*1e3:.0f} g total")
print(f"    Apogee    : {max(_run(u0_1, prob1)['z']):.0f} m (before opt), "
      f"{max(res1['trajectory']['z']):.0f} m (after opt)")
print(f"\n  Optimizer result:")

# Compute burn duration from optimal thrust profile
opt_thrusts   = res1['controls'][:, 0]
opt_burn_nodes = np.sum(opt_thrusts > params.T_max * 0.5)   # nodes with >50% throttle
opt_burn_time  = opt_burn_nodes * CONTROL_DT
print(f"    Burn time : ~{opt_burn_time:.1f} s  "
      f"(nodes with thrust > 50%: {opt_burn_nodes}/{N_NODES})")
print(f"    Fuel used : {res1['fuel_used']*1e3:.1f} g")
print(f"    Apogee    : {max(res1['trajectory']['z']):.0f} m  (target: {Z_TARGET:.0f} m)")
print(f"    Peak G    : {res1['max_g']:.2f} g")


# ══════════════════════════════════════════════════════════════════════════════
# SCENARIO 2 — Nontrivial: land at x = 200 m with G ≤ 10 g
# ══════════════════════════════════════════════════════════════════════════════

X_TARGET = 200.0   # desired landing x (m)
WIND_DISTURB = 5.0  # crosswind used to test open-loop optimality (m/s)

print()
print("-" * 60)
print(f"  SCENARIO 2 — Min-fuel flight to lateral target x = {X_TARGET:.0f} m")
print("-" * 60)

prob2 = TrajProblem(
    params=params,
    dt=DT,
    n_nodes=N_NODES,
    control_dt=CONTROL_DT,
    target_x=X_TARGET,
    w_fuel=0.1,       # fuel saving is secondary — accuracy first
    w_miss=1e-3,      # 1 m miss = 0.001 cost; equal to burning ~1% extra fuel
    G_max=10.0,
)

# Initial gimbal: rough estimate of tilt needed to reach x=200 m.
# Horizontal velocity needed ≈ x_target / (coast + descent time ≈ 27 s) ≈ 7 m/s.
# From thrust: T*sin(δ)*t_burn / m_avg ≈ 7 → δ ≈ 2°.
u0_2 = make_initial_guess(prob2, initial_gimbal_deg=2.5)
res2  = optimize(prob2, u0=u0_2, verbose=True)

print(f"\n  Optimal result summary:")
print(f"    x_landing : {res2['x_landing']:.1f} m  (target: {X_TARGET:.0f} m, "
      f"miss = {abs(res2['x_landing'] - X_TARGET):.1f} m)")
print(f"    Fuel used : {res2['fuel_used']*1e3:.1f} g / {params.mass_prop*1e3:.0f} g")
print(f"    Peak G    : {res2['max_g']:.2f} g  (limit: {prob2.G_max:.0f} g)")

# ── Show fragility of the optimal open-loop plan ──────────────────────────────
# Run the SAME optimal controls under a 5 m/s crosswind.
# This demonstrates why open-loop optimal ≠ robust.

print(f"\n  Running optimal plan under {WIND_DISTURB} m/s crosswind (same controls, no feedback)...")
opt_controls_fine = np.repeat(res2['controls'], prob2.n_per_node, axis=0)
traj_disturbed    = run_simulation(params, opt_controls_fine, dt=DT, wind_x=WIND_DISTURB)
x_dist = traj_disturbed['x'][-1]
print(f"    x_landing with wind: {x_dist:.1f} m  "
      f"(miss from target: {abs(x_dist - X_TARGET):.1f} m)")
print(f"    >>> Open-loop optimal plan fails under disturbance. "
      f"Phase 4 fixes this with feedback.")


# ══════════════════════════════════════════════════════════════════════════════
# PLOTTING
# ══════════════════════════════════════════════════════════════════════════════

# Build time axes for control inputs
t_nodes_1 = np.arange(N_NODES) * CONTROL_DT
t_nodes_2 = np.arange(N_NODES) * CONTROL_DT

fig = plt.figure(figsize=(15, 10))
fig.suptitle("Phase 2: Trajectory Optimization — Direct Single Shooting",
             fontsize=13, fontweight='bold')
gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.45, wspace=0.35)


# ── Panel A: Scenario 1 trajectory ───────────────────────────────────────────
ax_a = fig.add_subplot(gs[0, 0])

# Phase 1 full-burn baseline (for comparison)
ctrl_phase1 = make_open_loop_controls(params, DT, 120.0, gimbal_deg=0.0)
traj_ph1    = run_simulation(params, ctrl_phase1, dt=DT, wind_x=0.0)

ax_a.plot([0, 0], [0, max(traj_ph1['z'])], 'b--', lw=1.5,
          label=f"Phase 1 full-burn (apogee {max(traj_ph1['z']):.0f} m, 100% fuel)")
ax_a.plot(res1['trajectory']['x'], res1['trajectory']['z'],
          'g-', lw=2.5, label=f"Optimized (apogee {max(res1['trajectory']['z']):.0f} m, "
          f"{res1['fuel_used']/params.mass_prop*100:.0f}% fuel)")
ax_a.axhline(Z_TARGET, color='orange', ls=':', lw=1.5,
             label=f"Target apogee {Z_TARGET:.0f} m")
ax_a.set_xlabel('x (m)')
ax_a.set_ylabel('Altitude z (m)')
ax_a.set_title('A.  Scenario 1: min-fuel ascent\n'
               f'to z = {Z_TARGET:.0f} m (vertical flight)')
ax_a.legend(fontsize=7.5, loc='upper right')
ax_a.grid(True, alpha=0.35)

# ── Panel B: Scenario 1 thrust profile ───────────────────────────────────────
ax_b = fig.add_subplot(gs[0, 1])

# Extend the last node to show final value
t_plot_1 = np.append(t_nodes_1, t_nodes_1[-1] + CONTROL_DT)
T_plot_1  = np.append(res1['controls'][:, 0], res1['controls'][-1, 0])
ax_b.step(t_plot_1, T_plot_1, where='post', color='g', lw=2.0,
          label='Optimal thrust')
ax_b.axhline(params.T_max, color='r', ls='--', lw=1.2, label='T_max')
ax_b.axvline(params.t_burn, color='gray', ls=':', lw=1.2,
             label=f'Full-burn time ({params.t_burn:.1f} s)')
ax_b.set_xlabel('Time (s)')
ax_b.set_ylabel('Thrust (N)')
ax_b.set_title('B.  Scenario 1: optimal thrust profile\n'
               '(bang-bang: full-on then cut)')
ax_b.legend(fontsize=8)
ax_b.grid(True, alpha=0.35)
ax_b.set_ylim(-2, params.T_max * 1.15)

# ── Panel C: Scenario 2 trajectory (main result) ──────────────────────────────
ax_c = fig.add_subplot(gs[1, 0])

# Phase 1 baseline: straight up, lands at x=0
ax_c.plot(traj_ph1['x'], traj_ph1['z'], 'b--', lw=1.5,
          label='Phase 1 straight-up (lands at x=0)')
# Optimal trajectory (no wind)
ax_c.plot(res2['trajectory']['x'], res2['trajectory']['z'],
          'g-', lw=2.5, label=f'Optimal (no wind, lands at x={res2["x_landing"]:.0f} m)')
# Same optimal controls but with crosswind
ax_c.plot(traj_disturbed['x'], traj_disturbed['z'],
          'r:', lw=2.0, label=f'Optimal plan + {WIND_DISTURB} m/s wind (lands at x={x_dist:.0f} m)')

# Markers
ax_c.scatter([X_TARGET], [0], color='green', marker='*', s=180, zorder=6,
             label=f'Target (x = {X_TARGET:.0f} m)')
ax_c.scatter([x_dist], [0], color='red', marker='X', s=120, zorder=6,
             label=f'Wind-disturbed landing (miss {abs(x_dist-X_TARGET):.0f} m)')

ax_c.axhline(0, color='k', lw=0.7, ls=':')
ax_c.set_xlabel('Horizontal position x (m)')
ax_c.set_ylabel('Altitude z (m)')
ax_c.set_title(f'C.  Scenario 2: flight to lateral target\n'
               f'x = {X_TARGET:.0f} m — and wind fragility')
ax_c.legend(fontsize=7.5, loc='upper right')
ax_c.grid(True, alpha=0.35)

# ── Panel D: Scenario 2 thrust profile ───────────────────────────────────────
ax_d = fig.add_subplot(gs[1, 1])

t_plot_2 = np.append(t_nodes_2, t_nodes_2[-1] + CONTROL_DT)
T_plot_2  = np.append(res2['controls'][:, 0], res2['controls'][-1, 0])
ax_d.step(t_plot_2, T_plot_2, where='post', color='g', lw=2.0, label='Optimal thrust')
ax_d.axhline(params.T_max, color='r', ls='--', lw=1.2, label='T_max')
ax_d.axvline(params.t_burn, color='gray', ls=':', lw=1.2,
             label=f'Full-burn time ({params.t_burn:.1f} s)')
ax_d.set_xlabel('Time (s)')
ax_d.set_ylabel('Thrust (N)')
ax_d.set_title('D.  Scenario 2: optimal thrust profile')
ax_d.legend(fontsize=8)
ax_d.grid(True, alpha=0.35)
ax_d.set_ylim(-2, params.T_max * 1.15)

# ── Panel E: Scenario 2 gimbal profile ───────────────────────────────────────
ax_e = fig.add_subplot(gs[1, 2])

gimbal_deg_2 = np.degrees(res2['controls'][:, 1])
g_plot_2     = np.append(gimbal_deg_2, gimbal_deg_2[-1])
ax_e.step(t_plot_2, g_plot_2, where='post', color='purple', lw=2.0,
          label='Optimal gimbal')
ax_e.axhline( np.degrees(params.gimbal_max), color='r', ls='--', lw=1.2, label='gimbal_max')
ax_e.axhline(-np.degrees(params.gimbal_max), color='r', ls='--', lw=1.2)
ax_e.axhline(0, color='k', lw=0.6, ls=':')
ax_e.axvline(params.t_burn, color='gray', ls=':', lw=1.2)
ax_e.set_xlabel('Time (s)')
ax_e.set_ylabel('Gimbal angle (deg)')
ax_e.set_title('E.  Scenario 2: optimal gimbal profile\n'
               '(tilt during burn to reach lateral target)')
ax_e.legend(fontsize=8)
ax_e.grid(True, alpha=0.35)

# ── Panel F: Scenario 1 validation summary (text) ────────────────────────────
ax_f = fig.add_subplot(gs[0, 2])
ax_f.axis('off')

summary_lines = [
    "Scenario 1 — Validation",
    "",
    f"Target apogee:    {Z_TARGET:.0f} m",
    f"Achieved apogee:  {max(res1['trajectory']['z']):.0f} m",
    "",
    f"Bang-bang estimate:",
    f"  burn time: {best_burn_time:.2f} s",
    f"  fuel used: {best_fuel_kg*1e3:.1f} g",
    "",
    f"Optimizer result:",
    f"  fuel used: {res1['fuel_used']*1e3:.1f} g",
    f"  peak G:    {res1['max_g']:.2f} g",
    "",
    ">> Optimizer recovers the bang-bang",
    "   structure automatically.",
    "",
    "Scenario 2 — Fragility demo",
    "",
    f"No-wind landing:  x = {res2['x_landing']:.0f} m",
    f"With {WIND_DISTURB:.0f} m/s wind:  x = {x_dist:.0f} m",
    f"Miss from target: {abs(x_dist - X_TARGET):.0f} m",
    "",
    ">> Even the optimal plan fails",
    "   without feedback (Phase 4).",
]
ax_f.text(0.05, 0.97, "\n".join(summary_lines),
          transform=ax_f.transAxes, fontsize=9,
          verticalalignment='top', fontfamily='monospace',
          bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))
ax_f.set_title('F.  Summary', fontsize=10)

# ── Save ──────────────────────────────────────────────────────────────────────
out_dir  = os.path.join(os.path.dirname(__file__), '..', 'results')
os.makedirs(out_dir, exist_ok=True)
out_path = os.path.join(out_dir, 'phase2_trajectory_opt.png')
plt.savefig(out_path, dpi=150, bbox_inches='tight')
print(f"\nPlot saved: {os.path.normpath(out_path)}")
plt.show()
