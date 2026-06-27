"""
Phase 1 — Open-loop baseline.

Demonstrates why a fixed control sequence (no feedback) is fragile:
the SAME plan executed under a small disturbance produces a very different
result, and the vehicle has no way to detect or correct for this.

Two runs use IDENTICAL control sequences:
  Nominal   — no wind
  Disturbed — 5 m/s constant crosswind

The diverging trajectories motivate everything that follows:
  Phase 2  — can we compute a better plan in the first place?
  Phase 3  — can the vehicle even know where it is?
  Phase 4  — can feedback steer it back onto the plan in real time?
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

from src.dynamics import RocketParams
from src.simulation import run_simulation, make_open_loop_controls

# ── Vehicle and simulation parameters ────────────────────────────────────────

params  = RocketParams()
DT      = 0.05     # integration timestep (s) — small enough for RK4 to be accurate
T_TOTAL = 120.0    # simulation time budget (s); flight ends at landing, well before this
WIND_X  = 5.0      # crosswind for the disturbed case (m/s, constant, blowing East)

# ── Build the open-loop control sequence ─────────────────────────────────────
# Full thrust for the burn phase, zero thereafter, gimbal=0 (straight up).
# This is the "plan" — fixed before launch, never updated during flight.

controls = make_open_loop_controls(params, DT, T_TOTAL, gimbal_deg=0.0)

# ── Run both cases ────────────────────────────────────────────────────────────

print(f"Vehicle parameters:")
print(f"  Total wet mass  : {params.mass_initial:.2f} kg")
print(f"  Max thrust      : {params.T_max:.1f} N  "
      f"(T/W at liftoff = {params.T_max / (params.mass_initial * params.g):.2f})")
print(f"  Burn time       : {params.t_burn:.2f} s")
print(f"  Isp             : {params.isp:.0f} s")
print()

print("Running nominal simulation (no wind) ...")
nominal = run_simulation(params, controls, dt=DT, wind_x=0.0)

print(f"Running disturbed simulation ({WIND_X} m/s crosswind) ...")
disturbed = run_simulation(params, controls, dt=DT, wind_x=WIND_X)

# ── Print summary ─────────────────────────────────────────────────────────────

apogee_nom  = max(nominal['z'])
apogee_dist = max(disturbed['z'])

print()
print("=" * 56)
print("  NOMINAL  (no wind)")
print("=" * 56)
print(f"  Apogee altitude : {apogee_nom:.1f} m")
print(f"  Flight time     : {nominal['t'][-1]:.1f} s")
print(f"  Landing x       : {nominal['x'][-1]:.4f} m   (target: 0.0 m)")

print()
print("=" * 56)
print(f"  DISTURBED  ({WIND_X} m/s crosswind — same control sequence)")
print("=" * 56)
print(f"  Apogee altitude : {apogee_dist:.1f} m")
print(f"  Flight time     : {disturbed['t'][-1]:.1f} s")
print(f"  Landing x       : {disturbed['x'][-1]:.1f} m")
print(f"  Miss distance   : {abs(disturbed['x'][-1]):.1f} m   <<< OPEN-LOOP FAILURE")
print("=" * 56)

# ── Plots ─────────────────────────────────────────────────────────────────────

fig = plt.figure(figsize=(13, 9))
fig.suptitle(
    "Phase 1: Open-Loop Control — Nominal vs. Disturbed\n"
    f"Same fixed control sequence; disturbed case has {WIND_X} m/s constant crosswind",
    fontsize=13, fontweight='bold'
)
gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.42, wspace=0.32)

# ── Panel A: x–z trajectory ───────────────────────────────────────────────────
ax_traj = fig.add_subplot(gs[0, :])   # spans full top row

ax_traj.plot(nominal['x'],   nominal['z'],   'b-',  lw=2.0, label='Nominal (no wind)')
ax_traj.plot(disturbed['x'], disturbed['z'], 'r--', lw=2.0,
             label=f'Disturbed ({WIND_X} m/s crosswind)')

# Mark launch point (also the intended landing zone)
ax_traj.scatter([0], [0], color='black', zorder=6, s=100,
                label='Launch / intended landing (x = 0)')
# Mark actual disturbed landing
ax_traj.scatter([disturbed['x'][-1]], [0], color='red', marker='X', zorder=6, s=150,
                label=f'Actual landing  (miss = {abs(disturbed["x"][-1]):.1f} m)')

ax_traj.axhline(0, color='k', lw=0.7, ls=':')
ax_traj.set_xlabel('Horizontal position  x  (m)')
ax_traj.set_ylabel('Altitude  z  (m)')
ax_traj.set_title('A.  Flight trajectory (x–z plane)')
ax_traj.legend(loc='upper right', fontsize=9)
ax_traj.grid(True, alpha=0.35)

# ── Panel B: Altitude vs. time ────────────────────────────────────────────────
ax_alt = fig.add_subplot(gs[1, 0])

ax_alt.plot(nominal['t'],   nominal['z'],   'b-',  lw=2.0, label='Nominal')
ax_alt.plot(disturbed['t'], disturbed['z'], 'r--', lw=2.0, label='Disturbed')
ax_alt.set_xlabel('Time  (s)')
ax_alt.set_ylabel('Altitude  z  (m)')
ax_alt.set_title('B.  Altitude vs. time\n(wind barely changes vertical behaviour)')
ax_alt.legend(fontsize=9)
ax_alt.grid(True, alpha=0.35)

# ── Panel C: Horizontal drift vs. time ───────────────────────────────────────
ax_x = fig.add_subplot(gs[1, 1])

ax_x.plot(nominal['t'],   nominal['x'],   'b-',  lw=2.0, label='Nominal')
ax_x.plot(disturbed['t'], disturbed['x'], 'r--', lw=2.0, label='Disturbed')
ax_x.axhline(0, color='k', lw=0.7, ls=':')
ax_x.set_xlabel('Time  (s)')
ax_x.set_ylabel('Horizontal position  x  (m)')
ax_x.set_title('C.  Lateral drift vs. time\n(divergence = open-loop failure)')
ax_x.legend(fontsize=9)
ax_x.grid(True, alpha=0.35)

# ── Save ─────────────────────────────────────────────────────────────────────
out_dir  = os.path.join(os.path.dirname(__file__), '..', 'results')
os.makedirs(out_dir, exist_ok=True)
out_path = os.path.join(out_dir, 'phase1_open_loop.png')
plt.savefig(out_path, dpi=150, bbox_inches='tight')
print(f"\nPlot saved: {os.path.normpath(out_path)}")
plt.show()
