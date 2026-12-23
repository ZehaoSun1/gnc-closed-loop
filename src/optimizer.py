"""
Trajectory optimizer — direct single shooting.

WHAT IS TRAJECTORY OPTIMIZATION?
══════════════════════════════════
Given a vehicle model, a starting state, and a goal, find the sequence of
control inputs that achieves the goal as efficiently as possible while
respecting physical limits. This is called the "Guidance" problem in GNC.

DIRECT SINGLE SHOOTING (the method we use here)
═════════════════════════════════════════════════
Step 1 — Parameterize the controls.
  Divide the flight into N equal time intervals of length control_dt.
  Within each interval the control is held constant (zero-order hold).
  The optimization variable is the flat vector:
      u = [T_0, δ_0, T_1, δ_1, …, T_{N-1}, δ_{N-1}]  ∈ ℝ^{2N}
  where T_i is thrust (N) and δ_i is gimbal angle (rad) at node i.

Step 2 — "Shoot" the trajectory forward.
  Given any u, we call run_simulation() and integrate the dynamics from the
  known initial state.  The final state (and any intermediate states) depend
  on u in a well-defined but nonlinear way.

Step 3 — Evaluate the cost.
  A scalar cost J(u) grades how good the trajectory is.  The optimizer's
  job is to minimize J.

Step 4 — Gradient descent via SLSQP.
  scipy's SLSQP (Sequential Least Squares Programming) iterates:
    - Estimate ∂J/∂u via finite differences (perturb each u_i slightly)
    - Solve a quadratic sub-problem to decide the next u
    - Repeat until convergence (ΔJ < tolerance)

WHY "DIRECT"?
  We optimize directly over the control inputs u (the "primal" variables).
  The trajectory is computed implicitly by simulation inside the cost function.
  An "indirect" method instead derives optimality conditions analytically
  (Pontryagin's minimum principle), yielding a coupled two-point boundary-value
  problem.  Indirect methods can be more efficient when they work, but require
  problem-specific analytic derivations and are notoriously hard to initialize.
  Direct methods are more general, more robust, and much easier to implement.

COST FUNCTION (this project uses a weighted sum)
  J(u) = w_fuel × (propellant burned / propellant available)   [0 → 1]
       + w_miss × (x_landing − x_target)²                     [m²]

  The weights convert heterogeneous quantities (dimensionless fuel fraction
  and squared meters) into a common scalar.  Setting w_miss >> w_fuel makes
  the optimizer prioritize accuracy over efficiency.

CONSTRAINTS
  Box constraints (control limits, handled via scipy `bounds`):
      0  ≤  T_i  ≤  T_max          — can't pull negative thrust or exceed engine
      −δ_max  ≤  δ_i  ≤  +δ_max   — gimbal angle physically bounded by actuator

  Inequality constraint (structural G-limit, via scipy `constraints`):
      max_t { |a_structural(t)| / g }  ≤  G_max
  where a_structural = total non-gravitational acceleration (thrust + aero).
  This prevents the optimizer from producing solutions that would break the
  airframe.  Gravity is excluded because it acts on every atom equally and
  produces no internal stress.
"""

import os
import numpy as np
from scipy.optimize import minimize
from dataclasses import dataclass
from typing import Optional

from .dynamics import RocketParams
from .simulation import run_simulation


# ── Problem specification ─────────────────────────────────────────────────────

@dataclass
class TrajProblem:
    """
    Complete specification of one trajectory optimization problem.

    Separating the problem description from the algorithm makes it easy
    to swap in different cost weights, targets, or constraints without
    touching the optimizer code.
    """
    params:       RocketParams
    dt:           float          # Fine integration timestep (s)
    n_nodes:      int            # Number of control nodes N
    control_dt:   float          # Duration of each control interval (s)
    target_x:     float          # Desired landing horizontal position (m)
    w_fuel:       float = 0.1    # Cost weight on fuel fraction (dimensionless)
    w_miss:       float = 1e-3   # Cost weight on (x_landing − target_x)²  (m⁻²)
    z_min_apogee: float = 0.0    # Required minimum apogee (m); 0 = no requirement
    G_max:        float = 10.0   # Maximum structural G-load (× g)
    wind_x:       float = 0.0    # Horizontal wind during optimization (m/s)

    @property
    def n_per_node(self) -> int:
        """Number of fine integration steps per control node."""
        ratio = self.control_dt / self.dt
        assert abs(ratio - round(ratio)) < 1e-9, \
            f"control_dt {self.control_dt} s is not an exact multiple of dt {self.dt} s"
        return int(round(ratio))

    @property
    def n_vars(self) -> int:
        """Total scalar optimization variables: 2 per node (thrust + gimbal)."""
        return 2 * self.n_nodes


# ── Core helpers ──────────────────────────────────────────────────────────────

def _expand_controls(controls_coarse: np.ndarray, n_per_node: int) -> np.ndarray:
    """
    Convert (N, 2) coarse control array to fine integration timesteps.

    Zero-order hold: each node value is held constant for n_per_node steps.
    This is the simplest piecewise interpolation; higher-order holds (linear,
    cubic) are possible but add implementation complexity for modest gain.
    """
    return np.repeat(controls_coarse, n_per_node, axis=0)


def _run(u_flat: np.ndarray, problem: TrajProblem) -> dict:
    """Simulate the full trajectory for a flat control vector u."""
    controls_coarse = u_flat.reshape(problem.n_nodes, 2)
    controls_fine   = _expand_controls(controls_coarse, problem.n_per_node)
    return run_simulation(problem.params, controls_fine,
                          dt=problem.dt, wind_x=problem.wind_x)


# ── Cost function ─────────────────────────────────────────────────────────────

def cost(u_flat: np.ndarray, problem: TrajProblem) -> float:
    """
    Scalar cost function J(u).

    J = w_fuel × fuel_fraction + w_miss × (x_landing − x_target)²

    fuel_fraction ∈ [0, 1]: fraction of available propellant consumed.
    x_landing: horizontal position when the rocket returns to z = 0.

    The weight ratio w_miss / w_fuel determines the trade-off between accuracy
    and efficiency.  With w_miss ≫ w_fuel the optimizer treats landing accuracy
    as the primary goal and fuel savings as secondary.
    """
    traj = _run(u_flat, problem)
    p    = problem.params

    # Fraction of total propellant burned (0 = none burned, 1 = all burned)
    fuel_frac = (p.mass_initial - traj['mass'][-1]) / p.mass_prop

    # Signed horizontal miss at landing (positive = overshot target)
    x_miss = traj['x'][-1] - problem.target_x

    return problem.w_fuel * fuel_frac + problem.w_miss * x_miss**2


# ── Constraints ───────────────────────────────────────────────────────────────

def apogee_constraint(u_flat: np.ndarray, problem: TrajProblem) -> float:
    """
    Returns max(z) − z_min_apogee.
    SLSQP requires this to be ≥ 0, i.e., the rocket must reach z_min_apogee.
    """
    traj = _run(u_flat, problem)
    return float(np.max(traj['z'])) - problem.z_min_apogee


def g_load_constraint(u_flat: np.ndarray, problem: TrajProblem) -> float:
    """
    Returns G_max − max_structural_G.
    SLSQP requires this to be ≥ 0, enforcing the structural load limit.

    Structural G = |a_structural| / g  where
        a_structural = [dvx/dt, dvz/dt + g]
    (We add g back to dvz/dt because gravity is "free" — it acts uniformly on
    every part of the vehicle and generates no internal stress.  Only thrust
    and aerodynamic forces stress the airframe.)
    """
    traj = _run(u_flat, problem)

    # Finite-difference acceleration from velocity history
    dt_arr    = np.diff(traj['t'])
    ax        = np.diff(traj['vx']) / dt_arr
    az_total  = np.diff(traj['vz']) / dt_arr
    az_struct = az_total + problem.params.g   # remove gravitational contribution

    a_struct_mag = np.sqrt(ax**2 + az_struct**2)
    max_g        = float(np.max(a_struct_mag)) / problem.params.g
    return problem.G_max - max_g


# ── Initial guess ─────────────────────────────────────────────────────────────

def make_initial_guess(problem: TrajProblem,
                       initial_gimbal_deg: float = 0.0) -> np.ndarray:
    """
    Build a physically motivated starting point for the optimizer.

    Uses full thrust during the burn phase and zero thereafter, with a fixed
    gimbal angle.  A good initial guess places the optimizer in the correct
    basin of attraction and dramatically reduces the number of iterations needed.

    For a lateral target, initial_gimbal_deg should point roughly toward the
    target — a small positive value (1–5°) is usually enough.
    """
    u0 = np.zeros(problem.n_vars)
    n_burn_nodes = max(1, int(problem.params.t_burn / problem.control_dt))

    # Controls are interleaved: [T_0, δ_0, T_1, δ_1, ...]
    # Even indices (0, 2, 4, ...) → thrust; odd indices (1, 3, 5, ...) → gimbal
    u0[0::2][:n_burn_nodes] = problem.params.T_max          # full thrust during burn
    u0[1::2][:n_burn_nodes] = np.radians(initial_gimbal_deg) # initial tilt
    return u0


# ── Main optimizer entry point ────────────────────────────────────────────────

def optimize(problem: TrajProblem,
             u0: Optional[np.ndarray] = None,
             verbose: bool = True) -> dict:
    """
    Find the optimal control sequence via SLSQP.

    SLSQP (Sequential Least Squares Programming) is a gradient-based method
    that handles both bound constraints and nonlinear inequality/equality
    constraints simultaneously.  At each major iteration it:
      1. Estimates ∂J/∂u_i via forward finite differences: [J(u+εe_i)−J(u)] / ε
      2. Solves a quadratic program (QP) that locally approximates the problem
      3. Takes a step in the QP solution direction (with a line search)
    Convergence is declared when the change in J across an iteration is < ftol.

    Parameters
    ----------
    problem  : TrajProblem — complete problem specification
    u0       : flat initial guess (n_vars,); generated automatically if None
    verbose  : print progress and results

    Returns
    -------
    dict:
      'controls'    : (n_nodes, 2) optimal [thrust (N), gimbal (rad)] per node
      'trajectory'  : full simulation result dict for the optimal u
      'opt_result'  : raw scipy OptimizeResult
      'x_landing'   : landing horizontal position of optimal trajectory (m)
      'fuel_used'   : propellant consumed (kg)
      'max_g'       : peak structural G-load experienced (dimensionless × g)
    """
    p = problem.params

    if u0 is None:
        u0 = make_initial_guess(problem)

    # ── Box bounds ────────────────────────────────────────────────────────────
    # Enforce control limits directly; SLSQP handles these more efficiently
    # than encoding them as nonlinear constraints.
    bounds = []
    for _ in range(problem.n_nodes):
        bounds.append((0.0,        p.T_max))          # thrust ∈ [0, T_max]
        bounds.append((-p.gimbal_max, p.gimbal_max))  # gimbal ∈ [−δ_max, +δ_max]

    # ── Nonlinear inequality constraints ──────────────────────────────────────
    constraints = [
        {'type': 'ineq', 'fun': g_load_constraint, 'args': (problem,)},
    ]
    if problem.z_min_apogee > 0.0:
        constraints.append(
            {'type': 'ineq', 'fun': apogee_constraint, 'args': (problem,)}
        )

    # ── Print initial state ───────────────────────────────────────────────────
    if verbose:
        init_traj = _run(u0, problem)
        init_fuel  = (p.mass_initial - init_traj['mass'][-1]) * 1e3  # g
        print(f"  Initial guess : x_land = {init_traj['x'][-1]:+7.1f} m, "
              f"apogee = {max(init_traj['z']):6.0f} m, "
              f"fuel = {init_fuel:.0f} g, "
              f"J = {cost(u0, problem):.5f}")

    # ── Run optimizer ─────────────────────────────────────────────────────────
    opt = minimize(
        cost,
        u0,
        args=(problem,),
        method='SLSQP',
        bounds=bounds,
        constraints=constraints,
        options={
            'maxiter': 400,
            'ftol':    1e-9,   # tighter than default for better accuracy
            'disp':    verbose,
        },
    )

    # ── Evaluate final result ─────────────────────────────────────────────────
    optimal_controls = opt.x.reshape(problem.n_nodes, 2)
    trajectory       = _run(opt.x, problem)
    fuel_used        = p.mass_initial - trajectory['mass'][-1]

    # Compute peak structural G from the optimal trajectory
    dt_arr    = np.diff(trajectory['t'])
    ax        = np.diff(trajectory['vx']) / dt_arr
    az_struct = np.diff(trajectory['vz']) / dt_arr + p.g
    max_g     = float(np.max(np.sqrt(ax**2 + az_struct**2))) / p.g

    if verbose:
        print(f"  Optimal result: x_land = {trajectory['x'][-1]:+7.1f} m, "
              f"apogee = {max(trajectory['z']):6.0f} m, "
              f"fuel = {fuel_used*1e3:.0f} g, "
              f"peak G = {max_g:.2f}g, "
              f"success = {opt.success}")
        if not opt.success:
            print(f"  WARNING: optimizer did not fully converge — {opt.message}")

    return {
        'controls':   optimal_controls,
        'trajectory': trajectory,
        'opt_result': opt,
        'x_landing':  float(trajectory['x'][-1]),
        'fuel_used':  float(fuel_used),
        'max_g':      max_g,
        'problem':    problem,
    }


# ── Saved plans ───────────────────────────────────────────────────────────────

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")


def load_plan(problem: TrajProblem, path: str) -> dict:
    """Read a saved plan (thrust, gimbal per control node) and fly it once."""
    controls = np.loadtxt(path, delimiter=",", skiprows=1)
    assert controls.shape == (problem.n_nodes, 2)
    traj = _run(controls.ravel(), problem)
    return {
        'controls':   controls,
        'trajectory': traj,
        'x_landing':  float(traj['x'][-1]),
        'fuel_used':  float(problem.params.mass_initial - traj['mass'][-1]),
        'problem':    problem,
    }


def load_or_optimize(problem: TrajProblem, u0: np.ndarray, name: str) -> dict:
    """
    Return the saved plan data/plan_<name>.csv, flown through the simulator.

    Many different burns land near 200 m at almost the same cost, so SLSQP can
    stop at a different plan on a different computer or library version, or from
    a different starting guess. Every later number depends on which plan it
    stopped at. Saving the plan makes Phases 3 to 6 repeatable. Set
    REOPTIMIZE=1 to solve again and overwrite it.
    """
    path = os.path.join(DATA_DIR, f"plan_{name}.csv")
    if os.environ.get("REOPTIMIZE") != "1" and os.path.exists(path):
        return load_plan(problem, path)
    res = optimize(problem, u0=u0, verbose=False)
    os.makedirs(DATA_DIR, exist_ok=True)
    np.savetxt(path, res['controls'], delimiter=",", fmt="%.17g",
               header="thrust_N,gimbal_rad", comments="")
    return res
