"""
Phase 2 sanity checks for the trajectory optimizer.

Each test verifies one invariant that MUST hold regardless of tuning choices.
Tests are intentionally fast — they use coarse control grids (few nodes, short
flight) to stay under a few seconds each.
"""

import numpy as np
import pytest

from src.dynamics import RocketParams
from src.optimizer import (
    TrajProblem, cost, make_initial_guess, optimize,
    apogee_constraint, g_load_constraint, _run,
)


@pytest.fixture
def params():
    return RocketParams()


def make_fast_problem(params, target_x=0.0, z_min_apogee=0.0,
                      w_fuel=0.1, w_miss=1e-3) -> TrajProblem:
    """Coarse problem for fast test execution (8 nodes, 4 s per node)."""
    return TrajProblem(
        params=params,
        dt=0.1,          # coarser dt for speed
        n_nodes=8,
        control_dt=4.0,
        target_x=target_x,
        w_fuel=w_fuel,
        w_miss=w_miss,
        z_min_apogee=z_min_apogee,
        G_max=10.0,
    )


# ── TrajProblem construction ──────────────────────────────────────────────────

def test_n_per_node_exact(params):
    """control_dt must be an exact multiple of dt — no fractional steps."""
    prob = TrajProblem(params=params, dt=0.05, n_nodes=10, control_dt=2.0,
                       target_x=0.0)
    assert prob.n_per_node == 40


def test_n_per_node_mismatch_raises(params):
    """Non-integer ratio should raise AssertionError."""
    prob = TrajProblem(params=params, dt=0.05, n_nodes=10, control_dt=0.07,
                       target_x=0.0)
    with pytest.raises(AssertionError):
        _ = prob.n_per_node


# ── make_initial_guess ────────────────────────────────────────────────────────

def test_initial_guess_shape(params):
    prob = make_fast_problem(params)
    u0 = make_initial_guess(prob)
    assert u0.shape == (prob.n_vars,)


def test_initial_guess_thrust_in_bounds(params):
    """Initial guess thrust values must respect [0, T_max]."""
    prob = make_fast_problem(params)
    u0 = make_initial_guess(prob)
    thrusts = u0[0::2]   # even indices = thrust
    assert np.all(thrusts >= 0.0)
    assert np.all(thrusts <= params.T_max)


def test_initial_guess_gimbal_in_bounds(params):
    """Initial guess gimbal must be within ±gimbal_max."""
    prob = make_fast_problem(params)
    u0 = make_initial_guess(prob, initial_gimbal_deg=10.0)
    gimbals = u0[1::2]
    assert np.all(np.abs(gimbals) <= params.gimbal_max + 1e-9)


# ── _run (forward simulation) ─────────────────────────────────────────────────

def test_run_returns_trajectory_keys(params):
    """_run must return all expected trajectory arrays."""
    prob = make_fast_problem(params)
    u0   = make_initial_guess(prob)
    traj = _run(u0, prob)
    for key in ('t', 'x', 'z', 'vx', 'vz', 'mass'):
        assert key in traj


def test_run_trajectory_positive_altitude(params):
    """With thrust, the trajectory must reach positive altitude."""
    prob = make_fast_problem(params)
    u0   = make_initial_guess(prob)
    traj = _run(u0, prob)
    assert max(traj['z']) > 50.0


# ── cost function ─────────────────────────────────────────────────────────────

def test_cost_returns_scalar(params):
    prob = make_fast_problem(params)
    u0   = make_initial_guess(prob)
    J    = cost(u0, prob)
    assert np.isscalar(J)
    assert J >= 0.0


def test_zero_thrust_higher_cost_than_full_thrust(params):
    """
    With a lateral target, zero thrust (rocket stays on the pad at x=0)
    must cost more than a full-thrust plan that actually moves toward the target.
    Zero thrust gives a 200 m miss; any powered flight does better.
    """
    prob   = make_fast_problem(params, target_x=200.0, w_miss=1e-3)
    u_full = make_initial_guess(prob, initial_gimbal_deg=2.0)
    u_zero = np.zeros(prob.n_vars)   # stays at x=0 → 200 m miss → cost = 0.001*40000 = 40
    assert cost(u_full, prob) < cost(u_zero, prob)


def test_cost_fuel_term_increases_with_burn_time(params):
    """
    Longer burn → more fuel → higher fuel term in cost.
    (Compare half-thrust guess vs full-thrust guess, same target_x=0.)
    """
    prob       = make_fast_problem(params, target_x=0.0, w_fuel=1.0, w_miss=0.0)
    u_full     = make_initial_guess(prob)
    u_half     = u_full.copy()
    u_half[0::2] /= 2.0    # half thrust everywhere
    # Full thrust burns more propellant → higher fuel cost
    assert cost(u_full, prob) > cost(u_half, prob)


# ── constraints ───────────────────────────────────────────────────────────────

def test_apogee_constraint_positive_when_exceeded(params):
    """Apogee constraint must be positive when apogee > z_min_apogee."""
    z_target = 100.0    # very low bar — any thrust will clear it
    prob = make_fast_problem(params, z_min_apogee=z_target)
    u0   = make_initial_guess(prob)
    assert apogee_constraint(u0, prob) > 0.0


def test_apogee_constraint_negative_when_missed(params):
    """Apogee constraint must be negative when rocket can't reach target."""
    z_target = 1e6   # 1000 km — impossible to reach
    prob = make_fast_problem(params, z_min_apogee=z_target)
    u0   = make_initial_guess(prob)
    assert apogee_constraint(u0, prob) < 0.0


def test_g_load_constraint_returns_positive_at_low_limit(params):
    """With G_max = 50g, the constraint must be satisfied (positive)."""
    prob = make_fast_problem(params)
    prob.G_max = 50.0
    u0 = make_initial_guess(prob)
    assert g_load_constraint(u0, prob) > 0.0


# ── full optimizer ────────────────────────────────────────────────────────────

def test_optimizer_reduces_cost(params):
    """After optimization the cost must be strictly lower than the initial guess."""
    prob = make_fast_problem(params, target_x=0.0, w_fuel=1.0, w_miss=0.0,
                              z_min_apogee=400.0)
    u0 = make_initial_guess(prob)
    J0 = cost(u0, prob)
    res = optimize(prob, u0=u0, verbose=False)
    assert res['opt_result'].fun < J0


def test_optimizer_control_bounds_respected(params):
    """Optimal controls must remain within physical limits after optimization."""
    prob = make_fast_problem(params, target_x=0.0)
    res  = optimize(prob, verbose=False)
    thrusts = res['controls'][:, 0]
    gimbals = res['controls'][:, 1]
    assert np.all(thrusts >= -1e-6)
    assert np.all(thrusts <= params.T_max + 1e-6)
    assert np.all(np.abs(gimbals) <= params.gimbal_max + 1e-6)


def test_vertical_target_stays_near_x0(params):
    """
    Optimizing for target_x=0 with zero wind and zero initial gimbal
    should produce a trajectory that stays near x=0 (symmetry).
    """
    prob = make_fast_problem(params, target_x=0.0, w_miss=1.0)
    u0   = make_initial_guess(prob, initial_gimbal_deg=0.0)
    res  = optimize(prob, u0=u0, verbose=False)
    assert abs(res['x_landing']) < 10.0   # within 10 m of x=0


def test_lateral_target_reduces_miss_vs_open_loop(params):
    """
    Optimizing for a lateral target must land closer to it than the naive
    straight-up open-loop plan.
    """
    target_x = 150.0
    prob = make_fast_problem(params, target_x=target_x, w_fuel=0.1, w_miss=1e-3)

    # Open-loop baseline: full thrust, zero gimbal → lands at x≈0
    u_open = make_initial_guess(prob, initial_gimbal_deg=0.0)
    traj_open = _run(u_open, prob)
    miss_open  = abs(traj_open['x'][-1] - target_x)

    # Optimized
    res       = optimize(prob, u0=make_initial_guess(prob, initial_gimbal_deg=2.0),
                         verbose=False)
    miss_opt  = abs(res['x_landing'] - target_x)

    assert miss_opt < miss_open, (
        f"Optimizer didn't improve: miss_opt={miss_opt:.1f} m, "
        f"miss_open={miss_open:.1f} m"
    )
