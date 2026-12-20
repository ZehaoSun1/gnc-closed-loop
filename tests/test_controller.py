"""
Phase 4 sanity checks for the LQR feedback controller.

Tests are ordered from simple to compound:
  1. Jacobian correctness (building blocks of the Riccati sweep)
  2. LQR construction invariants (gains have the right shape and sign)
  3. Closed-loop performance (the core claim: feedback reduces miss distance)
"""

import numpy as np
import pytest

from src.dynamics import RocketParams, rk4_step
from src.simulation import run_simulation, make_open_loop_controls
from src.estimator import EKF, SensorParams, generate_measurements
from src.controller import LQRController, _state_jacobian, _control_jacobian


@pytest.fixture
def params():
    return RocketParams()


def _make_short_reference(params, n_steps=60, dt=0.05):
    """
    Build a minimal (N+1, 5) reference trajectory for controller construction.
    Uses full-thrust vertical ascent — short and fast to run in tests.
    """
    ctrl = np.array([[params.T_max, 0.0]] * n_steps, dtype=float)
    traj = run_simulation(params, ctrl, dt=dt, wind_x=0.0)
    N = len(traj['t']) - 1
    ref_states = np.column_stack([
        traj['x'], traj['z'], traj['vx'], traj['vz'], traj['mass'],
    ])                              # (N+1, 5)
    ref_controls = ctrl[:N]        # (N, 2)
    return ref_states, ref_controls, N


def _make_lqr(params, dt=0.05):
    """Build an LQR controller over a short reference for use in multiple tests."""
    ref_states, ref_controls, _ = _make_short_reference(params, dt=dt)
    Q = np.diag([1/5**2, 1/5**2, 1/3**2, 1/3**2, 0.0])
    R = np.diag([1/params.T_max**2, 1/params.gimbal_max**2])
    return LQRController(params, ref_states, ref_controls, dt, Q, R)


# ── Jacobian tests ────────────────────────────────────────────────────────────

def test_state_jacobian_shape(params):
    """A must be square (n × n = 5 × 5)."""
    state = np.array([0., 100., 0., 30., params.mass_initial])
    ctrl  = np.array([params.T_max, 0.0])
    A = _state_jacobian(state, ctrl, params, dt=0.05)
    assert A.shape == (5, 5)


def test_state_jacobian_velocity_position_coupling(params):
    """
    Position is the integral of velocity, so the Jacobian should show that
    a change in vx at time k increases x at time k+1 by approximately dt.

    A[0, 2] = ∂x_{k+1}/∂vx_k ≈ dt = 0.05 s
    """
    state = np.array([0., 50., 0., 20., params.mass_initial])
    ctrl  = np.array([params.T_max, 0.0])
    A = _state_jacobian(state, ctrl, params, dt=0.05)
    # x_{k+1} depends on vx_k through the integrator — expect A[0,2] ≈ dt
    assert abs(A[0, 2] - 0.05) < 0.01, (
        f"A[0,2] = {A[0,2]:.4f}, expected ≈ 0.05 s (x–vx coupling)"
    )


def test_control_jacobian_shape(params):
    """B must be (n × m = 5 × 2)."""
    state = np.array([0., 0., 0., 0., params.mass_initial])
    ctrl  = np.array([params.T_max, 0.0])
    B = _control_jacobian(state, ctrl, params, dt=0.05)
    assert B.shape == (5, 2)


def test_control_jacobian_nonzero_during_burn(params):
    """
    When the engine is firing, thrust and gimbal both affect the next state.
    B should have nonzero columns.
    """
    state = np.array([0., 0., 0., 0., params.mass_initial])
    ctrl  = np.array([params.T_max, 0.0])
    B = _control_jacobian(state, ctrl, params, dt=0.05)
    # Both thrust column (0) and gimbal column (1) should have some influence
    assert np.linalg.norm(B[:, 0]) > 1e-6, "B thrust column is zero during burn"
    assert np.linalg.norm(B[:, 1]) > 1e-6, "B gimbal column is zero during burn"


def test_control_jacobian_near_zero_during_coast(params):
    """
    After burnout (thrust = 0, mass = mass_dry), gimbal has no effect on
    the trajectory because there is no thrust force to vector.

    B[:, 1] (the gimbal column) should be ≈ 0 during coast.
    """
    state = np.array([0., 200., 10., 50., params.mass_dry])
    ctrl  = np.array([0.0, 0.0])    # engine off (coast)
    B = _control_jacobian(state, ctrl, params, dt=0.05)
    # Gimbal column: with thrust=0, any gimbal angle does nothing — B[:,1] ≈ 0
    assert np.linalg.norm(B[:, 1]) < 1e-6, (
        f"Gimbal column of B is nonzero during coast: {B[:, 1]}"
    )


# ── LQR construction tests ────────────────────────────────────────────────────

def test_lqr_gain_shape(params):
    """K_list must have shape (N, 2, 5): one 2×5 gain matrix per step."""
    lqr = _make_lqr(params)
    assert lqr._K.shape[1] == 2, "Gain rows must equal control dimension (2)"
    assert lqr._K.shape[2] == 5, "Gain cols must equal state dimension (5)"


def test_lqr_step_count_matches_reference(params, dt=0.05):
    """Number of stored gain matrices must equal the number of reference control steps."""
    ref_states, ref_controls, N = _make_short_reference(params)
    Q = np.diag([0.04, 0.04, 0.1, 0.1, 0.0])
    R = np.diag([1e-3, 1.0])
    lqr = LQRController(params, ref_states, ref_controls, dt, Q, R)
    assert lqr._K.shape[0] == N, (
        f"K has {lqr._K.shape[0]} steps but reference has {N} control steps"
    )


def test_compute_control_clips_to_limits(params):
    """
    Even if the LQR correction is large, the returned control must stay within
    the vehicle's physical limits.
    """
    lqr = _make_lqr(params)
    # Construct an extreme state estimate: 500 m off in x, 100 m/s sideways
    x_wild = np.array([500., 100., 100., 0., params.mass_dry])
    u = lqr.compute_control(step=0, x_est=x_wild)
    assert 0.0 <= u[0] <= params.T_max + 1e-9, (
        f"Thrust {u[0]:.1f} N is outside [0, {params.T_max}]"
    )
    assert abs(u[1]) <= params.gimbal_max + 1e-9, (
        f"Gimbal {np.degrees(u[1]):.1f}° exceeds ±{np.degrees(params.gimbal_max):.1f}°"
    )


def test_compute_control_on_reference_gives_ref_control(params):
    """
    When the state estimate matches the reference exactly (δx = 0), the LQR
    correction δu = −K · 0 = 0, so the output should equal u_ref.
    """
    lqr = _make_lqr(params)
    step = 5
    x_on_ref = lqr.ref_states[step].copy()    # exactly on reference
    u = lqr.compute_control(step=step, x_est=x_on_ref)
    u_ref = lqr.ref_controls[step]
    assert np.allclose(u, u_ref, atol=1e-9), (
        f"On-reference control {u} should equal ref control {u_ref}"
    )


def test_compute_control_step_clamping(params):
    """
    Requesting a step beyond the reference length should not raise an error —
    it should clamp to the last step and return a valid control.
    """
    lqr = _make_lqr(params)
    x_est = lqr.ref_states[-1].copy()
    u = lqr.compute_control(step=lqr._N + 999, x_est=x_est)
    assert u.shape == (2,)
    assert 0.0 <= u[0] <= params.T_max + 1e-9


# ── Closed-loop performance test ──────────────────────────────────────────────

def test_closed_loop_reduces_miss_vs_open_loop(params):
    """
    THE CORE CLAIM OF PHASE 4.

    Under a crosswind disturbance, a closed-loop flight (EKF + LQR feedback)
    should land closer to the target than an identical open-loop flight (same
    optimal controls, no correction).

    Uses a short reference (to keep test runtime under a few seconds) and a
    mild wind (2 m/s) so the effect is measurable but the short flight doesn't
    diverge catastrophically.
    """
    dt       = 0.05
    wind_x   = 2.0    # m/s crosswind — mild enough for a short test flight
    sp       = SensorParams()
    rng_seed = 7

    # ── Build a reference trajectory ──────────────────────────────────────────
    # Full-thrust vertical ascent → a simple, fully-powered reference.
    n_steps = 80   # 4 s of powered flight (propellant will run out first)
    ctrl_ref = np.array([[params.T_max, 0.0]] * n_steps, dtype=float)
    ref_traj = run_simulation(params, ctrl_ref, dt=dt, wind_x=0.0)

    N_ref = len(ref_traj['t']) - 1
    ref_states = np.column_stack([
        ref_traj['x'], ref_traj['z'], ref_traj['vx'], ref_traj['vz'], ref_traj['mass'],
    ])
    ref_controls = ctrl_ref[:N_ref]

    # ── Build LQR controller ──────────────────────────────────────────────────
    Q = np.diag([1/5**2, 1/5**2, 1/3**2, 1/3**2, 0.0])
    R = np.diag([1/params.T_max**2, 1/params.gimbal_max**2])
    lqr = LQRController(params, ref_states, ref_controls, dt, Q, R)

    # ── Open-loop trajectory (same controls, no feedback, with wind) ──────────
    traj_ol = run_simulation(params, ctrl_ref, dt=dt, wind_x=wind_x)
    x_land_ol = traj_ol['x'][-1]

    # ── Closed-loop trajectory (EKF + LQR, with wind) ─────────────────────────
    rng        = np.random.default_rng(rng_seed)
    state_true = np.array([0., 0., 0., 0., params.mass_initial])
    ekf = EKF(params, sp, dt,
              initial_state=np.append(state_true, 0.0),          # 6th state: wind_x
              initial_P=np.diag([0.1, 0.1, 0.5, 0.5, 1e-4, 25.0]))

    t_arr = [0.0]
    x_arr = [state_true[0]]
    z_arr = [state_true[1]]

    for i in range(N_ref):
        u = lqr.compute_control(i, ekf.state[:5])

        # EKF predict → advance truth → measure → EKF update
        ekf.predict(u)
        state_true = rk4_step(state_true, t_arr[-1], dt, u, params, wind_x=wind_x)
        if state_true[4] <= params.mass_dry:
            state_true[4] = params.mass_dry

        meas = generate_measurements(state_true, u, params, sp, rng, i, dt, wind_x)
        if 'gps'  in meas: ekf.update_gps(meas['gps'])
        if 'baro' in meas: ekf.update_baro(meas['baro'])
        ekf.update_accel(meas['accel'], u)

        t_arr.append(t_arr[-1] + dt)
        x_arr.append(state_true[0])
        z_arr.append(state_true[1])

        if i > 10 and state_true[1] <= 0.0:
            break

    x_land_cl = x_arr[-1]

    # ── The claim ─────────────────────────────────────────────────────────────
    # The reference lands at x = 0 (pure vertical ascent, no lateral intent).
    # With wind, the open-loop rocket drifts positive.  The closed-loop should
    # drift less.
    x_land_ref = ref_traj['x'][-1]    # ≈ 0 (no wind)
    miss_ol = abs(x_land_ol - x_land_ref)
    miss_cl = abs(x_land_cl - x_land_ref)

    assert miss_cl < miss_ol, (
        f"Closed-loop miss ({miss_cl:.1f} m) should be less than "
        f"open-loop miss ({miss_ol:.1f} m) under {wind_x} m/s crosswind"
    )
