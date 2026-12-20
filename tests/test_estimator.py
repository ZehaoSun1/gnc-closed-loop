"""
Phase 3 sanity checks for the EKF state estimator.

Each test verifies one physical invariant.  Tests are designed to run in
a few seconds — they use short flights and coarse grids.
"""

import numpy as np
import pytest

from src.dynamics import RocketParams, rk4_step
from src.estimator import EKF, SensorParams, generate_measurements, _specific_force
from src.simulation import run_simulation, make_open_loop_controls


@pytest.fixture
def params():
    return RocketParams()


@pytest.fixture
def sp():
    return SensorParams()


def _make_ekf(params, sp, dt=0.05) -> EKF:
    """Build a fresh EKF at the launch pad with modest initial uncertainty."""
    initial_state = np.array([0.0, 0.0, 0.0, 0.0, params.mass_initial, 0.0])   # 6th state: wind_x
    initial_P     = np.diag([0.1, 0.1, 0.1, 0.1, 1e-4, 1.0])
    return EKF(params, sp, dt, initial_state, initial_P)


# ── sensor model ─────────────────────────────────────────────────────────────

def test_specific_force_zero_thrust_no_drag(params):
    """
    At rest with no thrust and no drag, the specific force (non-gravitational
    acceleration) should be zero — the accelerometer reads 0 in free fall.
    """
    state   = np.array([0., 100., 0., 0., params.mass_dry])
    control = np.array([0., 0.])
    params_no_drag = RocketParams(Cd=0.0)
    sf = _specific_force(state, control, params_no_drag)
    assert np.allclose(sf, [0.0, 0.0], atol=1e-9)


def test_specific_force_vertical_thrust(params):
    """
    Full thrust, no drag, gimbal=0:
    a_x_nongrav = 0, a_z_nongrav = T/m (upward thrust per unit mass).
    """
    T = params.T_max
    m = params.mass_initial
    state   = np.array([0., 0., 0., 0., m])
    control = np.array([T, 0.])
    params_no_drag = RocketParams(Cd=0.0, T_max=T)
    sf = _specific_force(state, control, params_no_drag)
    assert np.isclose(sf[0], 0.0, atol=1e-9)
    assert np.isclose(sf[1], T / m, rtol=1e-8)


def test_generate_measurements_returns_accel_always(params, sp):
    """Accelerometer fires at every step — must always be present."""
    rng   = np.random.default_rng(0)
    state = np.array([0., 0., 0., 0., params.mass_initial])
    ctrl  = np.array([params.T_max, 0.])
    meas  = generate_measurements(state, ctrl, params, sp, rng, step=0, dt=0.05)
    assert 'accel' in meas
    assert meas['accel'].shape == (2,)


def test_generate_measurements_gps_period(params, sp):
    """GPS must fire at the expected step interval, not every step."""
    rng = np.random.default_rng(1)
    state = np.array([50., 200., 5., 30., params.mass_dry])
    ctrl  = np.array([0., 0.])
    dt = 0.05
    gps_period = max(1, int(round(1.0 / (sp.gps_rate_hz * dt))))  # = 20 steps

    # Should fire on step 0
    m0 = generate_measurements(state, ctrl, params, sp, rng, step=0, dt=dt)
    assert 'gps' in m0

    # Should NOT fire on step 1
    m1 = generate_measurements(state, ctrl, params, sp, rng, step=1, dt=dt)
    assert 'gps' not in m1

    # Should fire again at gps_period
    m_gps = generate_measurements(state, ctrl, params, sp, rng,
                                   step=gps_period, dt=dt)
    assert 'gps' in m_gps


def test_noisy_measurements_have_correct_scale(params, sp):
    """
    Over many samples, GPS noise standard deviation should be close to sp.gps_pos_std.
    (Basic noise calibration check.)
    """
    rng   = np.random.default_rng(42)
    state = np.array([100., 500., 0., 0., params.mass_dry])
    ctrl  = np.array([0., 0.])
    dt    = 0.05
    gps_period = max(1, int(round(1.0 / (sp.gps_rate_hz * dt))))

    samples = []
    for i in range(500):
        meas = generate_measurements(state, ctrl, params, sp, rng,
                                      step=i * gps_period, dt=dt)
        samples.append(meas['gps'])

    samples = np.array(samples)
    measured_std_x = np.std(samples[:, 0] - state[0])
    measured_std_z = np.std(samples[:, 1] - state[1])
    assert abs(measured_std_x - sp.gps_pos_std) < 0.5   # within 0.5 m
    assert abs(measured_std_z - sp.gps_pos_std) < 0.5


# ── EKF construction ─────────────────────────────────────────────────────────

def test_ekf_initial_state(params, sp):
    """EKF initial state must match what we gave it."""
    ekf = _make_ekf(params, sp)
    assert np.allclose(ekf.state[:4], 0.0)
    assert np.isclose(ekf.state[4], params.mass_initial)


def test_ekf_initial_covariance_positive_definite(params, sp):
    """Initial covariance must be positive definite (all eigenvalues > 0)."""
    ekf  = _make_ekf(params, sp)
    eigs = np.linalg.eigvalsh(ekf.P)
    assert np.all(eigs > 0), f"P has non-positive eigenvalue: {eigs}"


# ── EKF predict step ─────────────────────────────────────────────────────────

def test_predict_increases_uncertainty(params, sp):
    """
    After a predict step with no measurement update, uncertainty (P diagonal)
    should increase due to process noise Q.
    """
    ekf  = _make_ekf(params, sp)
    P0   = np.diag(ekf.P).copy()
    ctrl = np.array([params.T_max, 0.0])
    ekf.predict(ctrl)
    P1 = np.diag(ekf.P)
    # At least some diagonal elements must have grown (process noise added)
    assert np.any(P1 > P0)


def test_predict_covariance_stays_positive_definite(params, sp):
    """Covariance must remain positive definite after many predict steps."""
    ekf  = _make_ekf(params, sp)
    ctrl = np.array([params.T_max, 0.0])
    for _ in range(50):
        ekf.predict(ctrl)
    eigs = np.linalg.eigvalsh(ekf.P)
    assert np.all(eigs > -1e-10), f"P went non-positive-definite: min eigval={min(eigs):.2e}"


def test_predict_mass_floor(params, sp):
    """EKF must not let estimated mass drop below dry mass."""
    ekf = _make_ekf(params, sp)
    ekf.state[4] = params.mass_dry   # set to exactly dry mass
    ctrl = np.array([params.T_max, 0.0])
    ekf.predict(ctrl)
    assert ekf.state[4] >= params.mass_dry - 1e-9


# ── EKF measurement updates ───────────────────────────────────────────────────

def test_gps_update_reduces_position_uncertainty(params, sp):
    """After a GPS fix, position variance must be lower than before."""
    ekf = _make_ekf(params, sp)
    # Inflate position uncertainty first (simulate long coast without GPS)
    ekf.P[0, 0] = 100.0
    ekf.P[1, 1] = 100.0
    P_before = ekf.P[0, 0]

    z_gps = np.array([0.0, 0.0])   # GPS reading at origin
    ekf.update_gps(z_gps)
    assert ekf.P[0, 0] < P_before


def test_baro_update_reduces_altitude_uncertainty(params, sp):
    """After a baro reading, altitude variance must decrease."""
    ekf = _make_ekf(params, sp)
    ekf.P[1, 1] = 50.0   # large initial altitude uncertainty
    P_before = ekf.P[1, 1]
    ekf.update_baro(100.0)
    assert ekf.P[1, 1] < P_before


def test_update_covariance_positive_definite(params, sp):
    """Covariance must remain positive definite after multiple update calls."""
    ekf  = _make_ekf(params, sp)
    ctrl = np.array([params.T_max, 0.0])
    rng  = np.random.default_rng(7)

    for step in range(40):
        ekf.predict(ctrl)
        state_true = np.array([0., step * 5., 0., 50., params.mass_initial * 0.9])
        meas = generate_measurements(state_true, ctrl, params, sp, rng,
                                      step=step, dt=0.05)
        if 'gps'   in meas: ekf.update_gps(meas['gps'])
        if 'baro'  in meas: ekf.update_baro(meas['baro'])
        ekf.update_accel(meas['accel'], ctrl)

    eigs = np.linalg.eigvalsh(ekf.P)
    assert np.all(eigs > -1e-9), f"P non-positive-definite: min eigval={min(eigs):.2e}"


# ── Full estimation loop ──────────────────────────────────────────────────────

def test_ekf_tracks_true_state_with_zero_noise(params):
    """
    With near-zero sensor noise AND near-zero process noise, the EKF should
    track the true state almost exactly when there is no wind disturbance.
    (The filter and dynamics use the same model, so prediction should be perfect.)
    """
    sp_noiseless = SensorParams(gps_pos_std=0.001, baro_alt_std=0.001,
                                 accel_std=0.001)
    dt  = 0.05
    ekf = EKF(params, sp_noiseless, dt,
              np.array([0., 0., 0., 0., params.mass_initial, 0.]),
              np.diag([0.001]*4 + [1e-6, 1e-6]))
    # Make Q very small so the filter trusts dynamics
    ekf.Q = np.diag([1e-10]*6)

    rng   = np.random.default_rng(99)
    state = np.array([0., 0., 0., 0., params.mass_initial])
    ctrl  = np.array([params.T_max, 0.])

    for step in range(80):   # 4 seconds of powered flight
        # Correct EKF timing: predict → advance truth → measure new state → update
        # Both the EKF estimate and the truth end up at the SAME point in time
        # before the update, so measurements correct against a matching prediction.
        ekf.predict(ctrl)
        state = rk4_step(state, 0.0, dt, ctrl, params, wind_x=0.0)
        if state[4] <= params.mass_dry: state[4] = params.mass_dry
        meas = generate_measurements(state, ctrl, params, sp_noiseless, rng,
                                      step=step, dt=dt, wind_x=0.0)
        if 'gps'  in meas: ekf.update_gps(meas['gps'])
        if 'baro' in meas: ekf.update_baro(meas['baro'])
        ekf.update_accel(meas['accel'], ctrl)

    # With near-zero noise, estimate should be very close to truth
    err_pos = np.sqrt((ekf.state[0] - state[0])**2 + (ekf.state[1] - state[1])**2)
    err_vel = np.sqrt((ekf.state[2] - state[2])**2 + (ekf.state[3] - state[3])**2)
    assert err_pos < 1.0, f"Position error {err_pos:.2f} m — filter diverged"
    assert err_vel < 2.0, f"Velocity error {err_vel:.2f} m/s — filter diverged"


def test_ekf_estimate_bounded_by_sensor_noise(params, sp):
    """
    In a full flight with realistic noise and NO wind, the EKF position
    estimate should remain within a few GPS noise standard deviations of
    the true state at landing.  (Not a tight bound — just checking sanity.)
    """
    dt   = 0.05
    rng  = np.random.default_rng(13)
    ctrl = make_open_loop_controls(params, dt=dt, t_total=60.0)

    ekf   = EKF(params, sp, dt,
                np.array([0., 0., 0., 0., params.mass_initial, 0.]),
                np.diag([1.0, 1.0, 1.0, 1.0, 1e-4, 1.0]))
    state = np.array([0., 0., 0., 0., params.mass_initial])

    for step, c in enumerate(ctrl):
        ekf.predict(c)
        state = rk4_step(state, 0.0, dt, c, params, wind_x=0.0)
        if state[4] <= params.mass_dry: state[4] = params.mass_dry
        meas = generate_measurements(state, c, params, sp, rng,
                                      step=step, dt=dt, wind_x=0.0)
        if 'gps'  in meas: ekf.update_gps(meas['gps'])
        if 'baro' in meas: ekf.update_baro(meas['baro'])
        ekf.update_accel(meas['accel'], c)
        if step > 10 and state[1] <= 0.0:
            break

    pos_err = np.sqrt((ekf.state[0] - state[0])**2 + (ekf.state[1] - state[1])**2)
    # Tolerate up to 15 m error (3 × GPS noise) in no-wind case
    assert pos_err < 15.0, f"EKF position error {pos_err:.1f} m exceeded tolerance"
