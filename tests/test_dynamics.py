"""
Phase 1 sanity checks — each test verifies ONE physical invariant.

If any test fails, the dynamics model has a bug (not just a tuning issue).
These checks are intentionally simple: we test against analytical results
where the math is obvious, not against other simulations.
"""

import numpy as np
import pytest
from src.dynamics import RocketParams, rocket_derivatives, rk4_step, air_density
from src.simulation import run_simulation, make_open_loop_controls


@pytest.fixture
def params():
    return RocketParams()


@pytest.fixture
def vacuum_params():
    """No drag — makes it easy to check thrust/gravity analytically."""
    return RocketParams(Cd=0.0)


# ── air_density ──────────────────────────────────────────────────────────────

def test_air_density_sea_level(params):
    """rho(0) must equal rho0 (definition of the model)."""
    assert np.isclose(air_density(0.0, params), params.rho0)


def test_air_density_decreases_with_altitude(params):
    """Exponential atmosphere: density must decrease strictly with altitude."""
    altitudes = [0, 1000, 5000, 8500, 15000]
    rhos = [air_density(z, params) for z in altitudes]
    for i in range(len(rhos) - 1):
        assert rhos[i] > rhos[i + 1], f"Density didn't decrease from z={altitudes[i]} to z={altitudes[i+1]}"


def test_air_density_scale_height(params):
    """At z = H_scale the density should be rho0/e (definition of scale height)."""
    rho_at_H = air_density(params.H_scale, params)
    assert np.isclose(rho_at_H, params.rho0 / np.e, rtol=1e-6)


# ── rocket_derivatives: gravity & free-fall ───────────────────────────────────

def test_free_fall_vacuum(vacuum_params):
    """
    No thrust + no drag + non-zero altitude => pure free fall.
    dvz/dt must equal -g exactly; dvx/dt must be 0.
    """
    state = np.array([0., 500., 0., 0., vacuum_params.mass_dry])
    control = np.array([0.0, 0.0])
    d = rocket_derivatives(state, 0.0, control, vacuum_params, wind_x=0.0)

    assert np.isclose(d[2], 0.0), "No horizontal force in free fall"
    assert np.isclose(d[3], -vacuum_params.g), "Vertical accel must be -g in free fall"
    assert np.isclose(d[4], 0.0), "No thrust => no mass consumption"


# ── rocket_derivatives: thrust ────────────────────────────────────────────────

def test_vertical_thrust_vacuum(vacuum_params):
    """
    Full thrust straight up (gimbal=0), no drag:
    dvz/dt = T/m - g,  dvx/dt = 0.
    """
    T = vacuum_params.T_max
    m = vacuum_params.mass_initial
    state = np.array([0., 0., 0., 0., m])
    control = np.array([T, 0.0])
    d = rocket_derivatives(state, 0.0, control, vacuum_params, wind_x=0.0)

    assert np.isclose(d[2], 0.0)
    assert np.isclose(d[3], T / m - vacuum_params.g, rtol=1e-8)


def test_gimbal_splits_thrust_correctly(vacuum_params):
    """
    With gimbal angle δ, thrust components must obey:
      Tx = T·sin(δ),  Tz = T·cos(δ)
    which comes directly from the definition of the gimbal angle.
    """
    T = vacuum_params.T_max
    m = vacuum_params.mass_initial
    delta = np.radians(10.0)
    state = np.array([0., 0., 0., 0., m])
    control = np.array([T, delta])
    d = rocket_derivatives(state, 0.0, control, vacuum_params, wind_x=0.0)

    expected_ax = T * np.sin(delta) / m
    expected_az = T * np.cos(delta) / m - vacuum_params.g
    assert np.isclose(d[2], expected_ax, rtol=1e-8)
    assert np.isclose(d[3], expected_az, rtol=1e-8)


def test_negative_gimbal_is_symmetric(vacuum_params):
    """Positive and negative gimbal must be mirror-image (model is symmetric)."""
    T = vacuum_params.T_max
    m = vacuum_params.mass_initial
    state = np.array([0., 0., 0., 0., m])
    d_pos = rocket_derivatives(state, 0.0, np.array([T,  np.radians(5.0)]), vacuum_params)
    d_neg = rocket_derivatives(state, 0.0, np.array([T, -np.radians(5.0)]), vacuum_params)

    assert np.isclose(d_pos[2], -d_neg[2], rtol=1e-8)   # ax flips sign
    assert np.isclose(d_pos[3],  d_neg[3], rtol=1e-8)   # az unchanged


# ── rocket_derivatives: mass consumption ─────────────────────────────────────

def test_mass_flow_rate(params):
    """
    dm/dt = -T / (Isp · g0).
    This is the rocket equation — propellant burned per second is set by
    thrust demand and engine efficiency (Isp).
    """
    T = params.T_max * 0.6    # 60% throttle
    state = np.array([0., 0., 0., 0., params.mass_initial])
    d = rocket_derivatives(state, 0.0, np.array([T, 0.0]), params)

    expected_mdot = T / (params.isp * params.g)
    assert np.isclose(d[4], -expected_mdot, rtol=1e-10)


def test_zero_thrust_zero_mdot(params):
    """Engine off => propellant consumption must be exactly zero."""
    state = np.array([0., 100., 5., 10., params.mass_dry])
    d = rocket_derivatives(state, 0.0, np.array([0.0, 0.0]), params)
    assert np.isclose(d[4], 0.0)


# ── rocket_derivatives: drag ─────────────────────────────────────────────────

def test_drag_opposes_upward_velocity(params):
    """
    Vehicle moving upward (vz > 0), no thrust:
    The combined gravity + drag deceleration must be stronger than gravity alone.
    (Drag is downward when rocket moves upward.)
    """
    state = np.array([0., 200., 0., 50., params.mass_dry])
    d = rocket_derivatives(state, 0.0, np.array([0.0, 0.0]), params)
    # dvz/dt < -g because drag acts downward when velocity is upward
    assert d[3] < -params.g


def test_drag_opposes_downward_velocity(params):
    """
    Vehicle falling (vz < 0):
    Drag is now upward — net dvz/dt must be LESS negative than -g.
    """
    state = np.array([0., 200., 0., -40., params.mass_dry])
    d = rocket_derivatives(state, 0.0, np.array([0.0, 0.0]), params)
    # dvz/dt > -g because drag now acts upward (opposes downward motion)
    assert d[3] > -params.g


# ── wind / disturbance ────────────────────────────────────────────────────────

def test_wind_pushes_stationary_rocket(params):
    """
    Vehicle at rest horizontally + crosswind in +x direction:
    Relative airspeed is nonzero, drag pushes vehicle in +x direction (wind direction).
    """
    state = np.array([0., 100., 0., 0., params.mass_dry])
    ctrl  = np.array([0.0, 0.0])
    d_no_wind   = rocket_derivatives(state, 0.0, ctrl, params, wind_x=0.0)
    d_with_wind = rocket_derivatives(state, 0.0, ctrl, params, wind_x=5.0)

    # With +x wind, drag pushes rocket in +x direction => dvx/dt increases
    assert d_with_wind[2] > d_no_wind[2]


def test_no_wind_no_horizontal_drift(params):
    """Zero wind + zero gimbal => vehicle should accumulate zero horizontal velocity."""
    state = np.array([0., 0., 0., 0., params.mass_initial])
    ctrl  = np.array([params.T_max, 0.0])
    d = rocket_derivatives(state, 0.0, ctrl, params, wind_x=0.0)
    # No horizontal forces => dvx/dt = 0
    assert np.isclose(d[2], 0.0)


# ── Full-simulation integration checks ───────────────────────────────────────

def test_simulation_reaches_significant_altitude(params):
    """With full thrust, rocket must pass at least 100 m."""
    controls = make_open_loop_controls(params, dt=0.05, t_total=120.0)
    result = run_simulation(params, controls, dt=0.05, wind_x=0.0)
    assert max(result['z']) > 100.0, f"Apogee only {max(result['z']):.1f} m — dynamics may be wrong"


def test_no_wind_no_horizontal_displacement(params):
    """
    Gimbal=0, wind=0 => all forces are vertical by symmetry.
    The rocket must stay at x=0 to floating-point precision throughout.
    """
    controls = make_open_loop_controls(params, dt=0.05, t_total=120.0, gimbal_deg=0.0)
    result = run_simulation(params, controls, dt=0.05, wind_x=0.0)
    max_x_drift = np.max(np.abs(result['x']))
    assert max_x_drift < 1e-9, f"Unexpected lateral drift of {max_x_drift:.2e} m with no wind"


def test_mass_never_below_dry_mass(params):
    """Propellant is finite. Mass must never fall below the dry (structural) mass."""
    controls = make_open_loop_controls(params, dt=0.05, t_total=120.0)
    result = run_simulation(params, controls, dt=0.05, wind_x=0.0)
    min_mass = np.min(result['mass'])
    assert min_mass >= params.mass_dry - 1e-9, f"Mass went below dry: {min_mass:.4f} kg"


def test_wind_causes_lateral_displacement(params):
    """
    A 5 m/s crosswind must cause significantly more lateral displacement than
    no wind — this is the core physical result that motivates Phase 2 & 4.
    """
    controls  = make_open_loop_controls(params, dt=0.05, t_total=120.0)
    nominal   = run_simulation(params, controls, dt=0.05, wind_x=0.0)
    disturbed = run_simulation(params, controls, dt=0.05, wind_x=5.0)

    miss = abs(disturbed['x'][-1]) - abs(nominal['x'][-1])
    assert miss > 10.0, f"Wind-induced miss only {miss:.1f} m — disturbance may not be working"
