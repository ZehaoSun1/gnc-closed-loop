"""
Simulation runner: integrates the equations of motion over a full flight.

Separates the "how to integrate one step" concern (dynamics.py) from the
"how to run an entire flight" concern (this file).
"""

import numpy as np
from .dynamics import RocketParams, rk4_step


def run_simulation(params: RocketParams,
                   controls: np.ndarray,
                   dt: float = 0.05,
                   wind_x: float = 0.0) -> dict:
    """
    Simulate a full flight from launch until the vehicle returns to z <= 0.

    Parameters
    ----------
    params   : RocketParams — vehicle and environment constants
    controls : (N, 2) array of [thrust (N), gimbal (rad)] for each timestep.
               controls[i] is applied during the interval [i·dt, (i+1)·dt].
               After the controls array is exhausted (or propellant gone),
               thrust is set to zero (coast / fall-back phase).
    dt       : fixed integration timestep (s)
    wind_x   : constant horizontal wind velocity (m/s)

    Returns
    -------
    dict with 1-D arrays indexed by time:
        t, x, z, vx, vz, mass
    Length is (steps_to_landing + 1), including the initial state at t=0.
    """
    # Initial state: at rest on the launch pad
    state = np.array([
        0.0,                  # x: launch from horizontal origin
        0.0,                  # z: ground level
        0.0,                  # vx: at rest
        0.0,                  # vz: at rest
        params.mass_initial,  # mass: fully fueled
    ])

    n_ctrl = len(controls)
    # Budget enough storage for the full controls array; we'll trim at landing
    n_alloc = n_ctrl + 1

    t_hist    = np.empty(n_alloc)
    x_hist    = np.empty(n_alloc)
    z_hist    = np.empty(n_alloc)
    vx_hist   = np.empty(n_alloc)
    vz_hist   = np.empty(n_alloc)
    mass_hist = np.empty(n_alloc)

    # Record initial state (index 0)
    t_hist[0]    = 0.0
    x_hist[0]    = state[0]
    z_hist[0]    = state[1]
    vx_hist[0]   = state[2]
    vz_hist[0]   = state[3]
    mass_hist[0] = state[4]

    end_idx = n_alloc - 1   # default: ran through all controls

    for i in range(n_ctrl):
        # If propellant exhausted, kill the engine — no negative propellant
        if state[4] <= params.mass_dry:
            ctrl = np.array([0.0, 0.0])
            state[4] = params.mass_dry
        else:
            ctrl = controls[i]

        state = rk4_step(state, t_hist[i], dt, ctrl, params, wind_x)

        t_hist[i+1]    = t_hist[i] + dt
        x_hist[i+1]    = state[0]
        z_hist[i+1]    = state[1]
        vx_hist[i+1]   = state[2]
        vz_hist[i+1]   = state[3]
        mass_hist[i+1] = state[4]

        # Stop once the rocket is back on the ground (skip first few steps so
        # we don't terminate immediately at launch where z=0)
        if i > 10 and state[1] <= 0.0:
            end_idx = i + 1
            break

    sl = slice(0, end_idx + 1)
    return {
        't':    t_hist[sl],
        'x':    x_hist[sl],
        'z':    z_hist[sl],
        'vx':   vx_hist[sl],
        'vz':   vz_hist[sl],
        'mass': mass_hist[sl],
    }


def make_open_loop_controls(params: RocketParams,
                             dt: float,
                             t_total: float,
                             gimbal_deg: float = 0.0) -> np.ndarray:
    """
    Build the simplest possible control sequence: full thrust for the entire
    burn duration, then zero thrust (coast).  Gimbal is constant throughout.

    This represents "open-loop" control — the sequence is decided entirely
    in advance, with NO knowledge of what happens during flight.  There is
    no mechanism to correct for disturbances; whatever the plan says is
    exactly what gets executed, regardless of where the rocket actually is.

    Parameters
    ----------
    params     : RocketParams
    dt         : timestep (s)
    t_total    : total simulation time budget (s) — flight may end early
    gimbal_deg : fixed gimbal angle (degrees) during the powered phase

    Returns
    -------
    controls : (N, 2) array of [thrust (N), gimbal (rad)]
    """
    n_steps  = int(t_total / dt)
    controls = np.zeros((n_steps, 2))     # default: thrust=0, gimbal=0

    n_burn = int(params.t_burn / dt)     # number of steps in the powered phase
    controls[:n_burn, 0] = params.T_max  # full thrust during burn
    controls[:n_burn, 1] = np.radians(gimbal_deg)   # fixed gimbal during burn

    return controls
