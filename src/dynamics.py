"""
2D rocket flight dynamics in a vertical plane.

STATE VECTOR  s = [x, z, vx, vz, mass]
  x    : horizontal position (m), positive East
  z    : altitude            (m), positive Up
  vx   : horizontal velocity (m/s)
  vz   : vertical velocity   (m/s)
  mass : current vehicle mass (kg), shrinks as propellant burns

CONTROL INPUTS  u = [thrust, gimbal]
  thrust : total thrust magnitude (N),  0 <= thrust <= T_max
  gimbal : thrust-vector angle from vertical (rad), |gimbal| <= gimbal_max
           positive gimbal tilts the thrust vector East (+x)

DISTURBANCE
  wind_x : constant horizontal wind speed (m/s)
           Wind enters through relative airspeed in the drag calculation,
           not as a separate "force" — this is the physically correct model.
"""

import numpy as np
from dataclasses import dataclass, field


@dataclass
class RocketParams:
    """
    Physical constants and vehicle parameters.

    Sized roughly like a mid-to-high-power model rocket (e.g., an L-class motor
    in a ~1.3 kg airframe) so the altitudes and flight times feel realistic.
    """
    # --- Vehicle ---
    mass_dry: float  = 1.0     # Structural + avionics mass, no propellant (kg)
    mass_prop: float = 0.3     # Initial propellant mass (kg)
    T_max: float     = 40.0    # Maximum thrust (N)
    isp: float       = 100.0   # Specific impulse (s) — how efficiently propellant
                                # is converted to thrust; higher = more efficient
    gimbal_max: float = np.radians(15.0)  # Max thrust-vector deflection (rad)

    # --- Aerodynamics ---
    Cd: float  = 0.5           # Drag coefficient (dimensionless); 0.5 is typical
                                # for a slender body at subsonic speeds
    A_ref: float = 0.004       # Reference area = cross-section area (m²); ~7 cm diam

    # --- Environment ---
    g: float     = 9.81        # Gravitational acceleration (m/s²)
    rho0: float  = 1.225       # Sea-level air density (kg/m³)
    H_scale: float = 8500.0    # Atmospheric scale height (m): density halves every
                                # ~5.9 km; 8500 m gives the standard ISA profile

    @property
    def mass_initial(self) -> float:
        """Total wet mass at launch (kg)."""
        return self.mass_dry + self.mass_prop

    @property
    def mdot_max(self) -> float:
        """
        Maximum mass-flow rate (kg/s) at full throttle.

        Derived from the rocket equation:  F = mdot * Isp * g0
        => mdot = F / (Isp * g0)

        Isp (specific impulse) is measured in seconds and represents how many
        seconds the engine can produce 1 N of thrust per kg of propellant.
        A higher Isp means the same thrust for less propellant burned.
        """
        return self.T_max / (self.isp * self.g)

    @property
    def t_burn(self) -> float:
        """Nominal burn duration at full throttle (s) = prop mass / mass-flow rate."""
        return self.mass_prop / self.mdot_max


def air_density(z: float, params: RocketParams) -> float:
    """
    Exponential (barometric) atmosphere model.

    rho(z) = rho0 * exp(-z / H_scale)

    This is the isothermal approximation to the US Standard Atmosphere and is
    accurate to within a few percent up to ~20 km — more than enough for a
    model rocket reaching a few km at most.
    """
    return params.rho0 * np.exp(-max(z, 0.0) / params.H_scale)


def rocket_derivatives(state: np.ndarray,
                       t: float,
                       control: np.ndarray,
                       params: RocketParams,
                       wind_x: float = 0.0) -> np.ndarray:
    """
    Equations of motion:  ds/dt = f(s, u, w)

    Returns the time-derivative of the state vector, given current state,
    control input, and wind disturbance.

    FORCES ACTING ON THE ROCKET
    ───────────────────────────
    1. Thrust   T  — controlled magnitude, controlled direction (gimbal angle)
    2. Drag     D  — opposes velocity RELATIVE TO AIR (not to ground!)
                     D = ½ρ Cd A v_rel²   [Bernoulli / drag-coefficient definition]
                     Scales with speed²: doubling airspeed → 4× the drag force.
    3. Gravity  W  — constant downward:  W = m·g

    Parameters
    ----------
    state   : [x, z, vx, vz, mass]
    t       : current time (s) — not explicitly used (autonomous system),
              kept here so this function satisfies the RK4 signature
    control : [thrust (N), gimbal (rad)]
    params  : RocketParams
    wind_x  : horizontal wind velocity (m/s), positive East
    """
    x, z, vx, vz, mass = state
    thrust, gimbal = control

    # Clamp controls to physical limits (prevents optimizer from cheating later)
    thrust = np.clip(thrust, 0.0, params.T_max)
    gimbal = np.clip(gimbal, -params.gimbal_max, params.gimbal_max)

    # ── Mass flow rate ───────────────────────────────────────────────────────
    # Rocket equation:  F = mdot · Isp · g0  =>  mdot = F / (Isp · g0)
    mdot = thrust / (params.isp * params.g)   # kg/s consumed (positive value)

    # ── Thrust vector ────────────────────────────────────────────────────────
    # gimbal is measured from the +z axis (vertical); positive tilts toward +x
    # Component form: Tx = T·sin(δ),  Tz = T·cos(δ)
    thrust_x = thrust * np.sin(gimbal)
    thrust_z = thrust * np.cos(gimbal)

    # ── Aerodynamic drag ─────────────────────────────────────────────────────
    # Drag depends on velocity RELATIVE TO THE AIR MASS, not to the ground.
    # A crosswind shifts that relative velocity, changing both magnitude and
    # direction of the drag force — this is how wind "pushes" the rocket.
    v_rel_x = vx - wind_x    # rocket velocity minus wind velocity (both in ground frame)
    v_rel_z = vz              # wind is purely horizontal, so vertical component unchanged

    speed_rel = np.sqrt(v_rel_x**2 + v_rel_z**2)

    if speed_rel > 1e-6:
        rho = air_density(z, params)
        # D = ½ · ρ · Cd · A · v_rel²
        drag_mag = 0.5 * rho * params.Cd * params.A_ref * speed_rel**2
        # Direction: unit vector opposing relative velocity
        drag_x = -drag_mag * (v_rel_x / speed_rel)
        drag_z = -drag_mag * (v_rel_z / speed_rel)
    else:
        drag_x = 0.0
        drag_z = 0.0

    # ── Newton's second law:  a = F_net / m ─────────────────────────────────
    ax = (thrust_x + drag_x) / mass
    az = (thrust_z + drag_z) / mass - params.g   # gravity subtracts from vertical

    # ── Assemble state derivative ─────────────────────────────────────────────
    return np.array([
        vx,     # dx/dt   = vx
        vz,     # dz/dt   = vz
        ax,     # dvx/dt  = net horizontal acceleration
        az,     # dvz/dt  = net vertical acceleration
        -mdot,  # dm/dt   = negative (mass decreases as propellant burns)
    ])


def rk4_step(state: np.ndarray,
             t: float,
             dt: float,
             control: np.ndarray,
             params: RocketParams,
             wind_x: float = 0.0) -> np.ndarray:
    """
    One step of the classic 4th-order Runge-Kutta integrator.

    RK4 samples the derivative at four points across the interval [t, t+dt]
    and combines them with weights (1/6, 1/3, 1/3, 1/6):

        k1 = f(t,       s)
        k2 = f(t+dt/2,  s + dt/2·k1)
        k3 = f(t+dt/2,  s + dt/2·k2)
        k4 = f(t+dt,    s + dt·k3)
        s_new = s + (dt/6)·(k1 + 2k2 + 2k3 + k4)

    Local error is O(dt⁵); global error O(dt⁴). With dt=0.05 s this is
    accurate enough that halving the timestep changes results by <0.01%.
    """
    k1 = rocket_derivatives(state,               t,          control, params, wind_x)
    k2 = rocket_derivatives(state + 0.5*dt*k1,  t + 0.5*dt, control, params, wind_x)
    k3 = rocket_derivatives(state + 0.5*dt*k2,  t + 0.5*dt, control, params, wind_x)
    k4 = rocket_derivatives(state +     dt*k3,  t +     dt, control, params, wind_x)

    return state + (dt / 6.0) * (k1 + 2*k2 + 2*k3 + k4)
