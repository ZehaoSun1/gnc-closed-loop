"""
Extended Kalman Filter (EKF) for rocket state estimation.

This implements the "Navigation" layer of the GNC system: given noisy sensor
measurements, produce the best possible real-time estimate of the true state.

WHY AN EKF AND NOT A PLAIN KALMAN FILTER?
══════════════════════════════════════════
A plain Kalman filter requires that both the dynamics and the measurement
models are linear:  x_{k+1} = A x_k + B u_k + w_k.
Our rocket dynamics are nonlinear: drag is quadratic in velocity, mass appears
in the denominator of acceleration, and air density is exponential in altitude.
The EKF handles nonlinearity by *linearizing* those models about the current
best estimate at each timestep — it applies standard Kalman equations to the
locally linear approximation.

EKF ALGORITHM (two steps per timestep)
═══════════════════════════════════════
PREDICT — propagate estimate forward through the dynamics:

  x̂_{k|k-1}  = f(x̂_{k-1|k-1}, u_k)          nonlinear; use RK4
  P_{k|k-1}   = F_k P_{k-1|k-1} F_k^T + Q     covariance prediction
  F_k = ∂f/∂x |_{x̂_{k-1}}                     Jacobian of dynamics (numerical)

The Jacobian F_k tells us how a small error in the current estimate propagates
to an error in the next estimate.  Computed by finite differences here.

UPDATE — correct the prediction using a fresh sensor measurement z:

  ν          = z - h(x̂_{k|k-1})               innovation: what we saw vs. predicted
  S          = H_k P_{k|k-1} H_k^T + R         innovation covariance
  K          = P_{k|k-1} H_k^T S^{-1}          Kalman gain
  x̂_{k|k}   = x̂_{k|k-1} + K ν                corrected estimate
  P_{k|k}    = (I - KH) P_{k|k-1} (I - KH)^T + K R K^T    (Joseph form)

The Joseph form is algebraically equivalent to P = (I-KH)P but is symmetric
by construction, preventing covariance matrices from becoming non-positive-
definite due to floating-point accumulation.

SENSORS (three types, different rates and noise levels)
═══════════════════════════════════════════════════════
GPS         : measures [x, z] directly; slow (1 Hz) and noisy (σ ≈ 3 m)
Barometer   : measures z; faster (10 Hz) and more accurate vertically (σ ≈ 1 m)
Accelerometer: measures specific force [a_x, a_z + g]; fast (every step, 20 Hz)
               "Specific force" = non-gravitational acceleration (what the
               structure feels).  Gravity is a body force that acts equally on
               every atom; it produces no internal stress and is not sensed.

WIND-AUGMENTED STATE (Phase 4 fix)
═══════════════════════════════════
State vector: [x, z, vx, vz, mass, wind_x]

Adding wind_x as a 6th state lets the EKF learn the wind in flight.  The
mechanism: drag depends on (vx − wind_x).  With wind_x unknown, every
accelerometer step produces a residual whose sign and magnitude encode the
wind.  Random noise averages to zero; a constant wind does not — after ~20–50
steps the EKF's wind posterior converges toward the true value.

The wind dynamics model is  wind_x_{k+1} = wind_x_k  (constant wind),
with small process noise to allow slow tracking.  This gives F[5,5] = 1 and
zeros elsewhere in row/column 5 of the state Jacobian — except for the column
∂f_{phys}/∂wind_x which the accelerometer Jacobian also encodes.

IMPORTANT — Q/R NAMING CONFLICT WITH LQR (Phase 4)
════════════════════════════════════════════════════
The LQR controller uses Q and R matrices to weight state error vs. control
effort.  The EKF uses Q and R matrices for process noise vs. sensor noise.
These are COMPLETELY DIFFERENT quantities despite sharing the same names —
a common point of confusion in GNC systems.  Context always disambiguates them.

  EKF Q : covariance of unmodeled forces acting on the vehicle (m²/s², kg², …)
  EKF R : covariance of sensor noise (m², m²/s², …)
  LQR Q : penalty on state error in the control cost function (unitless weights)
  LQR R : penalty on control effort in the control cost function (unitless weights)
"""

import numpy as np
from dataclasses import dataclass
from .dynamics import RocketParams, rocket_derivatives, rk4_step, air_density


# ── Sensor specifications ─────────────────────────────────────────────────────

@dataclass
class SensorParams:
    """
    Noise levels and update rates for each sensor.

    Specs are loosely based on what a real high-power model rocket avionics
    bay would carry: a u-blox GPS module, a BMP390 barometer, and an ICM-42688
    IMU — all commonly used in the hobby rocketry community.
    """
    # GPS (u-blox M10 class)
    gps_pos_std: float = 3.0      # 1-sigma horizontal/vertical position noise (m)
    gps_rate_hz: float = 1.0      # GPS fix rate (Hz) — slow due to cold-sky Doppler loss

    # Barometer (BMP390 class)
    baro_alt_std: float = 1.0     # 1-sigma altitude noise (m) — better than GPS vertically
    baro_rate_hz: float = 10.0    # Barometer sample rate (Hz)

    # Accelerometer (ICM-42688 class)
    accel_std: float = 0.5        # 1-sigma specific-force noise (m/s² per axis)
    # Accelerometer fires at the same rate as the integration timestep (set in EKF)


# ── Measurement generation (simulates what the sensors actually read) ─────────

def _specific_force(state: np.ndarray,
                    control: np.ndarray,
                    params: RocketParams,
                    wind_x: float = 0.0) -> np.ndarray:
    """
    True accelerometer reading (specific force = non-gravitational accel).

    The derivatives vector gives dvx/dt and dvz/dt which include gravity.
    We recover the non-gravitational part by adding gravity back to dvz/dt.
      a_x_nongrav = dvx/dt          (gravity has no horizontal component)
      a_z_nongrav = dvz/dt + g      (subtract the −g that dynamics includes)

    state must be the 5-element physics state [x, z, vx, vz, mass].
    """
    d = rocket_derivatives(state, 0.0, control, params, wind_x)
    return np.array([d[2], d[3] + params.g])


def generate_measurements(true_state: np.ndarray,
                          control: np.ndarray,
                          params: RocketParams,
                          sp: SensorParams,
                          rng: np.random.Generator,
                          step: int,
                          dt: float,
                          wind_x: float = 0.0) -> dict:
    """
    Produce simulated noisy sensor readings for one timestep.

    Returns a dict with keys:
      'accel'  : (2,) array [ax_nongrav, az_nongrav] (m/s²) — always present
      'baro'   : scalar altitude (m)                          — if baro fires this step
      'gps'    : (2,) array [x, z] (m)                       — if GPS fires this step

    The 'fires' logic converts Hz rates to step counts using the integration dt.
    true_state is the 5-element physics state [x, z, vx, vz, mass].
    """
    measurements = {}

    # Accelerometer fires every timestep
    sf_true = _specific_force(true_state, control, params, wind_x)
    measurements['accel'] = sf_true + rng.normal(0.0, sp.accel_std, 2)

    # Barometer fires every int(1 / (baro_rate_hz * dt)) steps
    baro_period = max(1, int(round(1.0 / (sp.baro_rate_hz * dt))))
    if step % baro_period == 0:
        measurements['baro'] = true_state[1] + rng.normal(0.0, sp.baro_alt_std)

    # GPS fires every int(1 / (gps_rate_hz * dt)) steps
    gps_period = max(1, int(round(1.0 / (sp.gps_rate_hz * dt))))
    if step % gps_period == 0:
        measurements['gps'] = true_state[:2] + rng.normal(0.0, sp.gps_pos_std, 2)

    return measurements


# ── EKF ──────────────────────────────────────────────────────────────────────

class EKF:
    """
    Extended Kalman Filter for 2D rocket state estimation with wind learning.

    State vector: [x, z, vx, vz, mass, wind_x]
      x, z, vx, vz, mass : standard 5-DOF physics state
      wind_x              : estimated horizontal wind speed (m/s), learned in flight

    The filter operates in discrete time, stepping with the integration timestep.
    Sensor updates are applied at their own (lower) rates.

    Wind is modelled as a constant: wind_x_{k+1} = wind_x_k + noise.
    The accelerometer residual pattern (consistent bias from drag mismatch) is
    what drives the wind estimate to converge toward the true wind value.
    """

    def __init__(self,
                 params: RocketParams,
                 sp: SensorParams,
                 dt: float,
                 initial_state: np.ndarray,
                 initial_P: np.ndarray):
        """
        Parameters
        ----------
        params        : vehicle parameters (same as dynamics model)
        sp            : sensor noise specifications
        dt            : integration timestep (s)
        initial_state : state estimate at t=0, shape (6,) — [x,z,vx,vz,mass,wind_x]
        initial_P     : initial state covariance matrix, shape (6, 6)
        """
        self.params = params
        self.sp     = sp
        self.dt     = dt

        self.state = initial_state.copy().astype(float)
        self.P     = initial_P.copy().astype(float)

        # Process noise covariance Q (discrete-time), shape (6, 6).
        # Represents uncertainty in the dynamics that the filter doesn't model.
        # Larger Q → filter trusts measurements more; smaller Q → trusts dynamics more.
        # Units along diagonal: [m², m², (m/s)², (m/s)², kg², (m/s)²]
        q_pos  = 0.05**2    # 5 cm position noise per step
        q_vel  = 0.20**2    # 20 cm/s velocity noise per step (turbulence, etc.)
        q_mass = 5e-5**2    # tiny mass noise per step (thrust variation)
        q_wind = 0.1**2     # 10 cm/s wind noise per step (slow variation model)
        self.Q = np.diag([q_pos, q_pos, q_vel, q_vel, q_mass, q_wind])

        # Measurement noise covariances (constant)
        self.R_accel = np.eye(2)  * sp.accel_std**2
        self.R_baro  = np.array([[sp.baro_alt_std**2]])
        self.R_gps   = np.eye(2)  * sp.gps_pos_std**2

    # ── Dynamics Jacobian (numerical, 6×6) ───────────────────────────────────

    def _dynamics_jacobian(self, state: np.ndarray,
                           control: np.ndarray) -> np.ndarray:
        """
        Jacobian F_k = ∂x_{k+1}/∂x_k  (6×6) via central finite differences.

        The 6×6 structure:
          Columns 0–4 : ∂(physics_next)/∂(physics_state)  — same as before,
                        but now computed using the estimated wind
          Column 5    : ∂(physics_next)/∂wind_x — HOW wind changes the next
                        physics state (through drag); this is the new coupling
          Row 5       : [0, 0, 0, 0, 0, 1] — wind propagates as identity
        """
        h = 1e-4
        n = len(state)          # 6
        F = np.zeros((n, n))
        wind_est = state[5]

        # Columns 0–4: perturb each physics-state component, wind held fixed
        for i in range(5):
            x_p = state.copy(); x_p[i] += h
            x_m = state.copy(); x_m[i] -= h

            f_p = np.zeros(n)
            f_m = np.zeros(n)
            f_p[:5] = rk4_step(x_p[:5], 0.0, self.dt, control, self.params, wind_x=wind_est)
            f_m[:5] = rk4_step(x_m[:5], 0.0, self.dt, control, self.params, wind_x=wind_est)
            # Wind propagates unchanged: f[5] = state[5] (unaffected by physics perturbation)
            f_p[5] = wind_est
            f_m[5] = wind_est

            F[:, i] = (f_p - f_m) / (2 * h)

        # Column 5: perturb wind_x, physics state held fixed
        # This column captures how drag changes alter the next physics state
        phys = state[:5]
        f_p = np.zeros(n)
        f_m = np.zeros(n)
        f_p[:5] = rk4_step(phys, 0.0, self.dt, control, self.params, wind_x=wind_est + h)
        f_m[:5] = rk4_step(phys, 0.0, self.dt, control, self.params, wind_x=wind_est - h)
        # Wind next = wind perturbed (identity propagation)
        f_p[5] = wind_est + h
        f_m[5] = wind_est - h

        F[:, 5] = (f_p - f_m) / (2 * h)
        # F[5, 5] = 1.0 automatically from the line above

        return F

    # ── Accelerometer Jacobian (numerical, 2×6) ──────────────────────────────

    def _accel_jacobian(self, state: np.ndarray,
                        control: np.ndarray) -> np.ndarray:
        """
        Jacobian H_acc = ∂h_acc/∂x  (2×6) via central finite differences.

        Column 5 (∂h_acc/∂wind_x) is the key new entry: it tells the Kalman
        gain how much the predicted accelerometer reading changes when wind_x
        changes.  This is what routes the accelerometer residual to the wind
        state update during each EKF step.
        """
        h = 1e-4
        n = len(state)   # 6
        H = np.zeros((2, n))
        wind_est = state[5]

        # Columns 0–4: perturb physics state, wind held fixed
        for i in range(5):
            x_p = state.copy(); x_p[i] += h
            x_m = state.copy(); x_m[i] -= h
            H[:, i] = (_specific_force(x_p[:5], control, self.params, wind_x=wind_est)
                       - _specific_force(x_m[:5], control, self.params, wind_x=wind_est)) / (2 * h)

        # Column 5: perturb wind_x, physics state held fixed
        phys = state[:5]
        H[:, 5] = (_specific_force(phys, control, self.params, wind_x=wind_est + h)
                   - _specific_force(phys, control, self.params, wind_x=wind_est - h)) / (2 * h)

        return H

    # ── Core Kalman update ────────────────────────────────────────────────────

    def _kalman_update(self, z: np.ndarray, H: np.ndarray, R: np.ndarray) -> None:
        """
        Generic Kalman measurement update (linear measurement model).

        ν = z − H x̂                        (innovation: actual minus predicted)
        S = H P H^T + R                     (innovation covariance)
        K = P H^T S^{-1}                    (Kalman gain: how much to trust ν)
        x̂ ← x̂ + K ν                       (correct the estimate)
        P ← (I−KH) P (I−KH)^T + K R K^T   (Joseph form — numerically stable)

        The Kalman gain K trades off P (estimate uncertainty) against R (sensor
        noise): high P → large K → trust the sensor more; high R → small K →
        trust the prior prediction more.
        """
        n   = len(self.state)
        nu  = z - H @ self.state                    # innovation
        S   = H @ self.P @ H.T + R                  # innovation covariance
        K   = self.P @ H.T @ np.linalg.inv(S)       # Kalman gain

        self.state = self.state + K @ nu             # state correction

        # Joseph form covariance update (numerically stable; preserves symmetry)
        I_KH = np.eye(n) - K @ H
        self.P = I_KH @ self.P @ I_KH.T + K @ R @ K.T
        # Symmetrize to counter floating-point drift
        self.P = 0.5 * (self.P + self.P.T)

    # ── EKF prediction step ───────────────────────────────────────────────────

    def predict(self, control: np.ndarray) -> None:
        """
        EKF prediction step: propagate state and covariance through dynamics.

        The physics state [x,z,vx,vz,mass] is propagated using the EKF's
        current wind estimate (state[5]) — this is what was missing before.
        Wind propagates as the identity: wind_x_{k+1} = wind_x_k.

        With wind in the state, the covariance prediction (F_k P F_k^T + Q)
        now builds cross-covariance between wind_x and the physics states.
        That cross-covariance is what allows GPS position residuals to
        indirectly update the wind estimate over time.
        """
        # Enforce mass floor: filter can't predict negative propellant
        if self.state[4] <= self.params.mass_dry:
            ctrl_for_predict = np.array([0.0, control[1]])
            self.state[4] = self.params.mass_dry
        else:
            ctrl_for_predict = control

        wind_est = self.state[5]

        # Linearize full 6×6 dynamics around current estimate
        Fk = self._dynamics_jacobian(self.state, ctrl_for_predict)

        # Propagate physics state using current wind estimate (nonlinear step)
        self.state[:5] = rk4_step(
            self.state[:5], 0.0, self.dt,
            ctrl_for_predict, self.params, wind_x=wind_est
        )
        # Wind propagates unchanged: state[5] = wind_est (already in place)

        # Propagate covariance (linear approximation via 6×6 Jacobian)
        # P_{k|k-1} = F_k P_{k-1|k-1} F_k^T + Q
        self.P = Fk @ self.P @ Fk.T + self.Q
        self.P = 0.5 * (self.P + self.P.T)   # keep symmetric

    # ── EKF measurement update steps ─────────────────────────────────────────

    def update_gps(self, z_gps: np.ndarray) -> None:
        """
        GPS update: z = [x, z_pos] measured directly.
        H_gps is the 2×6 matrix that picks x and z from the state vector.
        Wind (column 5) is zero: GPS does not directly observe wind.
        The cross-covariance P[wind_x, x] built up during predict() lets GPS
        residuals indirectly update the wind estimate over multiple steps.
        """
        n = len(self.state)   # 6
        H = np.zeros((2, n))
        H[0, 0] = 1.0   # measured x = state[0]
        H[1, 1] = 1.0   # measured z = state[1]
        self._kalman_update(z_gps, H, self.R_gps)

    def update_baro(self, z_baro: float) -> None:
        """
        Barometer update: z = altitude only (single scalar measurement).
        H_baro is 1×6; picks state[1] (altitude), zero for wind column.
        """
        n = len(self.state)   # 6
        H = np.zeros((1, n))
        H[0, 1] = 1.0   # measured z = state[1]
        self._kalman_update(np.array([z_baro]), H, self.R_baro)

    def update_accel(self, z_accel: np.ndarray, control: np.ndarray) -> None:
        """
        Accelerometer update: z = [a_x_nongrav, a_z_nongrav] specific force.

        This is where wind learning happens.  The predicted specific force now
        uses state[5] as wind_x, so the innovation (z - h_pred) reflects only
        the part of drag the filter hasn't yet attributed to wind.  Over many
        steps, the Kalman gain for wind_x (K[5, :]) drives state[5] toward the
        true wind.

        H_acc is 2×6; the new column 5 = ∂(specific_force)/∂wind_x ≠ 0.
        """
        # Predicted specific force uses the EKF's current wind estimate
        h_pred = _specific_force(self.state[:5], control, self.params,
                                 wind_x=self.state[5])
        H  = self._accel_jacobian(self.state, control)
        nu = z_accel - h_pred

        n   = len(self.state)
        S   = H @ self.P @ H.T + self.R_accel
        K   = self.P @ H.T @ np.linalg.inv(S)
        self.state = self.state + K @ nu
        I_KH = np.eye(n) - K @ H
        self.P = I_KH @ self.P @ I_KH.T + K @ self.R_accel @ K.T
        self.P = 0.5 * (self.P + self.P.T)

    # ── Convenience properties ────────────────────────────────────────────────

    @property
    def std(self) -> np.ndarray:
        """1-sigma uncertainty for each state component (sqrt of diagonal of P)."""
        return np.sqrt(np.maximum(np.diag(self.P), 0.0))
