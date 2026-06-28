"""
LQR (Linear Quadratic Regulator) feedback controller.

WHAT LQR DOES
═════════════
LQR is a state-feedback controller.  Given a reference trajectory
(x_ref_k, u_ref_k), it computes the correction δu_k that minimises a
quadratic cost function over the remainder of the flight:

    J = Σ_{k} (δx_k^T Q δx_k + δu_k^T R δu_k) + δx_N^T Q_f δx_N

where:
    δx_k = x_est_k − x_ref_k     deviation of the EKF estimate from reference
    δu_k = u_k     − u_ref_k     deviation of the applied control from reference

    Q  : (n×n) state-error cost   — how much we penalise being off-reference
    R  : (m×m) control-effort cost— how much we penalise using large corrections
    Q_f: (n×n) terminal cost      — penalty on state error at the very last step

The optimal feedback law is linear:

    δu_k* = −K_k δx_k
    u_k   = clip( u_ref_k + δu_k*, physical limits )

K_k is the time-varying gain matrix, found by the backward Riccati sweep below.

CRITICAL NOTE: Q AND R NAMING CONFLICT WITH THE EKF
═════════════════════════════════════════════════════
The EKF also uses matrices called Q and R — for process noise covariance and
sensor noise covariance.  Those are completely different from the LQR Q and R
here.  Both pairs share the name by convention; context always disambiguates.

    EKF  Q : uncertainty in the vehicle's dynamics (m², m²/s², …)
    EKF  R : uncertainty in the sensors (m², m²/s², …)
    LQR  Q : penalty on STATE ERROR in the cost function (unitless weights)
    LQR  R : penalty on CONTROL EFFORT in the cost function (unitless weights)

WHY TIME-VARYING (FINITE-HORIZON) LQR?
═══════════════════════════════════════
Our rocket's dynamics change dramatically during flight: mass drops by ~23% as
propellant burns, which changes the thrust-to-weight ratio and the speed of the
vehicle's response.  A single "frozen" gain computed at one operating point would
be sub-optimal.  Instead we compute a separate gain K_k at each step k by:

  1. Linearising the dynamics around the reference point (x_ref_k, u_ref_k).
  2. Solving the Riccati equation BACKWARDS from the terminal time N to step 0.
  3. Storing K_k for all k.  At runtime, look up K for the current timestep.

This is the standard finite-horizon discrete-time LQR solution and is optimal
for the locally-linearised system.

BACKWARD RICCATI RECURSION
════════════════════════════
Start with P_N = Q_f (terminal cost matrix), then sweep backwards:

    For k = N−1, N−2, …, 0:

      K_k = (R + B_k^T P_{k+1} B_k)^{-1} B_k^T P_{k+1} A_k     ← gain

      P_k = Q + A_k^T P_{k+1} A_k − A_k^T P_{k+1} B_k K_k      ← cost-to-go
          = Q + (A_k − B_k K_k)^T P_{k+1} (A_k − B_k K_k)
              + K_k^T R K_k                                       ← (symmetric form)

    where:
      A_k = ∂x_{k+1}/∂x_k |_{ref}   discrete-time state Jacobian (5×5)
      B_k = ∂x_{k+1}/∂u_k |_{ref}   discrete-time control Jacobian (5×2)

Both Jacobians are computed numerically by central finite differences, exactly
as the EKF computes A_k in its predict step — but now we also need B_k.

TUNING Q AND R (BRYSON'S RULE)
═══════════════════════════════
Bryson's rule: set each diagonal entry as 1/(max acceptable deviation)².

    Q[i,i] = 1 / σ_i²   where σ_i is the largest tolerable deviation in state[i]
    R[j,j] = 1 / Δu_j²  where Δu_j is the largest tolerable control change

This puts heterogeneous quantities (metres, m/s, Newtons, radians) on a common
dimensionless scale, so the cost function is balanced and the Riccati equation
is well-conditioned.
"""

import numpy as np
from typing import Optional

from .dynamics import RocketParams, rk4_step


# ── Discrete-time Jacobians (central finite differences) ──────────────────────

def _state_jacobian(state: np.ndarray,
                    control: np.ndarray,
                    params: RocketParams,
                    dt: float) -> np.ndarray:
    """
    A_k = ∂x_{k+1}/∂x_k evaluated at (state, control).

    Column i answers: "if state[i] increases by ε, how does the NEXT state
    change?"  Same computation the EKF uses in its predict step.

    Uses the nominal (wind-free) dynamics model; the LQR doesn't model wind
    explicitly — that's what feedback is for.
    """
    h = 1e-4
    n = len(state)
    A = np.zeros((n, n))
    for i in range(n):
        xp = state.copy(); xp[i] += h
        xm = state.copy(); xm[i] -= h
        A[:, i] = (rk4_step(xp, 0.0, dt, control, params, wind_x=0.0)
                   - rk4_step(xm, 0.0, dt, control, params, wind_x=0.0)) / (2.0 * h)
    return A


def _control_jacobian(state: np.ndarray,
                      control: np.ndarray,
                      params: RocketParams,
                      dt: float) -> np.ndarray:
    """
    B_k = ∂x_{k+1}/∂u_k evaluated at (state, control).

    Column j answers: "if control[j] increases by ε, how does the NEXT state
    change?"  This is NEW in Phase 4 — the EKF only needed A, not B.

    During coast (thrust = 0), the gimbal has no effect, so B ≈ 0 for the
    gimbal column.  The Riccati recursion handles this automatically: K → 0
    during coast because B → 0, so the controller correctly does nothing when
    there is no thrust to vector.
    """
    h = 1e-4
    n = len(state)
    m = len(control)
    B = np.zeros((n, m))
    for j in range(m):
        up = control.copy(); up[j] += h
        um = control.copy(); um[j] -= h
        B[:, j] = (rk4_step(state, 0.0, dt, up, params, wind_x=0.0)
                   - rk4_step(state, 0.0, dt, um, params, wind_x=0.0)) / (2.0 * h)
    return B


# ── LQR Controller ────────────────────────────────────────────────────────────

class LQRController:
    """
    Time-varying finite-horizon LQR tracking a pre-computed reference trajectory.

    __init__ pre-computes K_k for every step along the reference (offline, once).
    compute_control() is called at each step of the live simulation (online, fast).
    """

    def __init__(self,
                 params: RocketParams,
                 ref_states: np.ndarray,
                 ref_controls: np.ndarray,
                 dt: float,
                 Q: np.ndarray,
                 R: np.ndarray,
                 Q_f: Optional[np.ndarray] = None):
        """
        Parameters
        ----------
        params        : vehicle parameters (for RK4 and physical limits)
        ref_states    : (N+1, 5) reference state trajectory at fine-dt resolution
                        ref_states[k] = [x, z, vx, vz, mass] at timestep k
        ref_controls  : (N, 2) reference control sequence at fine-dt resolution
                        ref_controls[k] = [thrust, gimbal] applied during step k
        dt            : integration timestep (s)
        Q             : (5, 5) state-error cost matrix (LQR Q, NOT EKF Q)
        R             : (2, 2) control-effort cost matrix (LQR R, NOT EKF R)
        Q_f           : (5, 5) terminal state cost; defaults to Q if None
        """
        self.params       = params
        self.ref_states   = ref_states    # shape (N+1, 5)
        self.ref_controls = ref_controls  # shape (N, 2)
        self.dt           = dt

        N = len(ref_controls)   # number of control steps
        n = 5                   # state dimension: [x, z, vx, vz, mass]
        m = 2                   # control dimension: [thrust, gimbal]

        Q_f = Q_f if Q_f is not None else Q.copy()

        # ── Step 1: Linearise dynamics along the reference trajectory ──────────
        # A_list[k], B_list[k] are the discrete-time Jacobians at step k.
        print("  LQR: linearising along reference trajectory ...")
        A_list = np.zeros((N, n, n))
        B_list = np.zeros((N, n, m))
        for k in range(N):
            A_list[k] = _state_jacobian(ref_states[k],   ref_controls[k], params, dt)
            B_list[k] = _control_jacobian(ref_states[k], ref_controls[k], params, dt)

        # ── Step 2: Backward Riccati sweep ────────────────────────────────────
        # Starting from the terminal cost P_N = Q_f, sweep backwards to k = 0.
        # At each step we compute the optimal gain K_k and the cost-to-go P_k.
        print("  LQR: running backward Riccati sweep ...")
        K_list = np.zeros((N, m, n))
        P = Q_f.copy().astype(float)

        for k in range(N - 1, -1, -1):
            Ak = A_list[k]   # (5×5) state Jacobian at step k
            Bk = B_list[k]   # (5×2) control Jacobian at step k

            # BtP = B_k^T P_{k+1}  — computed once, used twice below
            BtP = Bk.T @ P                        # (2×5)

            # Solve for K_k: (R + B^T P B) K_k = B^T P A
            # Using np.linalg.solve rather than forming the inverse explicitly
            # is more numerically stable.  The matrix (R + BtP @ Bk) is 2×2
            # here, so both approaches are fine, but solve is good practice.
            M = R + BtP @ Bk                       # (2×2): R + B^T P_{k+1} B
            K_list[k] = np.linalg.solve(M, BtP @ Ak)   # (2×5): K_k

            # Riccati recursion — CORRECT form:
            #   P_k = Q + A^T P A - A^T P B K
            #
            # Equivalently (symmetric form, numerically robust):
            #   P_k = Q + (A − BK)^T P (A − BK) + K^T R K
            #
            # The closed-loop system matrix A_cl = A − B K shows how the
            # state evolves under optimal feedback.  K^T R K adds the
            # (quadratic) control cost actually incurred by the optimal u*.
            #
            # Common mistake: Q + A^T (P − P B K) A expands to
            #   Q + A^T P A − A^T P B K A   ← wrong extra A factor.
            A_cl = Ak - Bk @ K_list[k]
            P = Q + A_cl.T @ P @ A_cl + K_list[k].T @ R @ K_list[k]
            P = 0.5 * (P + P.T)   # symmetrise to prevent floating-point drift

        self._K = K_list    # (N, 2, 5)
        self._N = N
        print(f"  LQR: done — {N} time-varying gain matrices computed.")

    # ── Online control computation ────────────────────────────────────────────

    def compute_control(self, step: int, x_est: np.ndarray) -> np.ndarray:
        """
        Compute the corrected control input at timestep `step`.

        CONTROL LAW:
            δx   = x_est − x_ref[k]         state deviation from reference
            δu   = −K[k] @ δx               LQR correction
            u    = clip( u_ref[k] + δu )     total control, clipped to limits

        Parameters
        ----------
        step  : current simulation step index (0-based)
        x_est : current EKF state estimate, shape (5,)

        Returns
        -------
        u : (2,) array [thrust (N), gimbal (rad)], clipped to physical limits
        """
        # Clamp step index — if the actual flight runs longer than the reference,
        # keep applying the last computed gain rather than indexing out of bounds.
        k = min(step, self._N - 1)

        x_ref = self.ref_states[k]     # reference state at this step
        u_ref = self.ref_controls[k]   # reference control at this step
        K_k   = self._K[k]             # (2×5) gain matrix at this step

        # State deviation: how far the estimate is from the reference
        delta_x = x_est - x_ref

        # LQR correction: steer deviation back toward zero
        # δu = −K_k δx  (the negative sign makes this stabilising: positive
        # error → negative correction → pulls state back toward reference)
        u = u_ref - K_k @ delta_x

        # Clip to physical limits — the LQR math is unconstrained; we enforce
        # hardware limits here.  The clipping is a mild approximation; if the
        # correction demand is often hitting the limits, Q/R should be retuned.
        u[0] = np.clip(u[0], 0.0,             self.params.T_max)
        u[1] = np.clip(u[1], -self.params.gimbal_max, self.params.gimbal_max)

        return u
