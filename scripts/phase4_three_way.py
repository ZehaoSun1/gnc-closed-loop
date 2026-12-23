"""
Phase 4, three ways (Dec 2026).

Reruns the Phase 4 crosswind case (5 m/s, seed 42, same reference plan) with
three versions of the loop and prints what each one does:

  wind-blind EKF    : the EKF's wind state frozen at zero (the original bug)
  wind-learning EKF : the Phase 4 closed loop, unchanged
  true state        : the LQR is fed the true state instead of the estimate

Note: the Phase 4 reference is planned WITH the 5 m/s wind, so the true-state
run simply follows the reference. For a fair comparison with the reference
planned without wind, see phase5_estimator_vs_controller.py.

Run with:  python scripts/phase4_three_way.py
"""
import os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = open(os.path.join(HERE, "phase4_closed_loop.py"), encoding="utf-8").read()
g = {"__file__": os.path.join(HERE, "phase4_closed_loop.py"), "__name__": "three_way"}
exec(compile(SRC.split("# ── Step 6")[0], "phase4_setup", "exec"), g)

EKF, rk4_step, generate_measurements = g["EKF"], g["rk4_step"], g["generate_measurements"]
params, sp, dt, N_ref = g["params"], g["sp"], g["dt"], g["N_ref"]
WIND_X, X_TARGET, RNG_SEED, controller = g["WIND_X"], g["X_TARGET"], g["RNG_SEED"], g["controller"]
ref_gimbal = g["ref_controls"][:, 1]


def run(mode):
    rng = np.random.default_rng(RNG_SEED)
    state = np.array([0., 0., 0., 0., params.mass_initial])
    wind_var = 0.0 if mode == "wind-blind EKF" else 25.0
    ekf = EKF(params=params, sp=sp, dt=dt,
              initial_state=np.array([0., 0., 0., 0., params.mass_initial, 0.]),
              initial_P=np.diag([0.1, 0.1, 0.5, 0.5, 1e-4, wind_var]))
    if mode == "wind-blind EKF":
        ekf.Q[5, 5] = 0.0
    t, log = 0.0, []
    for i in range(N_ref):
        u = controller.compute_control(i, state if mode == "true state" else ekf.state[:5])
        ekf.predict(u)
        state = rk4_step(state, t, dt, u, params, wind_x=WIND_X)
        state[4] = max(state[4], params.mass_dry)
        meas = generate_measurements(state, u, params, sp, rng, step=i, dt=dt, wind_x=WIND_X)
        if "gps" in meas:
            ekf.update_gps(meas["gps"])
        if "baro" in meas:
            ekf.update_baro(meas["baro"])
        ekf.update_accel(meas["accel"], u)
        t += dt
        log.append((t, state[2], ekf.state[2], ekf.state[5], u[1], ref_gimbal[min(i, len(ref_gimbal) - 1)]))
        if i > 10 and state[1] <= 0.0:
            break
    log = np.array(log)
    burning = np.where(np.abs(log[:, 4]) > 1e-6)[0]
    end_burn = burning[burning < np.argmax(log[:, 0] > 4.0) + 60][-1]   # last powered step
    k = int(np.argmax(np.abs(log[:end_burn + 1, 4])))
    print(f"{mode:18s} miss {state[0] - X_TARGET:+6.1f} m | at end of burn (t = {log[end_burn, 0]:.2f} s): "
          f"vx estimate error {log[end_burn, 2] - log[end_burn, 1]:+5.2f} m/s, wind estimate {log[end_burn, 3]:.2f} m/s | "
          f"peak gimbal {np.degrees(log[k, 4]):+5.1f} deg vs plan {np.degrees(log[k, 5]):+5.2f} deg | "
          f"wind estimate at landing {log[-1, 3]:.2f} m/s")


print()
for m in ["wind-blind EKF", "wind-learning EKF", "true state"]:
    run(m)

# The same plan with no steering, and how hard the controller reacts to a speed error.
free = g["run_simulation"](params, g["opt_ctrl_wind_fine"], dt=dt, wind_x=WIND_X)
print(f"{'plan, no steering':18s} miss {free['x'][-1] - X_TARGET:+6.1f} m")
for sec in (1.0, 5.0, 5.95):
    gain = np.degrees(abs(controller._K[int(round(sec / dt)), 1, 2]))
    print(f"controller response at t = {sec:.2f} s: {gain:.1f} deg of gimbal per 1 m/s of speed error")
