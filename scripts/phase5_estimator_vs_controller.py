"""
Estimator vs. controller: how much of the closed-loop miss comes from each.

Reruns the Phase 5 Monte Carlo (same 300 wind and thrust draws, same sensor
seeds, same no-wind reference plan) with three versions of the loop:

  wind-blind EKF    : the EKF's wind state frozen at zero (the Phase 4 bug)
  wind-learning EKF : the Phase 5 closed loop, unchanged
  true state        : the LQR is fed the true state, so estimation error is zero

The true-state run is the best this LQR can do. Whatever it still misses is
the controller's limit, not the estimator's.

Run with:  python scripts/phase5_estimator_vs_controller.py
     or :  python scripts/phase5_estimator_vs_controller.py data/alternate_plans/plan_b.csv
           to repeat it with a different flight plan as the reference
"""
import os
import sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = open(os.path.join(HERE, "phase5_monte_carlo.py"), encoding="utf-8").read()
SETUP = SRC.split("# ── Step 2: Monte Carlo loop")[0]
if len(sys.argv) > 1:
    PLAN = 'load_or_optimize(prob, u0, "nowind")'
    assert SETUP.count(PLAN) == 1
    SETUP = SETUP.replace(PLAN, f"load_plan(prob, {os.path.abspath(sys.argv[1])!r})")
    SETUP = SETUP.replace("import TrajProblem, load_or_optimize,", "import TrajProblem, load_plan,")

ORIG_P = "initial_P=np.diag([0.1, 0.1, 0.5, 0.5, 1e-4, 25.0]),\n    )\n"
BLIND_P = "initial_P=np.diag([0.1, 0.1, 0.5, 0.5, 1e-4, 0.0]),\n    )\n    ekf.Q[5, 5] = 0.0\n"
ORIG_U = "u = controller.compute_control(i, ekf.state[:5])"
TRUE_U = "u = controller.compute_control(i, state_true)"
assert SETUP.count(ORIG_P) == 1 and SETUP.count(ORIG_U) == 1

VARIANTS = {
    "wind-blind EKF": SETUP.replace(ORIG_P, BLIND_P),
    "wind-learning EKF": SETUP,
    "true state": SETUP.replace(ORIG_U, TRUE_U),
}

results = {}
for name, code in VARIANTS.items():
    g = {"__file__": os.path.join(HERE, "phase5_monte_carlo.py"), "__name__": "variant"}
    exec(compile(code, name, "exec"), g)
    rng_mc = np.random.default_rng(0)            # same draws as Phase 5
    winds = rng_mc.normal(0.0, g["WIND_STD"], g["N_MC"])
    tfacs = np.clip(rng_mc.normal(1.0, g["THRUST_STD"], g["N_MC"]),
                    1.0 - g["THRUST_CLIP"], 1.0 + g["THRUST_CLIP"])
    miss = np.zeros(g["N_MC"])
    miss_ol = np.zeros(g["N_MC"])
    for run in range(g["N_MC"]):
        tp = g["dataclasses"].replace(g["params"], T_max=g["params"].T_max * tfacs[run])
        miss[run] = g["run_closed_loop_miss"](tp, tfacs[run], winds[run], 1000 + run)
        if name == "true state":
            miss_ol[run] = g["run_open_loop_miss"](
                g["scale_thrust"](g["opt_ctrl_fine"], tfacs[run]), tp, winds[run])
    results[name] = miss
    if name == "true state":
        results["optimized plan, no feedback"] = miss_ol

print("\n" + "=" * 65)
print(f"  Mean |miss| over {len(miss)} runs (same draws as Phase 5)")
print("=" * 65)
NAMES = ["optimized plan, no feedback", "wind-blind EKF", "wind-learning EKF", "true state"]
for name in NAMES:
    a = np.abs(results[name])
    print(f"  {name:28s}: mean {a.mean():6.1f} m   median {np.median(a):6.1f} m   "
          f"within 50 m {100 * (a <= 50).mean():5.1f}%")

# Every version flies the same 300 winds, thrusts and sensor seeds, so compare
# them run by run. 95% intervals: resample the 300 paired differences 10,000 times.
rng = np.random.default_rng(1)
pick = rng.integers(0, len(miss), (10_000, len(miss)))
print("\n  Paired difference in |miss| (95% interval)")
for a, b in (("wind-blind EKF", NAMES[0]), ("wind-learning EKF", NAMES[0]), ("wind-learning EKF", "true state")):
    d = np.abs(results[a]) - np.abs(results[b])
    lo, hi = np.percentile(d[pick].mean(axis=1), [2.5, 97.5])
    print(f"  {a} minus {b}: {d.mean():+6.1f} m  [{lo:+.1f}, {hi:+.1f}]   worse in {100 * (d > 0).mean():.0f}% of runs")

if os.environ.get("SAVE_RUNS"):
    np.savez(os.environ["SAVE_RUNS"], winds=winds, tfacs=tfacs, **{n.replace(" ", "_").replace(",", ""): results[n] for n in NAMES})
