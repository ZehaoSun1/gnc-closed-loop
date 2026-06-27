# Closed-Loop Guidance, Navigation, and Control (GNC) for a Model Rocket

## Project Goal
Build a complete, closed-loop Guidance-Navigation-Control system: a
trajectory optimizer that computes the best possible flight plan, a state
estimator (extending prior Kalman filter work) that reconstructs the
vehicle's real-time state from noisy sensors, and a feedback controller that
steers the actual (disturbed) vehicle back toward the optimal plan in real
time. This synthesizes and extends two prior projects:
  - rocket-sim: 6DOF flight dynamics (the TRUE physics)
  - kalman-sensor-fusion: state estimation from noisy sensors (the ESTIMATED
    reality)
This project closes the loop: given only a noisy estimate of reality, can
the vehicle compute an optimal plan and actively steer itself back onto that
plan despite disturbances? This is a college application capstone project —
code quality, documentation, and technical rigor matter as much as getting
it working. This is meant to be SUBSTANTIAL: expect each phase to take
significant focused time (roughly an hour or more), not a quick build.

## Context and motivation (for the README and personal narrative)
rocket-sim modeled true flight physics, assuming perfect knowledge.
kalman-sensor-fusion built the estimation layer, assuming the vehicle never
sees the truth, only noisy sensors. This project adds the final piece real
aerospace systems need: GUIDANCE (what is the best path?), NAVIGATION
(where am I, really, right now? — reusing/extending the Kalman filter), and
CONTROL (how do I correct my path using only my noisy estimate of where I
am?). The throughline across all three projects: a perfect simulation
assumes perfect knowledge and perfect execution. Real systems have neither
— they estimate, plan, and continuously correct.

## Important working style requirements
- Build this INCREMENTALLY, in the phases listed below. Do not jump ahead to
  later phases until earlier ones are working and validated.
- After implementing each phase, STOP and explain in plain language: what
  concept was just implemented, why it matters, and what to check in the
  output to confirm it's correct. This project introduces several genuinely
  hard concepts (optimal control, feedback control, gain tuning) — explain
  thoroughly, don't rush, and proactively check my understanding by asking
  me follow-up questions or having me explain key ideas back.
- Write tests or sanity checks for each phase before moving on.
- Use clear variable names and comment the MATH/CONTROL THEORY, not just
  code logic.
- Set up a clean project structure (src/, tests/, results/, README.md) early,
  with a virtual environment and a requirements.txt.
- Do NOT add "Co-authored-by" trailers to any git commit messages.
- At the end of each validated phase, commit with a clear, descriptive
  message.
- If something is ambiguous, ask me rather than assuming and proceeding.
- This project should reuse concepts/code from rocket-sim and
  kalman-sensor-fusion where sensible (e.g., a simplified version of the
  6DOF/3DOF dynamics, a simplified version of the Kalman filter), but should
  be a self-contained repository with its own complete codebase — do not
  require the other two repos to be present to run this one.

## Phase 1: Vehicle model and open-loop baseline
- Re-implement (in simplified, self-contained form) a 2D or 3DOF rocket
  dynamics model: thrust (now CONTROLLABLE — e.g., thrust vector control via
  a gimbal angle, or throttle control, not just a fixed profile), drag,
  gravity, mass depletion.
- Establish the control input(s) available to the vehicle: e.g., thrust
  magnitude and/or thrust vector angle (gimbal) at each timestep.
- Run a simple OPEN-LOOP baseline: a fixed, pre-determined control sequence
  (no feedback at all), and show that without correction, small disturbances
  (e.g., a crosswind or a slightly imperfect initial condition) cause the
  vehicle to miss its intended target/path significantly.
- Output: plot of the open-loop trajectory under nominal conditions vs. under
  a small disturbance, showing the divergence.
- Explain: why open-loop control (a fixed plan, no feedback) is fragile —
  sets up the motivation for both better planning (Phase 2) and feedback
  correction (Phase 4).

## Phase 2: Trajectory optimization (the "Guidance" problem)
- Formulate and solve a trajectory optimization problem: given the vehicle
  model from Phase 1, start conditions, and a target (e.g., a specific
  landing point, or a specific apogee + minimal lateral drift, or a
  minimum-fuel ascent to a target altitude), compute the OPTIMAL control
  sequence (thrust profile and/or gimbal angle over time) that achieves the
  goal, subject to constraints (e.g., max thrust, max gimbal angle, max
  structural load/G-limit).
- Use a direct method: discretize the trajectory into N timesteps and pose
  the problem as a constrained nonlinear optimization (e.g., using
  scipy.optimize.minimize with constraints, or a simple shooting method).
  Explain why this is called a "direct" transcription method.
- Validate against a simpler case with a known/intuitive optimal answer
  (e.g., minimum-fuel vertical ascent to a target altitude with no wind —
  compare against an analytical or near-analytical solution) before trusting
  the optimizer on harder cases.
- Output: plot of the optimized trajectory and control inputs (thrust/gimbal
  vs. time) for at least one nontrivial scenario (e.g., hitting a lateral
  target while respecting a max-G constraint).
- Explain: what makes this an optimization problem (a cost function: e.g.,
  fuel used, or miss distance, or both, weighted), what the constraints
  represent physically, and why "open-loop optimal" is still not enough by
  itself (it's optimal only if everything goes exactly as planned).

## Phase 3: State estimation in the loop (the "Navigation" problem)
- Integrate a Kalman filter (extending the linear/EKF work from
  kalman-sensor-fusion, reimplemented here in simplified self-contained
  form) that takes noisy simulated sensor data (accelerometer, GPS,
  barometer — reuse realistic noise specs from the prior project) and
  produces a real-time state ESTIMATE during a simulated flight.
- Run the Phase 2 optimal control sequence open-loop, but now have the
  vehicle's "knowledge" of its own state come only from the filter's
  estimate (not the true state) — show that even though the plan is
  optimal, small estimation errors plus disturbances still cause the
  realized trajectory to diverge from the optimal plan, because there is
  still no feedback correction yet.
- Output: plot comparing true state, estimated state, and the original
  optimal plan, showing where they diverge.
- Explain: the difference between having a good PLAN (Phase 2) and having
  good real-time KNOWLEDGE during execution (this phase) — and why neither
  alone is sufficient without the final piece (Phase 4).

## Phase 4: Closed-loop feedback control (the "Control" problem)
- Implement a feedback controller (e.g., a Linear Quadratic Regulator (LQR),
  or a well-justified PID/state-feedback controller if LQR is too complex
  to validate in the available time) that takes the Kalman filter's state
  ESTIMATE at each timestep and computes a CORRECTION to the planned control
  input from Phase 2, steering the vehicle back toward the optimal reference
  trajectory in real time.
- This is the full closed loop: true dynamics -> noisy sensors -> Kalman
  estimate -> feedback controller -> corrected control input -> true
  dynamics (next timestep), repeating throughout flight.
- Validate: under the SAME disturbance that broke the open-loop case in
  Phase 1 and the unestimated/uncorrected case in Phase 3, the closed-loop
  system should recover and track the optimal trajectory much more closely.
- Output: plot showing open-loop (Phase 1), estimated-but-uncorrected (Phase
  3), and full closed-loop (this phase) trajectories all under the same
  disturbance, side by side — this is the central "proof" plot of the whole
  project.
- Explain: if using LQR, what Q and R mean in THIS context (state error
  cost vs. control effort cost — note the conceptual echo with the Kalman
  filter's Q/R from the prior project, but explain clearly that they are
  different Q/R despite the naming similarity) and how the gain matrix K is
  computed and used. If using PID/state-feedback instead, explain the
  control law clearly and why each term is included.

## Phase 5: Robustness analysis (Monte Carlo under disturbance)
- Run many (e.g., 200-500) closed-loop simulations with randomized
  disturbances (wind, sensor noise realizations, initial condition errors,
  motor thrust variance — similar in spirit to rocket-sim's Monte Carlo
  phase) and quantify: miss distance from target, success rate within some
  tolerance, and control effort used.
- Compare this distribution against the SAME disturbances applied to the
  open-loop (Phase 1) and uncorrected (Phase 3) cases, to quantify exactly
  how much the closed-loop system improves real-world robustness.
- Output: scatter/histogram of miss distance across all three approaches
  (open-loop, estimated-only, closed-loop), and a clear summary statistic
  (e.g., mean miss distance and 95th percentile miss distance for each).
- Explain: why this Monte Carlo validation matters — a single successful
  closed-loop run could be luck; this phase proves the improvement is
  statistically real and consistent.

## Phase 6: Sensitivity / limits of the controller (stretch goal)
- If time and energy allow: explore what breaks the closed-loop system —
  e.g., how large a disturbance, how much sensor noise, or how much
  estimation lag/delay can the controller tolerate before it fails to
  recover? Identify and characterize the failure boundary.
- This is optional — only pursue if Phases 1-5 are solid, validated, and
  well understood.
- Explain: every real control system has limits; characterizing them is as
  important as showing the nominal case working.

## Phase 7: Polish and documentation
- Clean up all plots (clear labels, units, legends).
- Write a README.md structured like a short technical report: problem
  statement (the full GNC picture), methods for each phase, key equations
  (optimization formulation, Kalman filter equations reused/adapted, LQR or
  control law equations), results (the central open-loop vs.
  estimated-only vs. closed-loop comparison, and the Monte Carlo robustness
  results), limitations, explicit connections back to rocket-sim and
  kalman-sensor-fusion, and how to run the code.
- Ensure the repo is in a clean, presentable state for a GitHub portfolio
  link.

## Deliverables I want at the end
1. A working, tested trajectory optimizer (Guidance)
2. A working, tested state estimator integrated into a real-time loop
   (Navigation)
3. A working, tested feedback controller closing the loop (Control)
4. A clear, central comparison plot proving closed-loop control meaningfully
   improves robustness over open-loop and estimation-only approaches
5. A Monte Carlo robustness analysis with real statistics, not just one
   successful demo run
6. A polished README that explicitly ties this project together with
   rocket-sim and kalman-sensor-fusion as a coherent three-project arc
7. Deep enough understanding of optimal control, state estimation, and
   feedback control that I can explain every phase confidently in an
   interview, including the failure modes and design trade-offs

Start with Phase 1. Set up the project structure first, then implement and
explain the controllable vehicle model and open-loop baseline.
