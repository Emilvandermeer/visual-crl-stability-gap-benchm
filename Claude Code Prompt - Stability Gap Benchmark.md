# Task: build the codebase for a pixel-based Continual RL "stability gap" benchmark (Phase 1)

You are working in a fresh repository. Read this whole prompt first, then read the attached files, then inspect the installed library source (see "Working method"), then plan, then implement in small verified steps.

## 0. Files I am attaching (read them before planning)

| File | Why it matters |
| --- | --- |
| `7e0ed88a-attachment.txt` (original project brief) | The five-section research brief: stability gap background, desiderata (reliable, controllable, lightweight), shift types (hue, background, camera, physics), transition profiles, metrics, and the wrapper API (`shift_type`, `shift_magnitude`, `transition_schedule`). |
| `Stability_Gap_in_DRL.pdf` (Pusch, Sabatelli, van de Ven) | The benchmark we extend. Tasks = orthogonal transforms of the state vector, same dynamics/rewards. Incremental joint training, per-task replay buffers, evaluation every 15 env steps for the first 30k steps of each task then every 250, 15 episodes per point. Repo: https://github.com/sebapusch/stability-gap-drl |
| `2205.13452v2.pdf` (De Lange et al., ICLR 2023) | Defines the stability gap, continual evaluation, and the metrics (min-ACC, WC-ACC, WF_w, WP_w). Also the Rotated-MNIST task-similarity experiment that motivates our continuous shift magnitude. |
| `2403.05175v1.pdf` (van de Ven et al., book chapter) | Background only: task-based vs task-free CL, schedules, task/domain/class-incremental. Lowest priority. |
| `shift_wrapper.py`, `test_wrapper.py`, `fast_cartpole.py`, `bench.py` (earlier prototypes) | Working but CartPole-only prototypes: a shift wrapper (hue, background, camera, physics; abrupt/linear-drift schedules), metric functions, an analytic NumPy CartPole renderer, and a render-throughput benchmark. Use as reference for ideas and as test oracles. **Redesign, do not copy blindly.** |
| `Stability Gap Task Notes.txt` / `.tex` | One-page notes per task (CartPole, Acrobot, LunarLander) with the shifts and augmentations we plan. |
| Exported proposal doc (Markdown or PDF of "Continual RL Stability Gap Benchmark: Vision-Based Classical Control") | Longer rationale: shift parameterisations, metrics, evaluation periodicity and cost analysis, measured throughput numbers. |

## 1. Project context (condensed)

**Stability gap.** After a task switch, performance on previously learned tasks drops sharply and then partly or fully recovers, even when all past data is replayed. It is invisible to evaluation only at task boundaries; it needs frequent evaluation right after each switch. It is measured on **old** tasks (the new task's curve measures plasticity, not the gap).

**What exists.** Pusch et al. show the gap in RL with low-dimensional state vectors (CartPole, InvertedPendulum; DQN, SAC-D, DDPG, SAC). **What we do:** extend this to **pixel observations**, with a **continuous shift magnitude** (analogous to the rotation angle in Rotated-MNIST), observation shifts and physics shifts, and abrupt or gradual transitions.

**Tasks chosen (3):** CartPole (discrete), Acrobot (discrete), LunarLander (discrete first; continuous variant later). Pendulum was dropped.

**Presentation deadline in two days.** This prompt covers Phase 1 only (below). Design for later phases but do not build them yet beyond what is listed.

## 2. Scope of this prompt

### Phase 1A (must be done): shifts + wrappers + shift gallery + render benchmark
A clean, tested library implementing the shifts and wrappers for all three tasks, and a script that produces a **gallery figure** of each task under each shift at several magnitudes, plus a **render throughput table**.

### Phase 1B (must be done): dissimilarity calibration curves
For each task and shift family, train a reference policy on the unshifted task (m = 0) and evaluate it **zero-shot** under shift magnitudes m in [0, 1]. Output the curve D(m) and calibrated magnitudes (the m values where D hits 0.25, 0.5, 0.75, 1.0).

### Phase 1C (do after 1A and 1B pass, if time allows): evaluation + metrics module
Continual-evaluation helper and metric functions with unit tests (specified in section 8). This feeds the next phase (reproducing the Pusch gap on state-based CartPole, then pixel runs).

### Out of scope now
Training the continual/incremental-joint agents, pixel LunarLander reference training (expensive; gallery + physics-shift calibration only), Pendulum, DMControl.

## 3. Tooling and repository layout

- **Package manager: `uv` with `pyproject.toml`.** No requirements.txt, no conda. Python >= 3.10 (pin in `pyproject.toml`, e.g. `requires-python = ">=3.10,<3.13"`). Provide a lockfile (`uv lock`). All commands in the README are `uv run ...`.
- Dependencies (put runtime deps in `[project].dependencies`, dev tools in a `dev` dependency group):
  - runtime: `gymnasium[classic-control,box2d]`, `numpy`, `opencv-python-headless`, `matplotlib`, `pandas`, `pyyaml`, `stable-baselines3`, `torch`, `tqdm`
  - dev: `pytest`, `ruff`
  - Note: `box2d` needs `swig`. Document install instructions for Linux (`apt install swig`), macOS (`brew install swig`) and Windows, and make everything except LunarLander work if Box2D is missing (skip LunarLander tests with a clear message).
- Headless rendering: set `SDL_VIDEODRIVER=dummy` inside the code before pygame is imported (and document it). Everything must run without a display.
- Device: auto-detect CUDA/MPS/CPU for training; evaluation code must not require a GPU.
- Layout:

```
stabgap/
  pyproject.toml
  README.md
  .gitignore                  # results/, .venv/, __pycache__/
  src/stabgap/
    __init__.py
    envs/
      registry.py             # make_base_env(task, ...), task metadata (max return, random-policy return cache)
      palettes.py             # saturated palettes
      cartpole.py             # CartPole subclass with parameterised colours (render only)
      acrobot.py              # Acrobot subclass with parameterised colours + configurable gravity
      lunarlander.py          # LunarLander helpers (physics knobs)
    shifts/
      pixel.py                # pure functions: hue, frame_rotation, patch_shuffle, background, camera, lighting_noise
      physics.py              # per-task physics adapters + scaling rule
      schedule.py             # abrupt, linear_drift, helper for H in updates -> env steps
    wrappers.py               # PixelObs, ShiftWrapper, FrameStack-compatible output
    evaluation/
      rollout.py              # frozen-shift evaluation env factory, fixed eval seeds
      metrics.py              # Phase 1C
    calibration/
      reference_policy.py     # SB3 training + checkpoint caching
      zero_shot.py            # D(m) computation
    viz/
      gallery.py
      plots.py
    cli.py                    # argparse entry points: gallery, bench-render, calibrate, metrics-demo
  configs/
    tasks.yaml                # per-task defaults (frame size, frame stack, episode caps, reference thresholds)
    calibration.yaml          # m grids, seeds, budgets, SB3 hyperparameters
  tests/
  results/                    # gitignored outputs
```

## 4. Environments: what the pixels must look like

Use Gymnasium with `render_mode="rgb_array"`. Check the installed version's env ids in the source (e.g. `LunarLander-v3`; do not assume).

**Measured facts from my earlier prototype (2 vCPU, no GPU, Gymnasium 1.4.0, pygame dummy driver):**

| Env | Native frame (H x W x 3) | Stock render + resize to 84x84 (FPS) |
| --- | --- | --- |
| CartPole-v1 | 400 x 600 | ~356 |
| Acrobot-v1 | 500 x 500 | ~381 |
| MountainCar-v0 (reference) | 400 x 600 | ~423 |

Pure stepping is 20k-180k steps/s, so rendering dominates the cost.

**Critical finding:** the stock CartPole render is almost gray. A full hue rotation (theta = pi) changed frames by only 0.38 out of 255 on average, versus 123 for a background replacement and 5.4 for a camera shift. A hue shift is a no-op on gray scenes because the rotation is about the gray axis. Therefore:

1. **CartPole and Acrobot:** subclass the Gymnasium env and override `render` so the colours come from a parameterised, **saturated palette** (distinct saturated hues for background, track/line, cart/link 1, pole/link 2, joints). Copy the drawing logic from the installed Gymnasium source and change only the colours. A unit test must verify that physics are unchanged: same seed + same action sequence gives identical state trajectories as the stock env.
2. **LunarLander:** inspect the stock render colours (likely a dark background with a gray terrain and a purple lander). If hue rotation changes the frame meaningfully keep the stock render; if not, add a palette option as above. Report what you found.
3. Make the palette configurable and keep the **stock render available** as `palette="stock"` for comparison.

Output frames are `uint8`, HxWx3, resized with `cv2.INTER_AREA` to `frame_size` (default 84x84, configurable). The wrapper returns single frames; **frame stacking is done downstream** (SB3 `VecFrameStack`), with the shift applied to each raw frame before stacking.

Velocities are not visible in a single frame, so a frame stack of 3 (and optionally action repeat) is the default in configs. For LunarLander also keep the frame wide enough that the lander and terrain remain visible at 84x84; check visually in the gallery.

## 5. Shifts (exact specification)

Every shift is a function of a **magnitude m in [0, 1]** and, in the wrapper, a **schedule lambda(t) in [0, 1]**. Effective strength a = lambda * m. `a = 0` must be an exact identity (bit-identical frames / unchanged physics), and tests must check it.

### 5.1 Pixel (observation) shifts: dynamics and rewards unchanged

Implement as pure, vectorisable functions in `shifts/pixel.py` taking `(frame_uint8, a, rng_or_seed)` and returning `uint8`.

1. **Hue rotation about the gray axis.** `o' = R_theta o` with theta = a * pi,
   `R_theta = cos(theta) I + (1 - cos(theta)) k k^T + sin(theta) [k]_x`, `k = (1,1,1)/sqrt(3)`. Orthogonal, det 1, fixes grays. Optional geodesic variant to a fixed random rotation Q in SO(3): `Q(a) = expm(a * logm(Q))` (seeded).
2. **Frame rotation** (the Rotated-MNIST analogue). Rotate the whole frame about its centre by `a * 180` degrees (cap at 180). Render at a larger canvas or use border replicate and centre-crop so corners are not black; document the choice.
3. **Patch shuffle** (the Permuted-MNIST analogue). Split into a g x g grid (default 12x12 patches of 7 px at 84x84). A fixed, seeded permutation; the fraction `p = a` of patches is moved (a = 1 is a full shuffle). The permutation depends only on the seed, so the same task always has the same permutation.
4. **Background replacement.** `o = mask * o_fg + (1 - mask) * ((1 - alpha) * b0 + alpha * b1(t))`, alpha = a. `b0` static seeded texture, `b1(t)` a slowly changing texture ("video"). The mask is obtained by colour-keying the known background colour of the palette (document tolerance and edge effects; for the custom palettes the background is a single known colour). Provide the mask by rendering when possible rather than thresholding.
5. **Camera.** Image-plane similarity transform: scale `s = 1 + 0.3 a`, rotation `30 a` degrees, translation `0.15 a * W`, with border replicate.
6. **Lighting / contrast / noise** (weak shift, used as a negative control): `o' = clip(gamma (o - 127.5) + 127.5 + beta + sigma * eps)` with `gamma = 1 - 0.8 a`, `beta = 76 a`, `sigma = 51 a` (in 0-255 units), `eps ~ N(0, I)` seeded.

All ranges above are starting values to be calibrated in Phase 1B; keep them in `configs/tasks.yaml`, not hard-coded.

### 5.2 Physics shifts: observations and rewards unchanged

Scale each chosen parameter by a signed factor: `p_i_new = p_i_old * (1 + delta * s_i)`, `s_i in {-1, +1}`. This makes `||p_new - p_old||_2 / ||p_old||_2 = delta` exactly. Here `delta = m * delta_max` (default `delta_max = 0.5`, configurable per task).

Per-task adapters (`shifts/physics.py`), each exposing `get_params()`, `set_params()`, `reset_to_defaults()`, and a `post_set` hook for derived constants:

- **CartPole:** `masscart`, `masspole`, `length`, `force_mag`, `gravity`. After setting, recompute `total_mass = masspole + masscart` and `polemass_length = masspole * length`. Keep the drawn pole length **fixed** (render at the reference length) so observations stay invariant, and say so in the docstring.
- **Acrobot:** link masses and lengths (`LINK_MASS_1/2`, `LINK_LENGTH_1/2`), joint damping if present. **Gravity is probably hard-coded inside the dynamics function**; check the installed source and, if so, provide a subclass that exposes gravity. Same rule: drawn geometry stays at reference values.
- **LunarLander:** gravity, wind (`enable_wind`, `wind_power`, `turbulence_power`) and main/side engine power. Some are constructor arguments and some may be module-level constants (e.g. engine power); **inspect the source** and implement a clean, documented way to change them (subclass, instance attribute, or controlled monkeypatch with restore). Gravity may require changing the Box2D world gravity at reset.
- Physics are applied **at reset**, never mid-episode.

The adapter registry must fail loudly if a parameter does not exist in the installed version.

## 6. Wrapper and schedule API

```python
ShiftWrapper(
    env,                      # base env with render_mode="rgb_array"
    shift_type,               # 'observation_hue' | 'frame_rotation' | 'patch_shuffle' | 'background' | 'camera' | 'lighting' | 'physics'
    shift_magnitude,          # m in [0, 1]
    transition_schedule='abrupt',   # 'abrupt' | 'linear_drift'
    horizon=0,                # H, in gradient updates (drift only)
    switch_step=0,            # env step t_k at which the transition starts
    utd=1.0,                  # updates per env step; H_env = H / utd
    frame_size=(84, 84),
    seed=0,                   # seeds textures, permutations, noise
    frozen_lambda=None,       # if set, lambda is fixed and the clock never advances (evaluation envs)
    physics_params=None, physics_signs=None,
)
```

Requirements:

- `lambda(t)`: abrupt = `1[t >= t_k]`; linear_drift = `clip((t - t_k) / H_env, 0, 1)`.
- lambda is sampled **once per episode at `reset()`** (no mid-episode shifts). `info["shift"]` reports `{type, lam, magnitude, a}`.
- `set_clock(t)` lets the training loop sync the wrapper's clock to the agent's global step; otherwise it counts its own steps.
- Observation space: `Box(0, 255, (H, W, 3), uint8)`.
- **Evaluation env factory:** `make_eval_env(task, shift_type, m, lam, seed)` returns a fresh wrapper with `frozen_lambda=lam`, so evaluation never drifts and never touches the training clock. Provide helper `fixed_eval_seeds(n)` (common random numbers: the same reset seeds at every evaluation point).
- Must work with SB3 (`DummyVecEnv`, `VecFrameStack`, `VecTransposeImage` handled by SB3 for CnnPolicy). Add a test that builds a vectorised, frame-stacked env and steps it.
- Deterministic: same seed gives identical frames and trajectories.

## 7. Phase 1A deliverables: gallery and render benchmark

### 7.1 Gallery
`uv run python -m stabgap.cli gallery --task cartpole --out results/gallery`

For each task, produce:

1. **Shift grid figure** (PNG, 200+ dpi): rows = observation shift types (hue, frame rotation, patch shuffle, background, camera, lighting/noise), columns = m in {0, 0.25, 0.5, 0.75, 1.0}. Use the **same underlying state** in every cell (seed the env, take a fixed scripted number of steps, then render) so only the shift varies. Label rows and columns. Save the individual frames too (`results/gallery/<task>/<shift>_m<value>.png`) at native and 84x84 resolution.
2. **Palette comparison**: stock render versus saturated palette, with a bar or number showing mean absolute pixel change under full hue rotation (reproduces the 0.38/255 finding for stock CartPole).
3. **Physics-shift illustration** (observations do not change, dynamics do): plot state trajectories (e.g. pole angle or tip height over time) under a fixed seed and a fixed scripted action sequence for delta in {0, 0.25, 0.5}, one line per delta, for each physics parameter group. The point of the figure: identical pictures, diverging dynamics.
4. **Frame stack strip**: 3 consecutive stacked frames for one task, to show how velocity appears.

### 7.2 Render benchmark
`uv run python -m stabgap.cli bench-render --out results/render_bench.md`

For each task report: native frame size, steps/s (no render), render-only FPS, step + render + resize to 84x84 FPS, and with each shift applied. Output a Markdown and CSV table. Also compute the evaluation cost estimate: with `n_ep` episodes of at most `T` agent steps, `P` evaluation points and `K` earlier tasks, the number of rendered frames and the wall-clock estimate at the measured FPS. (For reference, my earlier prototype estimated 3.54M frames per transition for 590 eval points, 8 episodes of 250 steps and 3 tasks; stock pygame CartPole at 356 FPS would take about 2.8 hours per seed per transition. This is why rendering speed matters.)

## 8. Phase 1B deliverables: dissimilarity calibration

### 8.1 Definition
Train a reference policy `pi*` on the unshifted task (m = 0). Evaluate it zero-shot on the shifted task at magnitude m:

```
D(m) = 1 - (R_m(pi*) - R_rand) / (R_0(pi*) - R_rand)
```

`R_rand` is the mean return of a uniformly random policy on the same env (cache it). D(0) = 0 by definition; D can exceed 1 (worse than random) or be negative; **report raw values and do not clip**, but plot with y-limits sensible for reading.

### 8.2 Protocol
- m grid: 0, 0.1, ..., 1.0 (configurable).
- Reference policies: `n_ref_seeds` (default 3; `--quick` uses 1), each evaluated with `n_eval_episodes` (default 20; `--quick` 8) using the **same fixed eval seeds** at every m.
- Aggregate with mean and a 95% bootstrap CI over reference seeds. Save per-seed raw results.
- **Physics shifts:** use a **state-based** reference policy (SB3 `MlpPolicy`, fast), evaluated under physics shifts. The reference policy sees the true state vector, the shifted env changes dynamics. For physics shifts the observation/pixel path is not needed.
- **Observation shifts:** use a **pixel** reference policy (SB3 `CnnPolicy`, `VecFrameStack(n_stack=3)`, 84x84x3 frames, saturated palette, no colour augmentation) trained on m = 0, then evaluated with each shift. DQN for discrete actions. Budgets configurable; checkpoints are cached under `results/checkpoints/` keyed by (task, config hash, seed) so reruns skip training.
- **Task scope:** CartPole and Acrobot get both physics and pixel calibration. **LunarLander: physics calibration with a state-based policy, and pixel shifts only in the gallery (no pixel training in this phase).**
- Success gates for a reference policy (report and skip a task if it fails, but never silently): CartPole mean return >= 475 (cap 500), Acrobot >= -100, LunarLander >= 200. Print the achieved return.
- Starting SB3 DQN hyperparameters (approximate, from RL-Zoo style configs; tune until the gate passes; keep them in `configs/calibration.yaml`):
  - CartPole state: lr 2.3e-3, batch 64, buffer 1e5, learning_starts 1000, target_update_interval 10, train_freq 256, gradient_steps 128, exploration_fraction 0.16, final eps 0.04, net_arch [256, 256], about 5e4 steps.
  - Acrobot state: lr 6.3e-4, batch 128, buffer 5e4, learning_starts 0, target_update_interval 250, train_freq 4, gradient_steps -1, exploration_fraction 0.12, final eps 0.1, net_arch [256, 256], about 1e5 steps.
  - LunarLander state: same as Acrobot, about 1e5 to 3e5 steps.
  - Pixel DQN: small CNN (SB3 `CnnPolicy`), buffer 1e5 or smaller (check memory: 84x84x9 uint8 per transition), learning_starts about 5k, train_freq 4, target update about 1000, lr 1e-4, a few hundred thousand steps at most; make everything configurable and add `--budget` and `--quick` flags. If the pixel agent does not learn within the budget, report it and still save the curves.

### 8.3 Outputs
- `results/calibration/<task>_<shift>.csv` (m, per-seed returns, mean, CI, D).
- `results/calibration/<task>_calibration.png`: D(m) curves, one line per shift type, with CI bands, one subplot per task or one figure per task.
- `results/calibration/calibrated_magnitudes.yaml`: for each (task, shift) the m values where D crosses 0.25, 0.5, 0.75, 1.0 by linear interpolation (null if never reached; say so).
- A short `results/calibration/SUMMARY.md` with a table: task, shift, D at m=1, calibrated m at each target, reference return, number of seeds, training steps.
- Log training time per run.

## 9. Phase 1C (optional now): evaluation and metrics module

`evaluation/rollout.py`: `evaluate_policy(policy, make_env, lam, seeds)` with fixed reset seeds, greedy actions, eval mode for networks, no interaction with training RNG or buffers.

`evaluation/metrics.py`, with unit tests on synthetic curves. **Keep the two families separate and name them carefully:**

*De Lange et al. definitions (faithful):* for old task j, normalised return R(t) per evaluation point:
- `min_acc` (here `min_return`): average over earlier tasks of the minimum over all evaluation points after the task was learned.
- `WF_w`: maximal drop within a sliding window of w consecutive evaluations, maximised over history, averaged over tasks.
- `WP_w`: maximal increase within a sliding window (plasticity).
- `wc_trade_off`: `(1/k) * R_current + (1 - 1/k) * min_return`.
- boundary forgetting `FORG` (the standard task-boundary metric) for comparison.

*Our additional gap descriptors (call them "gap" metrics, not WF/WC):* with `a_j` the mean over the last 5 evaluation points before the transition:
- `gap_depth_w = a_j - min over [t_k, t_k + w] of median-of-3 smoothed R`
- `aug = (1/W) * trapezoid integral over [t_k, t_k + W] of max(0, a_j - R(t)) dt` (non-uniform timestamps)
- `t_rec`: first time after the minimum with R >= a_j - eps for tau consecutive points (default eps 0.05, tau 5); right-censored (NaN plus a `censored` flag) if not reached within W; also provide restricted mean over W.
- `excess_gap = gap_depth - gap_depth_null`, where the null comes from a no-shift control run on the same grid.
- Normalisation: `(R - R_rand) / (R_ref - R_rand)`.

Tests: synthetic curve with a known dip returns the expected depth, minimum time and recovery time; flat curves give zero gap; censoring works; windows at curve edges behave.

## 10. Quality bar and acceptance criteria

Tests (`uv run pytest`) must include:
- hue matrix is orthogonal, det 1, fixes grays; `a = 0` is bit-identical identity for every pixel shift;
- every pixel shift is deterministic for a fixed seed and returns `uint8` of the right shape;
- palette subclasses leave physics unchanged (state trajectories identical to stock under the same seed and actions);
- physics adapters: `delta = 0` reproduces stock trajectories; `delta > 0` changes them; the ratio `||p_new - p_old|| / ||p_old||` equals delta;
- schedules: abrupt and linear_drift values at known steps, including `utd != 1`;
- per-episode lambda freezing; `frozen_lambda` never advances the clock;
- a vectorised, frame-stacked SB3 environment builds and steps for each task;
- Phase 1C metric tests if implemented.

Acceptance: from a clean clone, `uv sync` then `uv run pytest` passes (LunarLander tests skipped with a message if Box2D is unavailable), `uv run python -m stabgap.cli gallery --task all` produces the figures, `bench-render` produces the table, and `calibrate --quick` finishes end-to-end in reasonable time on a laptop (state your timing).

Code quality: type hints, short docstrings that state units and ranges, no hidden global state, config in YAML, `ruff` clean, no hard-coded absolute paths, every script seeds numpy/torch/Python RNGs, every output file records the config and git hash it came from.

## 11. Working method (follow this order)

1. Read the attached files. Summarise back in a few lines what you understood the benchmark to be and anything ambiguous. Ask me only questions that block progress; otherwise state your assumption and continue.
2. **Inspect the installed library source** before writing env code: Gymnasium `CartPoleEnv`, `AcrobotEnv`, `LunarLander` (render code, colours, constructor arguments, module-level constants, where gravity lives, env ids and versions). Do not assume attributes exist; verify them and note differences from what this prompt says.
3. Set up `uv` project, `pyproject.toml`, package skeleton, and a first passing test.
4. Implement in this order: palettes and render subclasses, pixel shifts, physics adapters, schedules, wrapper, tests; then gallery and render benchmark (Phase 1A); then calibration (Phase 1B); then metrics (Phase 1C).
5. After each stage run the tests and **look at the images** you produce (open the PNGs) to confirm they are sensible; fix visual problems (black corners, invisible shifts, unreadable LunarLander at 84x84).
6. Run `calibrate --quick` before any long run, and tell me the estimated cost of the full run before starting it.
7. At the end, give me: what was built, how to run each deliverable, a list of results files, what failed or was skipped and why, and the assumptions you made.

## 12. Caveats and known unknowns (do not paper over these)

- Acrobot, MountainCar and LunarLander environment details in my notes are from memory (action spaces, episode caps, which constants are configurable). Verify against the installed source.
- All shift ranges (angles, scales, delta_max, alpha) are starting points. Phase 1B exists to calibrate them. Do not tune them to make a result look good.
- Sample complexity for pixel agents on these tasks is unmeasured. If a pixel reference policy fails its gate, report that honestly with the learning curve and what budget was used.
- Pusch et al. report the gap on state vectors only; whether it appears for pixel agents (especially with random-shift augmentation) is an open question. Do not assume it.
- Never use colour jitter or hue augmentation in any agent in this phase: it would train invariance to the shift under test.
