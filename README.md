# Visual continual RL stability-gap benchmark

When an agent starts a new task, its return on an old task can drop sharply and then recover, even
if it still has full access to the old task's data. This is the *stability gap* (De Lange et al.,
2023). Pusch et al. showed it in continual reinforcement learning on state vectors. This
repository extends their setup to agents that see pixels.

**Phase 1 (this code)** provides the controlled shifts between tasks, figures of them, a render
benchmark, a measurement of how severe each shift is for a trained agent, and the metrics needed
later. It does not train continual agents yet. Whether the gap appears for pixel agents is an open
question that Phase 1 does not answer.

## Install

You need [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run pytest
```

LunarLander needs Box2D. It normally installs as a prebuilt wheel. If your platform has none, it is
compiled and needs swig:

| Platform | Command |
| --- | --- |
| Linux | `sudo apt install swig` |
| macOS | `brew install swig` |
| Windows | `choco install swig`, plus the Visual C++ build tools |

Without Box2D, LunarLander is skipped with a message and the other tasks still work.

On machines without a display the package sets `SDL_VIDEODRIVER=dummy` itself. If another program
imports pygame first, set it by hand:

```bash
SDL_VIDEODRIVER=dummy uv run python -m stabgap.cli gallery --task all
```

## Run

| Goal | Command | Output |
| --- | --- | --- |
| Shift figures | `uv run python -m stabgap.cli gallery --task all --out results/gallery` | `results/gallery/<task>/` |
| Shift figures for slides (16:9) | `uv run python -m stabgap.cli presentation` | `results/gallery/presentation/` |
| Render speed and evaluation cost | `uv run python -m stabgap.cli bench-render --out results/render_bench.md` | `.md` and `.csv` |
| Calibration, one seed | `uv run python -m stabgap.cli calibrate --quick` | `results/calibration/quick/` |
| Calibration, full | `uv run python -m stabgap.cli calibrate` | `results/calibration/` |
| Metrics on synthetic curves | `uv run python -m stabgap.cli metrics-demo` | `results/metrics_demo/` |

Useful `calibrate` options: `--task cartpole`, `--obs state` (physics shifts only, much faster),
`--budget 50000` (training steps per policy), `--seeds 5`, `--workers 4`. Trained policies are
cached in `results/checkpoints/` by task, config hash and seed, so a second run skips training.
`results/` is not tracked by git.

On a laptop with an RTX 2060 and 6 CPU cores, the gallery takes under a minute and `bench-render`
about 90 seconds. `calibrate --quick` takes about 70 minutes from scratch, nearly all of it
training, and 4 minutes with cached policies. The full run took 1.9 hours with the first seed
already cached, so expect about 3 hours from scratch. Pixel policies are trained one at a time,
because two at once overheat a laptop GPU and take longer.

Every CSV starts with `#` lines holding the git hash and config
(`pd.read_csv(path, comment="#")`). PNGs carry the same information in their metadata.

## Shifts

Each shift has a magnitude `m` in [0, 1]. The wrapper multiplies it by a schedule `lambda(t)` in
[0, 1]; the effective strength is `a = lambda * m`, and `a = 0` changes nothing at all.

| Shift | At `a = 1` | Changes |
| --- | --- | --- |
| `observation_hue` | colours rotated 180 degrees about the gray axis | picture |
| `frame_rotation` | frame rotated 180 degrees | picture |
| `patch_shuffle` | all 12 x 12 patches moved by a fixed permutation | picture |
| `background` | plain background replaced by a slowly moving texture | picture |
| `camera` | 1.3x zoom, 30 degree rotation, 15% sideways translation | picture |
| `lighting` | 20% contrast, brightness +76, noise with sd 51 (of 255) | picture |
| `brightness_dark` | 85% of the way to black | picture |
| `brightness_light` | 85% of the way to white | picture |
| `resolution` | 8x fewer pixels per side, enlarged back to 84 x 84 | picture |
| `physics` | parameters scaled by `1 + 0.5 * sign` | dynamics |

Ranges live in `configs/tasks.yaml`. They are starting values; the calibration reports how severe
they are. `brightness_dark`, `brightness_light` and `resolution` were added later and are not
calibrated yet.

```python
from stabgap.evaluation.rollout import make_eval_env
from stabgap.envs import make_base_env
from stabgap.wrappers import ShiftWrapper

# Training env whose hue drifts over 20k gradient updates, starting at env step 100k.
env = ShiftWrapper(
    make_base_env("cartpole"), "observation_hue", 0.5,
    transition_schedule="linear_drift", horizon=20_000, switch_step=100_000, utd=0.25,
)
# Evaluation env: the schedule is frozen and never advances.
eval_env = make_eval_env("cartpole", "observation_hue", m=0.5, lam=1.0, seed=0)
```

Frames are single `uint8` images of 84 x 84 x 3. Stack them downstream, for example with SB3's
`VecFrameStack`, because one frame does not show velocity.

## Calibration

A policy is trained on the unshifted task and tested, without further training, on the shifted one:

```
D(m) = 1 - (R_m - R_rand) / (R_0 - R_rand)
```

`D = 0` means no loss and `D = 1` means as bad as a random policy. Values are not clipped. Physics
shifts use a policy on state vectors, and observation shifts use a policy on pixels. LunarLander has
physics calibration only. A reference policy must reach a minimum return (CartPole 475, Acrobot
-100, LunarLander 200); one that fails is reported and left out.

Training keeps the checkpoint with the best return on a separate set of evaluation seeds, and the
gate and `D(m)` use different seeds. With three reference seeds, the 95% bootstrap interval is
almost the range between the lowest and highest seed, so read it as a rough spread.

The grid for pixel policies has extra points below `m = 0.1`, where they lose most of their return.

### Training the pixel policies

Standard DQN settings did not solve either task within the budget. With the changes below, all three
Acrobot seeds and two of three CartPole seeds passed the gate. They are in
`configs/calibration.yaml` and `configs/tasks.yaml`:

- **Action repeat 2** on CartPole and Acrobot, for state and pixel policies alike. In CartPole the
  pole otherwise moves less than a pixel per frame. In Acrobot random play reaches the goal about 20
  times more often.
- **Batch size 128, 3-step returns, a decaying learning rate** and slower target updates.
- **Acrobot trains on a goal reward** (1 at the goal, 0 otherwise). It ranks policies the same way as
  -1 per step, but with the original reward the Q-network collapsed to a constant. Evaluation always
  uses the original reward.

CartPole training stays unstable after it first reaches 500, so keeping the best checkpoint matters.
Even so, seed 2 scored 500 on the selection episodes but 463 on the gate episodes (gate: 475), and is
left out of the CartPole pixel results.

## Metrics

`stabgap.evaluation.metrics` keeps two families apart:

- **De Lange et al.**, on returns: `min_return`, `windowed_forgetting` (WF_w),
  `windowed_plasticity` (WP_w), `wc_trade_off`, `boundary_forgetting` (FORG). Windows count
  evaluations.
- **Gap descriptors**, our own: gap depth, area, recovery time with censoring, and excess over a
  no-shift control. Windows are times, such as gradient updates.

## Choices worth knowing

- **Saturated colours.** A hue rotation does nothing to gray. On stock CartPole, 180 degrees changes
  a frame by 0.38 of 255 on average; with the saturated palette it is about 94. Stock LunarLander has
  a black sky and white ground and barely changes either, so all three tasks use the palette.
  `palette="stock"` keeps the original look. Dynamics are identical in both.
- **The picture never shows a physics shift.** A longer pole is drawn at its original length.
- **Background at `a = 0`** is the original plain colour, so that zero strength is an exact identity.
- **Acrobot** has gravity hard-coded and no joint damping in Gymnasium. Gravity is exposed here.
  Centres of mass move with link length; the moment of inertia stays at 1.
- **LunarLander physics** weakens gravity and both engines together. Stronger gravity or a weaker main
  engine alone cannot be landed even by Gymnasium's own heuristic controller. Wind is off in the
  stock environment, so it is added (`m * 15`) rather than scaled.
- **No colour augmentation** in any agent: it would teach invariance to the shift being tested.

## Layout

```
configs/       tasks.yaml (shift ranges, physics), calibration.yaml (protocol, DQN settings)
src/stabgap/   envs/ shifts/ wrappers.py evaluation/ calibration/ viz/ cli.py
tests/
```

## References

- De Lange, van de Ven, Tuytelaars (2023). *Continual evaluation for lifelong learning: Identifying
  the stability gap.* arXiv:2205.13452
- van de Ven, Soures, Kudithipudi (2024). *Continual learning and catastrophic forgetting.*
  arXiv:2403.05175
- Pusch, Sabatelli, van de Ven. *The Stability Gap in Continual Reinforcement Learning.*
