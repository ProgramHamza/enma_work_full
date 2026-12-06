# Evaluation

## `run_evaluation.py`

Compares six configurations in the same Isaac Lab environment (`Isaac-ENMA-Go2-v0`):

| Configuration | Command | ENMA correction |
|---|---|---|
| A* Baseline | A* planner (grid 0.2 m), see [`astar.py`](astar.py) | none |
| Nominal Baseline | the environment's nominal command (straight to the target) | none |
| ENMA (best total return) + A* / + Nominal | as above | checkpoint of iteration 2,671 |
| ENMA (best affective reward) + A* / + Nominal | as above | checkpoint of iteration 5,550 |

How the comparison is kept fair:

- Episode *i* of every configuration is seeded with `BASE_SEED + i` (1234 + i) before the reset, and the episode
  conditions (scenario, whether the person ignores the robot; see [`protocol.py`](protocol.py)) are drawn from
  that seed alone. The state the environment carries from one episode to the next is cleared. All
  configurations therefore start from the same situations.
- The episodes are not identical step for step afterwards: the physics engine runs on the GPU, the policy is
  sampled by default, and the sampled policy draws from the same random generator as the person's pauses.
  `--deterministic` uses the policy mean instead.
- One environment, one episode at a time, at most 15,000 steps (300 s at 50 Hz).
- An episode ends on a fall (the environment terminates it, or the base drops below 0.15 m), when every assigned
  waypoint is reached, or at the time limit.
- An episode in which the robot has no navigation target runs for 20 s. It counts towards falls, collisions,
  distance, posture and affect, but not towards waypoints, goal completion, timeouts, time, path or velocity.
- With the A* planner, ENMA corrects the planner's command and observes that command.

Recorded per episode: waypoints reached and assigned, steps, path length, minimum distance to the person, maximum
roll / pitch / yaw, fall, timeout, and Caesar's mean valence and arousal (camera frame every 4 steps, 16-frame
clips, mean over the episode). A collision is a minimum distance below 0.2 m. [`metrics.py`](metrics.py) turns the
episodes of a configuration into one table column.

```bash
python tests/evaluation/run_evaluation.py --headless --enma_return_ckpt checkpoints/enma/model_2671.pt --enma_affect_ckpt checkpoints/enma/model_5550.pt --caesar_ckpt checkpoints/caesar/best_model.pth
```

Options: `--episodes` (default 15), `--no_affect` (no affect scores), `--deterministic` (policy mean
instead of a sample), `--idle_prob`, `--human_ignore_prob`, `--out_dir`. The script writes a raw CSV (one row per
episode), a comparison CSV, a Markdown table and a JSON summary.

**Status.** This is not the version of the script that produced the tables in the paper; that version stayed on the
laboratory cluster. The file here is the earlier surviving version with corrections and with parts reconstructed
from the paper, and its baseline planner is not the more cautious one the paper describes. It has not been run
since. See [`../DISCLAIMER.md`](../../DISCLAIMER.md), sections 2, 3.2 and 4.

## `plot_metrics.py`

Plots training curves (valence, arousal, affective bonus, losses, returns) from a training log:

```bash
python tests/evaluation/plot_metrics.py --ckpt-root src/ENMAmiddle/checkpoints --logs train_enma.log
```

## Results

This repository contains no run outputs. The per-episode output of the 15-episode evaluation run reported in the
paper (Tables IV and V) and the log of the training run were stored on the laboratory cluster in Japan and were
not recovered. The numbers are in the preprint, [`../paper/ENMA_preprint_v1.pdf`](../../paper/ENMA_preprint_v1.pdf).
