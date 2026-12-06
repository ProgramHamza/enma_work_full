# Disclaimer: what is original, what was added afterwards, and what is missing

ENMA was developed on the workstation cluster of the Active Intelligent Systems Laboratory (Toyohashi University
of Technology) and on the onboard computer of a Unitree Go2. Only part of the code was copied before the author
left Japan. This file states, file by file, which code is the surviving original, which was edited, which was
written afterwards, and what could not be recovered.

Everything listed under sections 2 and 3 was written or changed in November 2026, after the experiments, with the
help of an AI coding assistant. **None of it produced a model, a number or a figure in the paper.**

## 1. Overview

| Status | Files |
|---|---|
| **Original, unchanged** | `src/ENMAmiddle/deploy/enma_inference_node.py`, `src/ENMAmiddle/training/gae.py`, `rollout_buffer.py`, `play.py`, `src/caesar/snn_variant/*`, `src/teacher_pipeline/data/youtube_downloader.py`, `src/teacher_pipeline/swift/swift_affect_regression.py`, `src/teacher_pipeline/tribe_v2/tribe_inference.py`, `checkpoints/low_level_locomotion/*`, `docs/images/*` |
| **Original, fixed cluster paths replaced by arguments** (section 3.1) | `src/ENMAmiddle/rewards/swifttribe_enma_plugin.py`, `tests/evaluation/plot_metrics.py`, `src/caesar/test_fastcnn.py`, `src/teacher_pipeline/data/build_dataset.py`, `src/teacher_pipeline/data/video_processor.py` |
| **Original, cleaned up or corrected** (section 3.2) | `src/ENMAmiddle/model/enma_snn.py`, `src/ENMAmiddle/model/enma_policy.py`, `src/ENMAmiddle/training/train_enma.py`, `src/ENMAmiddle/training/enma_ppo_cfg.py`, `src/ENMAmiddle/isaaclab_env/enma_env_cfg.py`, `tests/evaluation/run_evaluation.py` |
| **Original code moved into its own module** (section 3.3) | `src/caesar/model.py`, `src/ENMAmiddle/rewards/affect_bonus.py`, `src/ENMAmiddle/rewards/avoidance.py`, `tests/evaluation/astar.py`, `tests/evaluation/metrics.py` |
| **Written afterwards, not original** (section 2) | `src/caesar/train_caesar.py`, `src/teacher_pipeline/swift/train_swift.py`, `src/ENMAmiddle/deploy/enma_inference_node_perception.py`, `src/ENMAmiddle/isaaclab_env/register_envs_template.py`, parts of `tests/evaluation/run_evaluation.py`, `src/demo_policy.py`, `tests/conftest.py`, `tests/unit/*`, every `README.md`, `docs/*.md`, `DISCLAIMER.md`, `CITATION.cff`, `requirements.txt`, `.gitignore` |
| **Missing** (section 5) | the trained ENMA, Caesar and teacher weights; the original Caesar and SwiFT training scripts; the robot's perception code; the version of the evaluation script behind the paper's tables; all run outputs |

Diffs of every edited original file are in [`docs/patches/`](docs/patches/): `1_portability/` (original package to
the first release) and `2_cleanup/` (first release to this one).

## 2. Written afterwards

### `src/caesar/train_caesar.py`: training and evaluation of Caesar

The original trainer of the 3D ResNet student (`fast_cnn/train.py`) and its dataset class stayed on the cluster.
This file is a re-implementation. It did not produce the Caesar weights or the numbers in Table II of the paper.

- Taken from the paper (Section III-F) and from surviving files (`test_fastcnn.py`, `snn_variant/caesar_eval.py`,
  `snn_variant/caesar_config.py`, the original `train_enma.py`): the model (torchvision `r3d_18` from Kinetics-400
  with a 2-value head); the input (16 grey frames, 180 x 320, values in [-1, 1]); sampling with temporal stride 2;
  the data layout (one folder per chunk with `source_video.mp4` and `swiFT_predictions.csv`); a 90 / 10 split with
  seed 42; batch size 32; mixed precision; a CCC loss; the flat-sample filter (0.15 / 0.5); the checkpoint format;
  the evaluation metrics.
- Assumptions: the optimiser (AdamW, learning rate 1e-4, weight decay 1e-4, cosine schedule), 30 epochs, early
  stopping after 15, the loss weights (2.0 x CCC + 0.05 x Huber, copied from the trainer of the earlier spiking
  student), a split by chunk, horizontal flip as the only augmentation, and the columns of the label file.

### `src/teacher_pipeline/swift/train_swift.py`: training and evaluation of the SwiFT stage

The original scripts and model classes (`model_swift`, `models/swift`, `models/swiftold`) stayed on the cluster.
This file is a re-implementation. It did not produce the teacher weights, the pseudo-labels or the numbers in
Table I, and its checkpoints are not guaranteed to load into the original model classes.

- Taken from the paper (Sections III-F and IV-A) and from surviving files (`swift_affect_regression.py`,
  `swifttribe_enma_plugin.py`, `src/caesar/snn_variant/caesar_config.py`): the task; the input (sequences of predicted
  cortical maps with 20,484 vertices); the model size (width 256, 4 Transformer layers, 8 heads, dropout 0.2,
  sequence length 20); 100 epochs, batch size 8, learning rate 1e-4, weight decay 1e-4, patience 80; the
  checkpoint name and key; the evaluation metrics.
- Assumptions: the exact layers (linear projection, learned positions, standard Transformer encoder, mean pooling,
  linear head), AdamW, the mean-squared-error loss, the data layout, per-clip standardisation and a random 10 %
  held-out set.

### `src/ENMAmiddle/deploy/enma_inference_node_perception.py`: robot node with perception input

On the Go2, ENMA read the person's relative position and velocity from a separate perception node. That version of
the inference node, and the perception node itself, stayed on the robot's computer. The file that survived,
`enma_inference_node.py` (kept unchanged), is an earlier version that fills the nine non-command inputs with zeros
and loads a checkpoint named `model_4650.pt`.

- Copied from the surviving node: controller handling, model loading, use of the policy mean, output clamps, the
  layout of the published `Twist`.
- Taken from the training environment: the order and meaning of the 12 inputs.
- Assumptions: topic names and message types (`nav_msgs/Odometry` on `/enma/human_state`, `/sportmodestate`), the
  0.5 s timeout after which the node falls back to zeros, and the frame of the published values.
- It has not been run on a robot. The functions that do not need ROS are covered by `tests/unit/test_deploy_node.py`.

### `src/ENMAmiddle/isaaclab_env/register_envs_template.py`

The gymnasium registration lived inside the laboratory's copy of `unitree_rl_lab`. This template was reconstructed
from how the scripts use the task ids; the mapping from task id to configuration class is an assumption.

### Parts of `tests/evaluation/run_evaluation.py`

The evaluation script that survived is an earlier version than the one behind the paper's tables. The following
parts of the file in this repository were reconstructed from the paper (Section IV-C) and are not original:

| Part | Basis |
|---|---|
| ENMA's correction added on top of the A* command | The paper describes "ENMA + A*" this way. In the surviving script the planner was not called when an ENMA policy was loaded, so its "+ A*" and "+ Nominal" configurations sent the same commands. |
| Valence and arousal per episode (camera frames, 16-frame clips, Caesar, mean over the episode) | Described in the paper. The surviving script recorded no affect scores. The frame format and capture interval are those of the training loop. |
| Episode conditions: no navigation target with probability 0.3, a person who ignores the robot with probability 0.5 | Probabilities from the paper. The mechanism (a `forced_scenario` attribute and the environment's `human_mode` field) is an assumption. |
| 20 s episodes when the robot has no target | Assumption (the episode length used in training). The surviving script counted such an episode as completed at its first step. |
| `--deterministic` option | Added. By default the script samples from the policy, as the surviving script did. |

**The planner is not the one described in the paper.** The paper's A* baseline gives way to the person and averages
0.24 m/s. The planner here is the surviving one (moved to `tests/evaluation/astar.py` unchanged); it has no such rule,
and the rule's parameters are not known, so it was not reconstructed. This script is therefore not expected to
reproduce the paper's tables, and it has not been run (see section 6).

### `src/demo_policy.py`, `tests/unit/`, documentation

Written for this release. `src/demo_policy.py` runs the policy on one observation; without a checkpoint it uses
untrained weights and says so.

## 3. Changes to surviving files

### 3.1 Portability (first release)

Fixed cluster paths were replaced by command-line arguments and environment variables in the files named in
section 1, and in `train_enma.py`, `enma_env_cfg.py` and `run_evaluation.py`. A third checkpoint that
`run_evaluation.py` loaded but never evaluated was removed. No algorithm, reward, network or numeric setting was
changed.

### 3.2 Clean-up and corrections (this release)

| File | Change | Effect on behaviour |
|---|---|---|
| `model/enma_snn.py`, `model/enma_policy.py` | Named constants, repeated code merged, an unused import removed, `act(deterministic=...)` added | None. Outputs are bit-identical to the original code on a checkpoint saved by the original code (section 6) |
| `training/enma_ppo_cfg.py` | Fields the loop never read were removed; `save_interval` 100 -> 50 (the loop always saved every 50 iterations and ignored the field); `mini_batch_size = 256` added (it was a default argument of the buffer) | None |
| `training/train_enma.py` | Split into functions; Caesar's definition, the affective bonus and the avoidance term moved into modules (section 3.3); PPO constants read from the config; unused imports and an unused teacher-wrapper object removed; diagnostic prints removed, the log lines that `plot_metrics.py` reads kept; checkpoints are written under the repository root instead of the working directory; the simulation app is closed at the end | None intended. The two reward terms are tested against the original arithmetic |
| `training/train_enma.py` | **`--seed` is now applied** to the environment and to PyTorch | Changes behaviour. The original script accepted `--seed` but never used it, so the training run behind the paper was not seeded |
| `isaaclab_env/enma_env_cfg.py` | Four lines: an optional `forced_scenario` attribute that fixes the scenario at reset | None unless the attribute is set; only the evaluation script sets it |
| `tests/evaluation/run_evaluation.py` | Rewritten around the surviving logic; planner and statistics moved into modules; the reconstructed parts of section 2 added; default 30 -> 15 episodes; default checkpoint names `model_2671.pt` and `model_5550.pt`; added table rows (total steps, minimum distance, valence, arousal) | See the corrections below |

Corrections to the surviving evaluation script:

1. **Falls and timeouts.** The environment returns the same flag for "terminated" and "truncated", and the script
   stored both, so a fall was also counted as a timeout. A termination is now recorded as a fall only (the
   environment's own time limit is longer than the evaluation's, so it cannot be a timeout).
2. **Values read after the automatic reset.** On the terminating step the environment had already reset itself,
   and the script added the jump to the new start position to the path length and read the minimum distance and
   body angles from the new episode. The episode now ends before these are read.
3. **Episodes without a navigation target** were counted as completed at the first step. They now run for 20 s and
   assign no waypoints.

### 3.3 Code moved into its own module

`src/caesar/model.py` (network and input format of Caesar, previously defined inside `train_enma.py`),
`src/ENMAmiddle/rewards/affect_bonus.py`, `src/ENMAmiddle/rewards/avoidance.py`, `tests/evaluation/astar.py` and
`tests/evaluation/metrics.py` contain code taken from the original `train_enma.py` and `run_evaluation.py`. The
arithmetic is unchanged; names, constants and comments are new.

## 4. Known issue left unchanged

**Avoidance term, coordinate frames.** `train_enma.py` computes the robot-person distance for the avoidance term
from the person's position relative to the origin of its environment and the robot's position in world
coordinates. The two share a frame only for an environment whose origin is (0, 0). With 64 environments placed on
Isaac Lab's default grid no origin is at (0, 0), in which case the term would have been inactive during training;
this has not been confirmed by a run. The line is kept as it was, with a comment, because the evaluated
checkpoints were trained with it.

## 5. Missing

These files were stored on the laboratory cluster or on the robot and were not recovered:

| Item | Note |
|---|---|
| ENMA checkpoint, best affective reward (iteration 5,550) | `model_5550.pt` of training run `2026-06-29_10-35-15` |
| ENMA checkpoint, best total return (iteration 2,671) | According to the author's records it was saved separately as `model_2671.pt` and copied to `model_0.pt` for the evaluation scripts. The surviving training script saves every 50 iterations and contains no code that would save iteration 2,671 |
| Caesar weights (`best_model.pth`), teacher weights and model code | |
| Original training scripts of Caesar and of the SwiFT stage | Re-implemented, section 2 |
| Robot inference node with perception input, and the perception node | Re-implemented in part, section 2 |
| gymnasium registration, human avatar asset | Template in `register_envs_template.py`; asset path in `docs/REPRODUCING.md` |
| The version of the evaluation script that produced Tables IV and V | Section 2 |
| **All run outputs**: the log and checkpoints of the training run, and the per-episode output of the 15-episode evaluation run reported in the paper | This repository contains no run outputs |

## 6. What was checked, and what was not

Checked on a laptop without Isaac Lab (Windows, Python 3.13, PyTorch 2.15 CPU, torchvision 0.29, snnTorch 1.0):

- `python -m pytest tests`: 44 tests pass (re-run on 6 December 2026). They cover the network and policy, GAE, the rollout buffer, the two
  reward terms (against a line-for-line copy of the original arithmetic), Caesar's input format and clip scoring,
  the planner, the summary statistics and the ROS-free parts of the robot node.
- The edited `enma_snn.py` and `enma_policy.py` give bit-identical means, samples, log-probabilities, values and
  entropies to the original files on a checkpoint saved by the original code.
- The planner in `tests/evaluation/astar.py` returns the same waypoint as the original class in 400 random cases.
- `src/caesar/train_caesar.py` and `src/teacher_pipeline/swift/train_swift.py` train, save and evaluate on small synthetic
  datasets (Caesar with a small stand-in network for speed; the real `r3d_18` forward pass is covered by a test).

Not run: everything that needs Isaac Lab (`train_enma.py`, `enma_env_cfg.py`, `run_evaluation.py`, `play.py`),
the ROS 2 nodes on a robot, and the teacher pipeline. These files were checked for syntax only.

## 7. Removed from this copy

- Output files of two earlier runs that are not the runs reported in the paper: an evaluation run of 9 July 2026
  (30 episodes, made with the earlier evaluation script) and a short debugging training run of 1 July 2026
  (checkpoint and log).
- The working draft `paper/enma-18.pdf`, replaced by the published preprint.

## 8. Added in the December 2026 release

- `prototypes/early_middleware_2026/`: the first version of the middleware from June 2026, copied unchanged from
  the earlier public repository `ProgramHamza/ENMA` (only `__pycache__` folders and a third-party human avatar asset
  were left out). It is not the code behind the paper; see `prototypes/README.md`.
- `paper/source/`: the LaTeX source and figure files of preprint v1. Internal review comments (lines starting with
  `%`) were removed; the text is unchanged.
- `paper/poster/`, `docs/images/`: the A0 poster and photos. Metadata (EXIF) was removed from the photos.
- Folder layout: on 6 December 2026 the code was moved into `src/`, the evaluation scripts into `tests/evaluation/`
  and the unit tests into `tests/unit/`. Only import paths and file paths changed. The diffs in `docs/patches/`
  were made before this move and use the old paths (for example `ENMAmiddle/...` instead of `src/ENMAmiddle/...`).
