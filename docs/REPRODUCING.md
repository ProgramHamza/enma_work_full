# Reproducing the experiments

The experiments ran on the laboratory's workstation cluster. This page lists what is needed to run the code
again. Two limits apply (details in [`../DISCLAIMER.md`](../DISCLAIMER.md)):

- The trained weights are not in this repository, so training has to be repeated from scratch, starting with
  Caesar and its teacher labels.
- The Isaac Lab scripts have not been run since they were edited, and the evaluation script is not the version
  that produced the paper's tables. A new run is a new experiment, not a reproduction of those tables.

## 1. Software

- NVIDIA Isaac Sim with Isaac Lab (the original runs used a conda environment named `isaacsim51`).
- [`unitree_rl_lab`](https://github.com/unitreerobotics/unitree_rl_lab): Go2 assets, locomotion `mdp` terms and
  the Go2 velocity task that `enma_env_cfg.py` extends.
- The Python packages in [`../requirements.txt`](../requirements.txt).
- For the teacher pipeline: TRIBE v2 (`facebook/tribev2`) and the SwiFT model code.
- For the robot: ROS 2 with the `unitree_go` message package.

## 2. Setting up the environment

1. Clone this repository next to (or inside) an Isaac Lab checkout and install `unitree_rl_lab`.
2. Copy `src/ENMAmiddle/isaaclab_env/enma_env_cfg.py` to
   `unitree_rl_lab/source/unitree_rl_lab/unitree_rl_lab/tasks/locomotion/robots/go2/enma_env_cfg.py`
   (the scripts import it from there).
3. Register the two task ids with the template in `src/ENMAmiddle/isaaclab_env/register_envs_template.py`. The
   mapping in that file is a reconstruction; check it.
4. Set the environment variables:

| Variable | Meaning | Default |
|---|---|---|
| `ENMA_ROOT` | Root of this repository (needed because the environment file lives inside `unitree_rl_lab`) | two folders above `enma_env_cfg.py` |
| `ENMA_LL_POLICY` | Low-level walking policy | `$ENMA_ROOT/checkpoints/low_level_locomotion/policy.pt` |
| `ENMA_HUMAN_USD` | USD file of the human avatar | `$ENMA_ROOT/ENMAmiddle/assets/humans/male_adult_medical_01/male_adult_medical_01.usd` |
| `ENMA_CAESAR_CKPT` | Caesar weights | `checkpoints/caesar/best_model.pth` |
| `UNITREE_RL_LAB_SRC` | `unitree_rl_lab/source` directory | `<repo>/unitree_rl_lab/source` |
| `ENMA_TEACHER_ROOT` | Folder with `models/tribev2`, `models/swift`, `models/swiftold` | `teacher_models` |
| `ENMA_POLICY_CKPT` | Checkpoint loaded by the robot node with perception input | `~/enma_deploy/model.pt` |

## 3. Files that are not included

| Needed by | File | Where to put it |
|---|---|---|
| training (affective bonus), evaluation (affect scores) | Caesar weights `best_model.pth` | `checkpoints/caesar/` |
| evaluation | ENMA checkpoints `model_2671.pt` and `model_5550.pt` | `checkpoints/enma/` |
| environment | Human avatar USD asset (`male_adult_medical_01`) | `src/ENMAmiddle/assets/humans/male_adult_medical_01/` |
| teacher pipeline | TRIBE v2 and SwiFT weights and model code | folder given by `$ENMA_TEACHER_ROOT` |

If the Caesar weights are missing, `train_enma.py` prints a warning and trains without the affective bonus.

## 4. Commands (from the repository root)

```bash
# 1. teacher labels and Caesar (see src/teacher_pipeline/README.md and src/caesar/README.md)
python src/caesar/train_caesar.py --data_root data/saved_mri --out_dir checkpoints/caesar

# 2. ENMA; checkpoints go to src/ENMAmiddle/checkpoints/<timestamp>/model_<iteration>.pt
python src/ENMAmiddle/training/train_enma.py --headless --num_envs 64 --seed 42 \
    --caesar_ckpt checkpoints/caesar/best_model.pth

# 2b. control: the same training without the affective bonus
python src/ENMAmiddle/training/train_enma.py --headless --num_envs 64 --seed 42 --no_affect

# 3. training curves from the log of step 2
python tests/evaluation/plot_metrics.py --ckpt-root src/ENMAmiddle/checkpoints --logs train_enma.log

# 4. evaluation of the six configurations; outputs go to tests/evaluation/results/
python tests/evaluation/run_evaluation.py --headless \
    --enma_return_ckpt checkpoints/enma/model_2671.pt \
    --enma_affect_ckpt checkpoints/enma/model_5550.pt \
    --caesar_ckpt checkpoints/caesar/best_model.pth

# roll out a checkpoint and record the person's point of view
python src/ENMAmiddle/training/play.py --checkpoint <path/to/model.pt> --video
```

## 5. Checks that run without a simulator

```bash
python -m pytest tests
```

```bash
python src/demo_policy.py
```

## 6. Open points

1. Run the Isaac Lab scripts once to confirm that the edited files work.
2. Confirm the gymnasium registration.
3. Record package versions from a working Isaac Lab installation and pin them.
4. Check whether the avoidance term is active with 64 environments (see `DISCLAIMER.md`, section 4).
