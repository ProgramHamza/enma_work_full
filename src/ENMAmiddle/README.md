# ENMAmiddle: the ENMA middleware policy

This folder is the core of the project. The folder name is the original Python package name, so the imports in the
scripts (`from ENMAmiddle.model.enma_policy import ENMAPolicy`) resolve from the repository root.

Which files are original and which were written afterwards is listed in [`../DISCLAIMER.md`](../../DISCLAIMER.md).

## Files

| File | What it does |
|---|---|
| [`model/enma_snn.py`](model/enma_snn.py) | `ENMASNN`: the spiking actor. `ENMACritic`: the value network. |
| [`model/enma_policy.py`](model/enma_policy.py) | `ENMAPolicy`: actor + critic as a Gaussian policy for PPO. |
| [`training/train_enma.py`](training/train_enma.py) | Main script: rollouts in Isaac Lab, reward terms, GAE, PPO update, checkpoints. |
| [`training/enma_ppo_cfg.py`](training/enma_ppo_cfg.py) | PPO settings. |
| [`training/gae.py`](training/gae.py) | Generalised Advantage Estimation. |
| [`training/rollout_buffer.py`](training/rollout_buffer.py) | Rollout storage and shuffled minibatches. |
| [`training/play.py`](training/play.py) | Runs a trained checkpoint in simulation; can record the person's point-of-view video. |
| [`rewards/affect_bonus.py`](rewards/affect_bonus.py) | The affective reward: subwindows, Caesar scores, the bonus formula. |
| [`rewards/avoidance.py`](rewards/avoidance.py) | The hand-written avoidance term. |
| [`rewards/swifttribe_enma_plugin.py`](rewards/swifttribe_enma_plugin.py) | Wrapper around the TRIBE v2 + SwiFT teacher. Not called during training (too slow); the reward uses Caesar. |
| [`isaaclab_env/enma_env_cfg.py`](isaaclab_env/enma_env_cfg.py) | Isaac Lab environment: scene, human scenarios, observation, command fusion, call of the walking policy. |
| [`isaaclab_env/register_envs_template.py`](isaaclab_env/register_envs_template.py) | Reconstructed gymnasium registration for the two task ids (template). |
| [`deploy/enma_inference_node.py`](deploy/enma_inference_node.py) | ROS 2 node that ran the policy on the Unitree Go2 and published `/cmd_vel`. An earlier version: it fills the nine non-command inputs with zeros. |
| [`deploy/enma_inference_node_perception.py`](deploy/enma_inference_node_perception.py) | **Re-implementation, not the original.** The later node read the person's relative position and velocity from a perception node; that version stayed on the robot. Topic names and message types are assumptions, and it has not been run on a robot. |

## The policy network (`model/enma_snn.py`)

```
obs (12) -> FC(256) -> LIF1 -> FC(256) -> LIF2 -> FC(256) -> LIF3 -> FC(256) -> LIF4
         -> mean firing rate over T = 16 timesteps (256 values in [0, 1])
         -> FC(256 -> 6), non-spiking readout (signed values)
         -> tanh x per-dimension bound
```

- LIF neurons are `snntorch.Leaky` with membrane decay `beta = 0.9` (learnable), threshold 1.0 and a fast-sigmoid
  surrogate gradient. Membrane potentials persist between actions and are reset at episode boundaries (`reset()`).
- Output bounds (`ACTION_BOUNDS`): `0.3, 0.2, 0.1, 0.3, 0.3, 0.5` for the six correction channels.
- The critic is a plain MLP `12 -> 256 -> 256 -> 128 -> 1` with ReLU.
- `ENMAPolicy` treats the actor output as the mean of a Gaussian with a learned, state-independent `log_std`
  (initialised to -0.5). Training samples from it; the robot node uses the mean.

## Observation (12 values, `isaaclab_env/enma_env_cfg.py`)

| Term | Size | Meaning |
|---|---|---|
| `nav_cmd` | 3 | Nominal command from the navigation stack (vx, vy, yaw) |
| `robot_vel` | 3 | Robot base velocity (vx, vy, yaw rate) |
| `human_rel_pos` | 2 | Person's position relative to the robot (x, y) |
| `human_rel_vel` | 2 | Person's velocity relative to the robot (x, y) |
| `task_state` | 1 | 1.0 normally, 2.0 when the person is closer than 1.5 m |
| `human_dist` | 1 | Distance to the person |

The person's position and the distance are computed from values in two different frames; see `DISCLAIMER.md`,
section 4.

## How the correction is applied (`_step_impl` in `enma_env_cfg.py`)

```python
final_cmd[:, :3]  = nav_cmd + action[:, :3]        # robot moving: nominal command + correction
final_cmd[:, :3]  = action[:, :3]                  # robot_stationary configuration: correction only
final_cmd[:, 3:6] = action[:, 3:6] * action_scale  # action_scale = (1, 0.3, 0.3)
```

`final_cmd` is written into the command slots of the low-level observation, and the pre-trained walking policy
(`checkpoints/low_level_locomotion/policy.pt`, a 48-input / 12-output MLP) produces the joint targets. With
`use_new_ll_policy = False` (the default) the walking policy receives only the first three command channels, so
the three body-orientation corrections do not reach the simulated robot; a walking policy that accepts all six
is supported through `use_new_ll_policy = True`.

## Reward (`training/train_enma.py`)

1. **Locomotion reward** from the Isaac Lab reward manager (the `unitree_rl_lab` Go2 terms; velocity tracking,
   flat orientation and nominal joint position are set to weight 0 in `ENMAEnvCfg`). Clamped to [-50, 50].
2. **Avoidance term** ([`rewards/avoidance.py`](rewards/avoidance.py)): `+5 x |a_xy|` when the person is within
   1.8 m and the robot has no navigation target, an extra `+5 x |a_xy|` in the *cross* scenario, and `-8` within
   0.3 m. The distance fed to this term has a known frame issue and the term may have been inactive during
   training; see `DISCLAIMER.md`, section 4.
3. **Affective bonus** ([`rewards/affect_bonus.py`](rewards/affect_bonus.py)) from Caesar. The person's
   first-person camera is captured every 4 steps and converted to 180 x 320 grey frames. The rollout is split into
   3 subwindows of about one 16-frame clip each. For each subwindow and environment:

   ```python
   bonus = 0.375 * ((V + A) + (dV + dA))   # level of predicted affect + its change since the previous subwindow
   ```

   The bonus is added to every simulation step of that subwindow before GAE.

## PPO settings

From [`training/enma_ppo_cfg.py`](training/enma_ppo_cfg.py): 64 environments, 200 steps per rollout, 5 epochs,
minibatches of 256, Adam with learning rate 3e-4, clip 0.2, value coefficient 1.0, entropy coefficient 0.01,
gamma 0.99, lambda 0.95, gradient-norm clipping at 0.5, advantage normalisation. A checkpoint is saved every 50
iterations.

## Running

The scripts need Isaac Lab and `unitree_rl_lab`, with the environment file copied into
`unitree_rl_lab/.../robots/go2/` and registered as `Isaac-ENMA-Go2-v0`. See
[`../docs/REPRODUCING.md`](../../docs/REPRODUCING.md).

```bash
python src/ENMAmiddle/training/train_enma.py --headless --num_envs 64 --caesar_ckpt checkpoints/caesar/best_model.pth
```

```bash
python src/ENMAmiddle/training/train_enma.py --headless --num_envs 64 --no_affect
```

```bash
python src/ENMAmiddle/training/play.py --checkpoint <model.pt> --video
```

The network alone runs without a simulator: `python src/demo_policy.py` from the repository root.
