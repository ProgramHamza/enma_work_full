# ENMAmiddleMLP (MLP baseline)

## Overview
ENMAmiddleMLP is a Multi-Layer Perceptron (MLP) baseline designed to validate the environment and reward functions before transitioning to the SNN version. It maintains the same observation and action interfaces as ENMAmiddle.

## Architecture
- **Input:** 12 neurons (Observation vector)
- **Hidden Layer 1:** 256 neurons (ELU)
- **Hidden Layer 2:** 128 neurons (ELU)
- **Hidden Layer 3:** 64 neurons (ELU)
- **Output:** 3 neurons (Action space: [delta_vx, delta_vy, delta_yaw])
- **Output Scaling:** (Identical to SNN version)
  - `delta_vx`: [-0.3, 0.3] m/s
  - `delta_vy`: [-0.2, 0.2] m/s
  - `delta_yaw`: [-0.5, 0.5] rad/s

## Usage
### Running Training
```bash
python ENMAmiddleMLP/training/train_enma_mlp.py --num_envs 64 --headless
```

## Comparison with SNN
Both models use the same reward structure and environment. The MLP version serves as a performance baseline. Unlike the SNN version, the MLP is stateless and does not require membrane state management.

## CAESAR Integration Points
- `reward_doglike_movement` → replace with CAESAR valence score
- `reward_arousal_shape` → replace with CAESAR arousal score
- `penalty_negative_valence` → partially replace with CAESAR valence
- `penalty_human_contact` → KEEP (permanent)
- `penalty_jerk` → KEEP (permanent)
