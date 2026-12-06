# ENMAmiddle (SNN version)

## Overview
ENMAmiddle is a Spiking Neural Network (SNN) middle layer designed to sit between the navigation stack and AUGUSTUS. It leverages temporal dynamics and membrane state to carry context across timesteps, providing more fluid and responsive robot behavior.

## Architecture
- **Input:** 12 neurons (Observation vector)
- **Hidden Layer 1:** 64 LIF neurons (snntorch.Leaky, learnable beta)
- **Hidden Layer 2:** 32 LIF neurons (snntorch.Leaky, learnable beta)
- **Output:** 3 neurons (Action space: [delta_vx, delta_vy, delta_yaw])
- **Temporal Processing:** Rate coded over T=5 timesteps.
- **Output Scaling:** 
  - `delta_vx`: [-0.3, 0.3] m/s
  - `delta_vy`: [-0.2, 0.2] m/s
  - `delta_yaw`: [-0.5, 0.5] rad/s

## Usage
### Running Training
```bash
python ENMAmiddle/training/train_enma.py --num_envs 64 --headless
```

### Critical Implementation Note
The `reset(env_ids=None)` method MUST be called on every episode reset. Failure to do so will result in membrane state bleeding between episodes, causing instability.

## CAESAR Integration Points
- `reward_doglike_movement` → replace with CAESAR valence score
- `reward_arousal_shape` → replace with CAESAR arousal score
- `penalty_negative_valence` → partially replace with CAESAR valence
- `penalty_human_contact` → KEEP (permanent)
- `penalty_jerk` → KEEP (permanent)
