# Checkpoints

## Included

| File | What it is | Size |
|---|---|---|
| `low_level_locomotion/policy.pt` | Pre-trained **low-level walking policy** for the Go2 (TorchScript export of an `rsl_rl` MLP, 48 inputs -> 12 joint targets). ENMA sends its corrected command to this policy in simulation. It was not trained in this project. | 0.78 MB |
| `low_level_locomotion/policy.onnx` | The same kind of walking policy exported to ONNX. | 0.16 MB |

## Not included

These files were stored on the laboratory cluster in Japan and were not recovered.

| Model | Original location | Where the scripts expect it |
|---|---|---|
| ENMA, best total return (iteration 2,671), evaluated in the paper | training run `2026-06-29_10-35-15`; according to the author's records saved as `model_2671.pt` and copied to `model_0.pt` for the evaluation scripts | `checkpoints/enma/model_2671.pt` |
| ENMA, best affective reward (iteration 5,550), evaluated in the paper | training run `2026-06-29_10-35-15`, `model_5550.pt` | `checkpoints/enma/model_5550.pt` |
| Caesar student weights | `models/fast_cnn/checkpoints/best_model.pth` | `checkpoints/caesar/best_model.pth` |
| SwiFT-stage and TRIBE v2 weights | see [`../teacher_pipeline/`](../src/teacher_pipeline/) | folder given by `$ENMA_TEACHER_ROOT` |

Note on iteration 2,671: the training script in this repository saves a checkpoint every 50 iterations and has no
code that saves any other iteration.

## Format

An ENMA checkpoint is the `state_dict` of `ENMAPolicy`: `actor.fc1..fc4`, `actor.lif1..lif4`, `actor.fc_out`,
`critic.net.*` and `log_std`.

```python
import torch
from ENMAmiddle.model.enma_policy import ENMAPolicy

policy = ENMAPolicy(obs_dim=12, act_dim=6, num_envs=1, device="cpu")
policy.load_state_dict(torch.load("checkpoints/enma/model_2671.pt", map_location="cpu", weights_only=True))
```

Or from the command line: `python src/demo_policy.py --checkpoint checkpoints/enma/model_2671.pt`.
