# Prototypes

`early_middleware_2026/` is the first version of the ENMA middleware (June 2026), copied unchanged from the
earlier repository [`ProgramHamza/ENMA`](https://github.com/ProgramHamza/ENMA). It is kept to show how the project
started; **it is not the code behind the preprint.**

| Folder | What it is |
|---|---|
| `MLP/` | A multi-layer perceptron baseline (12 -> 256 -> 128 -> 64 -> 3) used to check the environment and rewards first |
| `SNN/` | The first spiking version (12 -> 64 LIF -> 32 LIF -> 3, rate-coded over 5 timesteps) |
| `env/` | The first Isaac Lab environment configuration |

How it differs from the final ENMA in [`../ENMAmiddle/`](../src/ENMAmiddle/):

- **3 outputs** (forward, sideways and turning velocity) instead of the final 6-D correction.
- **Hand-designed rewards** (`rewards/enma_rewards.py`) with placeholders marked "replace with CAESAR"; Caesar, the
  learned affect reward, did not exist yet.
- Smaller spiking network (2 layers instead of 4, 5 timesteps instead of 16).
- The READMEs call the walking controller "AUGUSTUS", a working name that was later dropped.

The human avatar asset (`male_adult_medical_01.usd`) of the original repository is not included here.
