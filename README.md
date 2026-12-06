# ENMA: Emotionally-Aware Neuromorphic Motion Adaptation

Code accompanying the preprint **"ENMA: Integrating Human Affect into Reinforcement Learning for Legged
Locomotion"** (Marek Hromada, Jun Miura; Active Intelligent Systems Laboratory, Toyohashi University of
Technology). Preprint, version 1: [doi.org/10.5281/zenodo.24243977](https://doi.org/10.5281/zenodo.24243977).

ENMA is a small learned **middleware policy** for a quadruped robot. It sits between a navigation planner (or a
teleoperator) and the robot's existing walking controller, observes the nearest person, and adds a bounded 6-D
correction to the commanded motion. The walking controller itself is never retrained or modified. The reward that
teaches ENMA comes from **Caesar**, a video model that predicts human valence and arousal, so no human raters are
needed during training.

![ENMA architecture](docs/images/architecture.png)

Video of the real Unitree Go2: <https://www.youtube.com/watch?v=ZvLrn8Owd1M>

| | | |
|---|---|---|
| ![Go2 1](docs/images/go2_real_1.jpeg) | ![Go2 2](docs/images/go2_real_2.jpeg) | ![Go2 3](docs/images/go2_real_3.jpeg) |

> **Read [`DISCLAIMER.md`](DISCLAIMER.md) first.** Part of this repository is the surviving original code and part
> was written after the experiments, because the rest stayed on the laboratory cluster and on the robot. The
> disclaimer lists every such file, every change to an original file, the known problems in the surviving code,
> where the code differs from the paper, and what is missing. The trained weights and the run outputs behind the
> paper are not in this repository.

## How it works

```
OFFLINE (teacher -> student)
  video  ->  TRIBE v2 (predicted cortical activity)  ->  SwiFT-style Transformer  ->  valence / arousal pseudo-labels
                                                                                         |
                                                                       trains  Caesar (3D ResNet-18 student)

ONLINE (reinforcement learning in NVIDIA Isaac Lab)
  simulated person's first-person camera  ->  Caesar  ->  valence / arousal  ->  affective bonus
                                                                                     |
  planner command + person's state (12-D)  ->  ENMA (spiking actor)  ->  6-D correction  ->  walking controller  ->  Go2
                                                ^                                                    |
                                                +---------------------  PPO update  <----------------+
```

## Results at a glance (preprint v1, simulation, 15 episodes per configuration)

All affect scores are Caesar's predictions, not human ratings.

| Configuration | Mean valence | Mean arousal | Waypoint completion | Mean speed |
|---|---|---|---|---|
| A* baseline | 0.0789 | -0.0599 | 10.7 % | 0.24 m/s |
| ENMA (best total return) + A* | 0.1096 (+38.9 %) | -0.0743 (calmer) | 14.6 % | 0.75 m/s |
| ENMA (best affective reward) + A* | 0.1237 (+57 %) | -0.0883 | 9.2 % | 1.21 m/s |
| Nominal (PD) baseline | 0.1051 | -0.0616 | 16.5 % | 1.04 m/s |
| ENMA (best total return) + Nominal | 0.0930 | -0.0640 | 14.6 % | 1.14 m/s |
| ENMA (best affective reward) + Nominal | 0.1177 (+12 %) | -0.0820 | 5.3 % | 1.54 m/s |

The affect-optimised checkpoint raises predicted valence most but completes fewer waypoints and rolls more (+27 % maximum roll), a trade-off the preprint reports openly. With the Nominal controller, ENMA does not improve waypoint completion. On the real Go2, about 45 minutes of qualitative trials covered four scenarios (head-on and sideways avoidance of a person, alternating pitch during sideways motion, proximity-based motion change); excerpts are in the [video](https://www.youtube.com/watch?v=ZvLrn8Owd1M). Full tables: Section IV of the [preprint](paper/ENMA_preprint_v1.pdf).

## Try it in one minute

The policy network needs only PyTorch and snnTorch, no simulator:

```bash
pip install torch snntorch
```

```bash
python src/demo_policy.py --human_x 0.8 --human_y 0.3
```

It prints the 12 inputs, the 6 bounded corrections and the command passed to the walking controller. Without
`--checkpoint` the weights are untrained, so the numbers show the data flow, not the learned behaviour.

Run the tests (they also need `torchvision` and `pytest`):

```bash
python -m pytest tests
```

## Repository map

```
enma_work_full/
├── src/                 the code
│   ├── ENMAmiddle/      spiking policy, PPO training, rewards, Isaac Lab environment, robot nodes
│   ├── caesar/          student affect model that produces the reward
│   ├── teacher_pipeline/  TRIBE v2 + SwiFT teacher and the video data pipeline
│   └── demo_policy.py   runs the policy on a laptop, no simulator needed
├── tests/
│   ├── unit/            44 unit tests that run without a simulator
│   └── evaluation/      evaluation script, A* baseline, statistics, training-curve plots
├── checkpoints/         walking policy and the list of model files that are not included
├── paper/               preprint PDF, LaTeX source, A0 poster
├── docs/                architecture, how to reproduce, diffs of the edited files, images
└── prototypes/          first version of the middleware (June 2026)
```

| Folder | What is inside | Start with |
|---|---|---|
| [`src/ENMAmiddle/`](src/ENMAmiddle/) | **The core contribution**: spiking policy, PPO training loop, reward terms, Isaac Lab environment, robot nodes | [`model/enma_snn.py`](src/ENMAmiddle/model/enma_snn.py), [`training/train_enma.py`](src/ENMAmiddle/training/train_enma.py) |
| [`src/caesar/`](src/caesar/) | The student affect model (3D ResNet-18) that produces the reward | [`model.py`](src/caesar/model.py) |
| [`src/teacher_pipeline/`](src/teacher_pipeline/) | TRIBE v2 + SwiFT teacher that produces the pseudo-labels, and the video data pipeline | [`README.md`](src/teacher_pipeline/README.md) |
| [`tests/unit/`](tests/unit/) | 44 unit tests that run without a simulator (`python -m pytest tests`) | [`test_rewards.py`](tests/unit/test_rewards.py) |
| [`tests/evaluation/`](tests/evaluation/) | Evaluation script, baseline planner, summary statistics, training-curve plots | [`run_evaluation.py`](tests/evaluation/run_evaluation.py) |
| [`checkpoints/`](checkpoints/) | The walking policy, and a list of the model files that are not included | [`README.md`](checkpoints/README.md) |
| [`paper/`](paper/) | The preprint (PDF), its LaTeX source and the A0 poster | [`ENMA_preprint_v1.pdf`](paper/ENMA_preprint_v1.pdf) |
| [`docs/`](docs/) | Architecture notes, how to reproduce, diffs of the edited files | [`ARCHITECTURE.md`](docs/ARCHITECTURE.md) |
| [`docs/images/`](docs/images/) | Diagrams, the Go2 photos, the lab in Toyohashi and the AMAVET national final | below |
| [`prototypes/`](prototypes/) | The first version of the middleware (June 2026): MLP and spiking variants with hand-designed rewards, before Caesar | [`README.md`](prototypes/README.md) |

## Reading order (about 10 minutes)

1. [`src/ENMAmiddle/model/enma_snn.py`](src/ENMAmiddle/model/enma_snn.py): the policy network in 100 lines. Four layers of
   256 leaky integrate-and-fire neurons, 16 timesteps per action, a non-spiking readout, bounded outputs.
2. [`src/ENMAmiddle/rewards/affect_bonus.py`](src/ENMAmiddle/rewards/affect_bonus.py): the affective reward. How camera
   frames become 16-frame clips, how Caesar scores them, and the formula `0.375 x [(V + A) + (dV + dA)]`.
3. [`src/ENMAmiddle/training/train_enma.py`](src/ENMAmiddle/training/train_enma.py): the PPO loop. `collect_rollout`
   gathers experience, `rollout_affect_bonus` adds the reward, `ppo_update` changes the policy.
4. [`src/ENMAmiddle/isaaclab_env/enma_env_cfg.py`](src/ENMAmiddle/isaaclab_env/enma_env_cfg.py): the 12-D observation, the
   five human scenarios, and `_step_impl`, where the correction is added to the nominal command.
5. [`tests/evaluation/run_evaluation.py`](tests/evaluation/run_evaluation.py): the six configurations, the seeded episodes and
   the recorded measures.

## What you can and cannot run

| | Needs | State |
|---|---|---|
| `src/demo_policy.py`, `tests/` | PyTorch, snnTorch (tests: also torchvision, pytest) | Run and pass on a laptop |
| `src/caesar/train_caesar.py`, `src/teacher_pipeline/swift/train_swift.py` | PyTorch, torchvision, OpenCV, your own data | Re-implementations; run on small synthetic data only |
| `src/ENMAmiddle/training/*`, `tests/evaluation/run_evaluation.py` | NVIDIA Isaac Lab, `unitree_rl_lab`, the missing weights | Not run since the files were edited; see [`docs/REPRODUCING.md`](docs/REPRODUCING.md) |
| `src/ENMAmiddle/deploy/*` | ROS 2 on a Unitree Go2 | The original node ran on the robot; the perception version is a re-implementation that has not |

## Gallery

| Go2 in the AISL lab | The lab | Testing with a person |
|---|---|---|
| ![](docs/images/lab/go2_in_the_aisl_lab.jpg) | ![](docs/images/lab/go2_lab_wide.jpg) | ![](docs/images/lab/go2_with_a_person.jpg) |

### Presentation and awards

ENMA won the Robotics and Intelligent Machines category at the national final of AMAVET's Festival of Science and
Technology (Bratislava, 16-17 November 2026), qualified for Regeneron ISEF 2027 as one of two Slovak projects, and
received the National Centre of Robotics prize.

| National final | On stage | Diplomas |
|---|---|---|
| ![](docs/images/presentation/fvat2026_name_on_screen.jpg) | ![](docs/images/presentation/fvat2026_stage_with_diploma.jpg) | ![](docs/images/presentation/fvat2026_diplomas_isef_and_nacero.jpg) |

[![ENMA A0 poster](paper/poster/ENMA_A0_preprint_v1_preview.jpg)](paper/poster/ENMA_A0_preprint_v1.pdf)

## Use of AI

Code written or changed after the experiments (November 2026) was written with the help of an AI coding assistant
(Anthropic's Claude); [`DISCLAIMER.md`](DISCLAIMER.md) lists every such file and states that none of it produced a
model, number or figure in the paper. The experiments, training runs, robot trials and measurements are the
authors'.

## Main dependencies

PyTorch, torchvision, [snnTorch](https://github.com/jeshraghian/snntorch), NVIDIA Isaac Sim /
[Isaac Lab](https://github.com/isaac-sim/IsaacLab), [`unitree_rl_lab`](https://github.com/unitreerobotics/unitree_rl_lab),
gymnasium, numpy, pandas, OpenCV, tqdm; for the teacher pipeline also TRIBE v2 (`facebook/tribev2`), `yt_dlp` and
`filelock`; for the robot ROS 2 with the `unitree_go` messages. See [`requirements.txt`](requirements.txt).

## Acknowledgements

ENMA builds on TRIBE / TRIBE v2 (d'Ascoli et al.), SwiFT (Kim et al.), the POPSAN population-coded spiking actor
(Tang et al.), snnTorch, NVIDIA Isaac Lab and Unitree's `unitree_rl_lab`. The physical experiments used a Unitree
Go2.

## Citation

```
M. Hromada, J. Miura, "ENMA: Integrating Human Affect into Reinforcement Learning for Legged Locomotion,"
preprint, version 1, Zenodo, November 2026. doi:10.5281/zenodo.24243977
```

See also [`CITATION.cff`](CITATION.cff).

## License

The code in this repository is released under the [MIT License](LICENSE). The preprint in [`paper/`](paper/) is
published on Zenodo under CC BY 4.0. Third-party models, frameworks and code (TRIBE v2, SwiFT, Isaac Lab,
`unitree_rl_lab` and others) keep their own licenses.
