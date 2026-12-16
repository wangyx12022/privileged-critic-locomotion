# Investigating Privileged Critic Information for Disturbance-Robust Locomotion

<sub>Alyssa Wang · Columbia University · ELEN 6885 Final Project · Fall 2026</sub>

[Project report (PDF, including appendices)](docs/report.pdf)

Can extra information available during simulation training help a robot recover from pushes? This project varies the inputs to the PPO critic while keeping the actor's observations and architecture fixed.

![Unitree G1 training architecture and illustrative MuJoCo push-recovery sequences for PPO and PPO + Foot](assets/overview.png)

## Setup

Use an NVIDIA GPU. From the repository root, run:

```bash
conda env create -f env.yaml
conda activate critic-locomotion
```

Install [Isaac Sim and Isaac Lab](https://isaac-sim.github.io/IsaacLab/v2.3.2/source/setup/installation/index.html) in the same environment. Checkpoints and binary robot assets are not included.

## Unitree G1

Train the 29-DoF G1 in Isaac Lab with [Unitree RL Lab](https://github.com/unitreerobotics/unitree_rl_lab) task code and evaluate push recovery in MuJoCo. Each method uses 4,096 parallel environments for 7,000 iterations.

| Method | Additional critic inputs | Dimensions |
| --- | --- | ---: |
| PPO | None | 0 |
| PPO + Foot | Foot contact flags and relative horizontal positions | 6 |
| PPO + CoM | Relative center-of-mass position and velocity | 6 |
| PPO + Impulse | Normalized horizontal impulse, absolute components, magnitude and one padding value | 6 |

- **Training** — Download the [G1 model](https://github.com/unitreerobotics/unitree_model) from `G1/29dof/usd/g1_29dof_rev_1_0/`. Keep `configuration/` beside the USD file and replace the path below.
- **Testing** — Copy the STL meshes referenced by [g1_29dof.xml](experiments/g1/g1_xml/g1_29dof.xml) from [Unitree MuJoCo](https://github.com/unitreerobotics/unitree_mujoco) into `experiments/g1/g1_xml/meshes/`.

```bash
python run.py g1 train --usd /path/to/g1_29dof_rev_1_0.usd --seeds 42
python run.py g1 test --seeds 42
```

To compare only PPO and PPO + Foot, append `--methods ppo feet` to both commands.

## Isaac Lab benchmarks

Compare PPO and PPO + Foot on H1, Cassie, Go2, A1, ANYmal-C and Spot. Each task uses 2,048 parallel environments and its default training budget. Testing applies 420 N horizontal pushes in Isaac Lab.

```bash
python run.py benchmark train --seeds 42
python run.py benchmark test --seeds 42
```

To run only A1, append `--tasks a1` to both commands.

## Outputs

Checkpoints and evaluation CSVs are stored under `runs/g1/` and `runs/benchmark/`. Each test command refreshes the suite's summary CSVs for the requested runs.

## License and acknowledgments

Original contributions are licensed under [BSD-3-Clause](LICENSE). This project builds on Isaac Lab, Unitree RL Lab, RSL-RL and MuJoCo. See [third-party notices](THIRD_PARTY.md) for upstream credits and licenses.
