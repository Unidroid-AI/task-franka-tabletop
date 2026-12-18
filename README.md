<div align="center">

<a href="https://unidroid.ai">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/Unidroid-AI/.github/main/profile/assets/logo-horizontal-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/Unidroid-AI/.github/main/profile/assets/logo-horizontal-light.svg">
    <img alt="Unidroid" src="https://raw.githubusercontent.com/Unidroid-AI/.github/main/profile/assets/logo-horizontal-light.svg" width="320">
  </picture>
</a>

### task-franka-tabletop: Franka tabletop manipulation

A Unidroid challenge environment for NVIDIA Isaac Lab. Franka, Robotiq 2F-85, 8-D joint positions.

[![Isaac Sim](https://img.shields.io/badge/IsaacSim-6.1-silver.svg)](https://docs.omniverse.nvidia.com/isaacsim/latest/overview.html)
[![Isaac Lab](https://img.shields.io/badge/IsaacLab-3.0-silver)](https://isaac-sim.github.io/IsaacLab)
[![Python](https://img.shields.io/badge/python-3.12-blue.svg)](https://docs.python.org/3/whatsnew/3.12.html)
[![License](https://img.shields.io/badge/license-BSD--3--Clause-blue.svg)](LICENSE)

[**Website**](https://unidroid.ai) &nbsp;|&nbsp; [**Challenges**](https://unidroid.ai/challenges) &nbsp;|&nbsp; [**Docs**](https://unidroid.ai/docs) &nbsp;|&nbsp; [**Discord**](https://discord.gg/t9bffmszS4) &nbsp;|&nbsp; [**X**](https://x.com/UnidroidAI)

</div>

---

A **Franka** arm with a **Robotiq 2F-85** gripper follows a language instruction on a table. This is the Isaac Lab
environment a Unidroid Franka tabletop submission is scored on.

| | |
|---|---|
| **Simulator** | NVIDIA Isaac Sim 6.1 + Isaac Lab 3.0 |
| **Action** | 8 values: 7 absolute arm joints [rad] and a gripper command |
| **Rates** | Physics 120 Hz, commands every 8 steps (15 Hz) |
| **Cameras to brain** | `cam_exterior_left`, `cam_exterior_right`, `cam_wrist` at 720×1280 |
| **Success** | The task predicate holds for 0.5 s |
| **Eval** | [isaac-eval](https://github.com/Unidroid-AI/isaac-eval) with `configs/task-franka-tabletop.yaml` |

## Observation

| Key | Shape | Unit |
|---|---|---|
| `cam_exterior_left`, `cam_exterior_right`, `cam_wrist` | `[N, 720, 1280, 3]` uint8 | image |
| `joint_pos` | `[N, 7]` | rad |
| `gripper_pos` | `[N, 1]` | 0 open, 1 closed |
| `eef_pose` | `[N, 7]` | m and wxyz quaternion, robot-root frame |
| instruction | string per env | passed at episode start |

The two exterior cameras are the same over-shoulder view from opposite sides. `cam_wrist` looks out from the gripper.
`cam_front` is recorded for review only and is not sent to the brain.

The reference brain resizes the left exterior and wrist views to 180×320 and converts a relative action chunk to
absolute joint targets (horizon 8).

Mounting `/output/videos` writes `front_<job_id>.mp4`, `exterior_left_<job_id>.mp4` and `wrist_<job_id>.mp4` per shard,
720×1280, with the shard's environments in a 4×4 grid (env 0 top left).

## Task

Gym id: `Unidroid-FrankaTabletop-Envhub-Play-v0`, discovered by `./isaaclab.sh` through the `isaaclab.tasks` entry point.

The phase bundle supplies each scene and instruction. Later phases use other bundles with different seeds, layouts and
wording. The bundle is, in order: the `bundle_path` argument or `ISAAC_EVAL_BUNDLE_DIR`, then
`~/.unidroid/bench-cache/<env_id>/bundle`, then the EnvHub download.

The `schema` key of the bundle's `manifest.yaml` says where each scene file is:

| `schema` | Scene file | Scene id | Bundles |
|---|---|---|---|
| absent or `tabletop/1` | `scenes/<task_id>-<scene_id>.json` | the file's `scene_id` | `franka-tabletop-v0`, `-v1` |
| `tabletop/2` | `tasks/<task_id>.json` | the task's `layout` | tabletop-bench-gen output (`franka-tabletop-v2`, `-v3`) |

`franka_tabletop.scenes.layout` is the only code that knows these paths; `isaac-eval` reads the same key.

### Axes

`franka_tabletop.axes:tags_for` tells `isaac-eval` which levels each episode has, so results can be broken down by
**skill** (into a container, place on or stack, other), **horizon** (1, 2 or 3+ things to get done), **clutter**
(placements no success check mentions: sparse 0-3, medium 4-9, dense 10+) and **scene** (the background). It only
reads the scene file; it needs no change to the bundle, predicates, environment or
scoring, and imports neither Isaac nor torch. The thresholds are constants in `axes.py`.

## Install

Inside an Isaac Lab 3.0 environment:

```bash
pip install -e .
```

## License

[BSD-3-Clause](LICENSE). Copyright (c) 2026 Unidroid.
