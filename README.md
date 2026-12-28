# lll_deep_robot_learning

Our team playground for robot learning: SO-101 arms, [LeRobot](https://github.com/huggingface/lerobot),
MuJoCo simulation, and training policies on our own GPUs.

## Getting started

Requirements (host): **Linux**, Docker, VS Code with the *Dev Containers* extension.
For GPU training: an NVIDIA driver plus the
[NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html)
(check with `docker info | grep -i runtimes`: it should list `nvidia`).

1. Clone the repo and open it in VS Code.
2. Run **Dev Containers: Reopen in Container**. The first build takes a while: it downloads PyTorch.
3. In the container terminal:

   ```bash
   python scripts/check_env.py            # GPU, rendering, serial ports, cameras
   python scripts/check_env.py --viewer   # also pops up a MuJoCo window for 5 s
   ```

Without VS Code: `npx @devcontainers/cli up --workspace-folder .` then
`npx @devcontainers/cli exec --workspace-folder . bash`.

## The workflow

One loop: record demonstrations, train a policy on them, try it on the arm, repeat. The examples use
the `lego_box` task and a setup called `alice_desk`; each step links to its full instructions.

**Once:** [describe and calibrate your arm](setups/README.md), and
[set up Modal](shared/cloud_train/README.md#one-time-setup-modal) for cloud training. Then check it all:

```bash
hf auth login                                          # Hugging Face, with a token that can write
python scripts/check_setup.py --setup alice_desk       # never moves the arm
```

**1. [Record](scripts/README.md#record)** demonstrations. The arm moves at startup: make sure it's clear.

```bash
python scripts/record.py --setup alice_desk --task lego_box --session 01 --num-episodes 10 --display-data
```

**2. [Review](scripts/README.md#inspect-the-dataset-locally)** the episodes, and write your notes and the
bad ones in `recordings/lego_box_alice_desk_01.toml`, which `record.py` created.

```bash
lerobot-dataset-viz --repo-id lazy-learners-lair/lego_box_alice_desk_01 --episode-index 0
```

**3. [Push](scripts/README.md#push-the-dataset-to-hugging-face)** the dataset to the Hub, then commit the
recording file.

```bash
python scripts/push_dataset.py --setup alice_desk --task lego_box --session 01
```

**4. [Train](shared/cloud_train/README.md#run)** in the cloud. Copy a file in `training_runs/` under a new
name, set the run name and the dataset in it, and commit it. Add `--probe` first to estimate time and cost.

```bash
modal run --detach shared/cloud_train/modal_train.py --run training_runs/<run name>.toml
```

**5. [Run the policy](scripts/README.md#run-a-trained-policy-on-the-arm)** on the arm, keeping a hand near
Ctrl-C or the power switch.

```bash
python scripts/run_policy.py --setup alice_desk --task lego_box --policy lazy-learners-lair/<run name> --display-data
```

**6. [Evaluate](scripts/README.md#evaluate-a-policy)**, and decide what to record next. The protocol is
step 5 of the [Lego box plan](tasks/lego_box.md#steps).

```bash
python scripts/run_eval.py --setup alice_desk --task lego_box --variation stock --policy lazy-learners-lair/<run name>
```

## What the container gives you

| Thing | How |
|---|---|
| Python 3.12 + LeRobot + MuJoCo + PyTorch | `uv` env at `~/.venv`, already on `PATH`. Add deps with `uv add <pkg>` (commit `pyproject.toml` + `uv.lock`). |
| NVIDIA GPU | `hostRequirements.gpu: optional`: used when present, the container still starts without one. |
| SO-101 arm (USB serial) | Host `/dev` is mounted with access to `ttyACM*`/`ttyUSB*`, so plugging and unplugging works without a rebuild. Stable names live in `/dev/serial/by-id/`. |
| Cameras, gamepads, raw USB | `/dev/video*`, `/dev/input/*`, `/dev/bus/usb/*` |
| GUI windows (MuJoCo viewer, rerun) | X11 socket + `DISPLAY` forwarded (works on Wayland through XWayland). |
| Claude Code | Installed in the image. Your host `~/.claude/` and `~/.claude.json` are mounted, so you keep the same login, settings, plugins, memory and session history. The repo is mounted at the **same path as on your host**, so host and container share the same Claude project. |
| Caches | uv and Hugging Face caches (datasets, models) live in Docker volumes and survive rebuilds. |

### Notes and gotchas

- **Serial permissions**: the container user is in `dialout`/`video`/`plugdev` with Ubuntu/Debian GIDs (20/44/46).
  On other host distros, check `ls -l /dev/ttyACM0` if you get "permission denied".
- **Headless rendering**: use `MUJOCO_GL=egl` (GPU) or `MUJOCO_GL=osmesa` (CPU) for offscreen rendering / video recording.
- **GUI doesn't open?** On the host: `xhost +SI:localuser:$USER` (the container runs `initialize.sh` to do this for you).
- **macOS / Windows hosts**: not supported as-is (no USB or GPU passthrough with Docker Desktop). Use a Linux box for hardware and training.
- **Small GPUs** (e.g. 4 GB laptop cards): fine for MuJoCo and small policies (ACT, diffusion with small batches).
  Isaac Sim/Lab needs a much bigger card.

## Layout

```
.devcontainer/   container definition (Dockerfile, devcontainer.json, host/container setup scripts)
setups/          one folder per arm: ports, cameras, calibration
tasks/           one file per task: instruction text, how a trial is scored
recordings/      one file per dataset: notes, bad episodes, version on the Hub
training_runs/   one file per training run: data, model, settings
evaluations/     one file per model: how it scored on the arm, trial by trial
playground/<you> personal scratch space: commit freely, no review
shared/          code that several of us use, changed via PR: cloud training, VR teleop, helpers
notes/           learning notes, links, experiment write-ups
scripts/         the commands we run: check, record, push, run a policy (see scripts/README.md)
outputs/, data/  git-ignored: datasets, checkpoints, videos (share them via the HF Hub)
```

`training_mixes/` will join them with its first file. Git holds the small files
people write; datasets and models live on the Hub, under the **same name** as the file about them.
Anyone can add files to these folders. Why it's organized this way:
[workflow-design.md](playground/julian/docs/workflow-design.md).
