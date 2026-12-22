# To-do: pre-hardware sim exploration

Running checklist for [the plan](0-pre-hw-sim-exploration.md). Items are only checked off after Julian confirms.

## Julian's Insights

- On my Thinkpad X1 Extreme, it ran slower than real-time, but it got resolved:
  - Physics --> MuJoCo 3.x (default in Space) is slow, moving to 4.x MUCH faster, solved
  - Rendering: CPU is slow, GPU is MUCH faster. Especially the "scene" camera for viewing

To run renderer on GPU, prepend  __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/10_nvidia.json

## Now

- [ ] **1. Run the pretrained SO-101 ACT policy locally** (ODSC Space `pepijn223/odsc-lerobot-mujoco`, pinned at commit `7d4d1d59`, in `outputs/odsc-lerobot-mujoco/`)
  - [x] Download the Space at the pinned commit and verify it
  - [x] Create its own venv (`.venv/`, Python 3.12, CPU torch, `requirements.txt`)
  - [x] Rollout with the scripted expert (`rollout.py --mode expert`): checks scene, physics and rendering
  - [x] Rollout with ACT (`rollout.py --mode act`): watch the video, read the metrics
  - [ ] Walk through `rollout.py` to understand it in more depth
  - [x] Watch a rollout live in the MuJoCo viewer (`launch_passive` script in `playground/julian/`)
  - [x] Run on the latest dependencies (devcontainer defaults: MuJoCo 4.x, LeRobot 0.7) and compare success with the pinned env
    - How to run it, what broke and results: [odsc-latest-deps/README.md](../odsc-latest-deps/README.md)
  - [x] Run on GPU (CUDA torch and/or NVIDIA EGL rendering instead of Mesa) and compare speed and success

## Later

<!-- New ideas go here. -->

- [x] (Done: MuJoCo 4 fixed it, physics is ~20× faster on this scene; see the latest-deps README.) Find out whether the physics timing can be improved: `mj_step` takes ~2-2.7 ms in the kitting scene, which is ~80% of a rollout on NVIDIA EGL (slower than real time by itself). Look at contact count, mesh vs primitive collisions, solver settings (`opt.iterations`, `opt.timestep`), and whether the 2.06 vs 2.65 ms gap between runs is the trajectory or run-to-run noise
