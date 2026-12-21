# Lego box

Teleoperate an SO-101, record demonstrations of picking a Lego block and putting it in a box, and
train a policy (SmolVLA, with ACT as a baseline) on them. Why and how: [PLAN.md](PLAN.md).
Work in progress: only the setup check exists so far.

## Start

1. Describe your physical setup (robot, cameras, teleop) in [`setups/`](../../setups/README.md),
   if it isn't there yet:

   ```bash
   mkdir setups/<you>_desk && cp setups/setup.example.toml setups/<you>_desk/setup.toml
   ```

   Find your ports with `ls /dev/serial/by-id/` and your cameras with `ls /dev/v4l/by-id/`
   (use the `-video-index0` entries).

   On a Mac, ports are `ls /dev/tty.usbmodem*` and cameras are named by their unique ID: run step 3
   with the placeholder cameras and the failure lists every camera's name and unique ID. A USB
   camera's ID depends on the port it is plugged into, so keep each camera in the same port.

2. Log in to Hugging Face once, with a token that has write access: `hf auth login`.

3. Check everything. This never moves the arm:

   ```bash
   python shared/lego_box/check_setup.py --setup <you>_desk
   ```

   It checks the config, the robot (and leader) ports and calibration files, that both cameras give
   640×480 at 30 fps, and the Hub login. Camera snapshots land in `outputs/lego_box/check/`: look
   at them to make sure `top` and `wrist` are the right way round.

## Fixed settings

Camera names (`top`, `wrist`), resolution, fps, joint units and the task text are the same for
everyone and live in [common.py](common.py), so that all datasets can be merged. Don't change them
in your setup. Talk to the team first, because changing them makes old datasets incompatible.
