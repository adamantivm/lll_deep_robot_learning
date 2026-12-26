# VR teleop for the SO-101 (Meta Quest)

Drive a real SO-101 follower with a Meta Quest controller, using
[vr-teleop-kit](https://github.com/oscardvs/vr-teleop-kit) (a WebXR page in the Quest browser,
no app install). Tested with a Quest 2 over WiFi and LeRobot 0.7.

`vr-teleop-kit/` is a git submodule pointing at our fork, which adds a few small changes on top
of upstream (each one a separate commit, meant to be offered upstream):

- allow LeRobot >= 0.6.1 (upstream pins 0.6.1);
- a configurable stale-frame timeout (WiFi jitter kept pausing the arm at upstream's 0.2 s);
- grasp-force haptics on the SO-101 (the controller buzzes when the gripper squeezes something)
  and an optional gripper torque cap.

## Setup (once)

1. `git submodule update --init` (the devcontainer's post-create does this), then `uv sync`.
2. Calibrate your follower if you haven't: `lerobot-calibrate --robot.type=so101_follower ...`
   with `--robot.calibration_dir=$PWD/setups/<setup>/calibration/robots/so_follower` (absolute,
   or the file lands relative to wherever you ran it). See [`setups/`](../../setups/README.md).
3. `cp shared/vr_teleop/config.example.toml setups/<setup>/vr-teleop.toml`. The robot's port, id
   and calibration dir come from the `setup.toml` in the same folder.
4. The Quest and this computer must be on the same network. The devcontainer publishes port 8443.

## Use

```bash
python shared/vr_teleop/vr_teleop.py --config setups/<setup>/vr-teleop.toml
```

Add `--dry-run` to print the commands without starting anything.

At startup the arm ramps to a rest pose: make sure it is clear and powered. If LeRobot says the
calibration in the motors doesn't match the file, press ENTER to write the file to the motors.

In the Quest browser open `https://<host LAN IP>:8443/` (`hostname -I` on the host), accept the
certificate warning, press **Start Teleop**, and you see the robot through passthrough.

| Control (right hand) | Action |
|---|---|
| Grip (hold) | Clutch: the arm follows your hand while held; release to reposition your hand |
| Trigger | Gripper closure, proportional |
| A (hold) | Precision mode: half the motion scale |
| Thumbstick click | Ramp back to the rest pose |

Stop with **Ctrl-C**: the script disconnects the follower, which releases the torque.

Extra flags for the kit script go after `--`, e.g.
`... --config x.toml -- --skip-calibration-check`. Any kit flag can also go in the config's
`[teleop]` section.

## Gripper safety

The trigger is position control: a closed command against an object or the jaw's own stop keeps
the servo pushing. LeRobot caps the gripper at 50 % torque, and the servo firmware drops to 25 %
after about 2 s above 20 % load, which protects the motor but not necessarily a 3D-printed jaw.
Ease off the trigger once the controller buzzes, or lower `gripper_torque_limit`.

## Troubleshooting

- **The arm pauses now and then**: WiFi gaps longer than `stale_timeout_s`. Raise it a little,
  or move closer to the router (5 GHz).
- **Quest says WebXR is unavailable**: open the page over `https://`; plain `http://` only works
  on `localhost`.
- **Odd rest pose after recalibrating**: the run uses a different calibration file than the one
  you just wrote. Check `calibration_dir` and `id`.
