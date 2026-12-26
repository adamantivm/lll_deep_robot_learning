# Lego box

Teleoperate an SO-101, record demonstrations of picking a Lego block and putting it in a box, and
train a policy (SmolVLA, with ACT as a baseline) on them. Why and how: [PLAN.md](PLAN.md).
Work in progress: setup check and recording work; training runs with [`shared/cloud_train`](../cloud_train/README.md).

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

2. Install the dependencies (`uv sync`, again after every pull that changes `uv.lock`) and log in
   to Hugging Face once, with a token that has write access: `hf auth login`.

3. Check everything. This never moves the arm:

   ```bash
   python shared/lego_box/check_setup.py --setup <you>_desk
   ```

   It checks the config, the robot (and leader) ports and calibration files, that both cameras give
   640×480 at 30 fps, and the Hub login. Camera snapshots land in `outputs/lego_box/check/`: look
   at them to make sure `top` and `wrist` are the right way round.

## Record

```bash
python shared/lego_box/record.py --setup <you>_desk --session <name> --num-episodes 10 --display-data
```

One dataset per session, `<hub user>/lego_box_<setup>_<session>`, kept locally (`--resume` adds
episodes, `--dry-run` shows what would run). Make sure the arm is clear and powered: it moves at startup.

Every episode **starts and ends at the rest pose**: fully folded, wrist pointing up, gripper open.
Open and close the gripper only to grasp. Each episode waits in READY (teleop live, nothing saved)
until you start it; the controls are printed at startup.

**Drive by the cameras, not by looking at the robot.** `--display-data` opens a viewer with the live
`top` and `wrist` frames, the same images the policy trains on. Watch that instead of the arm, so
you only make moves the policy can learn from what it sees (with VR, look at the monitor through
passthrough).

| | VR (`[teleop] type = "vr"`) | Leader arm (`type = "leader"`) |
|---|---|---|
| Start an episode | tap B | → |
| Save | tap B: the arm **parks** (see below), then it saves | bring the leader **back to rest by hand**, then → |
| Discard | hold B (1 s): 3 s later the arm **parks** | ← (bring the leader back to rest by hand) |
| End the session | hold B in READY | Esc |

After an episode ends, the recorder saves it (a few seconds, encoding the video): **wait for the
large READY banner** before pressing anything, presses while saving are ignored.

Leader arm: at startup the script waits until the leader is at rest, then moves the follower slowly
to it. On macOS, allow your terminal under Privacy & Security → Accessibility (and Input Monitoring),
or the keys do nothing. Still frames at the start of an episode are trimmed (the last 0.3 s is kept),
and an episode that starts or ends more than 10° from the rest pose gets a warning in the terminal.

### VR helpers

With VR, the recorder can move the arm by itself between the rest pose and a working pose: a smooth
2 s move in a straight line in joint space. It is recorded like any other motion. Hold the grip
through it and you keep driving from where it ends, without a jump.

- **Park**: back to the rest pose. Always on: when you tap B to save (before saving), and 3 s after
  a discard (not recorded, the episode is gone).
- **Unpark** (`--unpark`, off by default): from the rest pose to the unpark pose (gripper pointing
  down, above the table) at the start of each episode, so you don't have to unfold the wrist by
  hand. The pose is `UNPARK_POSE` in [common.py](common.py).

## Fixed settings

Camera names (`top`, `wrist`), the rest pose, resolution, fps, joint units and the task text are the same for
everyone and live in [common.py](common.py), so that all datasets can be merged. Don't change them
in your setup. Talk to the team first, because changing them makes old datasets incompatible.

## Inspect the dataset locally

Each session is saved in `~/.cache/huggingface/lerobot/<hub user>/lego_box_<setup>_<session>`.
Check how many episodes it has, then replay one episode (cameras and joint plots) in Rerun:

```bash
python shared/lego_box/push_dataset.py --setup julian_desk --session main1 --dry-run
lerobot-dataset-viz --repo-id lazy-learners-lair/lego_box_julian_desk_main1 --episode-index 0
```

## Push the dataset to Hugging Face

Recording never pushes. When you are happy with a session, log in once (`hf auth login`, with a
token that can write to the org), then:

```bash
python shared/lego_box/push_dataset.py --setup julian_desk --session main1
```

It pushes to the same repo id, private unless you add `--public`. It uses LeRobot's own push, not
`hf upload`, because LeRobot needs the version tag that its push adds to load the dataset back. 
## Run a trained policy on the arm

Put the arm in the rest pose, clear the table except for the Lego block and the box, and keep a
hand near Ctrl-C or the power switch. Then:

```bash
python shared/lego_box/run_policy.py --setup julian_desk \
    --policy lazy-learners-lair/smolvla_lego_box_julian_desk_01 --display-data
```

One run is one trial (40 s, `--duration` to change it). The script refuses to start if the arm
is not at rest, and moves it back to where it started at the end or on Ctrl-C. It uses your
setup's cameras and the camera renaming the model was trained with, so it works for any model
trained on Lego box data. `--dry-run` checks everything without moving the arm.
