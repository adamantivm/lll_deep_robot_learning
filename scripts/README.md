# Scripts: the commands we run

| Command | What it does |
|---|---|
| `check_env.py` | Checks the computer: GPU, rendering, serial ports, cameras |
| `check_setup.py` | Checks your arm's setup file, ports, calibration, cameras and Hub login |
| `record.py` | Records demonstrations of a task |
| `push_dataset.py` | Pushes a recorded dataset to the Hub |
| `run_policy.py` | Runs a trained policy on the arm |
| `run_eval.py` | Evaluates a policy: many trials, scored and recorded |
| `push_eval.py` | Pushes the recorded trials of an evaluation to the Hub |

Training starts from [`shared/cloud_train`](../shared/cloud_train/README.md). The code these commands
share is in [`shared/lib/`](../shared/lib/).

Check your setup, teleoperate an SO-101 to record demonstrations of a task, push the dataset to the
Hugging Face Hub, and run a trained policy on the arm. Works for any task in [`tasks/`](../tasks/);
the examples use `lego_box` ([plan](../tasks/lego_box.md)).

## Start

1. Describe your physical setup (robot, cameras, teleop) in [`setups/`](../setups/README.md),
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
   python scripts/check_setup.py --setup <you>_desk
   ```

   It checks the config, the robot (and leader) ports and calibration files, that both cameras give
   640×480 at 30 fps, and the Hub login. Camera snapshots land in `outputs/check_setup/`: look
   at them to make sure `top` and `wrist` are the right way round.

## Record

```bash
python scripts/record.py --setup <you>_desk --task lego_box --session <name> \
    --num-episodes 10 --display-data
```

One dataset per session, `<hub user>/<task>_<setup>_<session>`, kept locally (`--resume` adds
episodes, `--dry-run` shows what would run). Make sure the arm is clear and powered: it moves at startup.

The first time, it also creates `recordings/<task>_<setup>_<session>.toml`. After looking at the
episodes, write your notes and the bad ones there, and commit it:

```toml
notes = "Daylight, box on the left"

[bad_episodes]
3 = "dropped the block"
```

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
  hand. The pose is `UNPARK_POSE` in [common.py](../shared/lib/common.py).

## Fixed settings

Camera names (`top`, `wrist`), the rest pose, resolution, fps and joint units are the same for everyone
and every task, and live in [common.py](../shared/lib/common.py), so that all datasets can be merged. Don't change them
in your setup. Talk to the team first, because changing them makes old datasets incompatible.
The instruction text is per task, in `tasks/<task>.toml`.

## Add a task

Copy `tasks/lego_box.toml` to `tasks/<task>.toml`, change the instruction and the trial scores, and
use `--task <task>`. It's a new task when the instruction or what counts as success changes, not when
you change the block's color, the desk or the arm.

## Inspect the dataset locally

Each session is saved in `~/.cache/huggingface/lerobot/<hub user>/<task>_<setup>_<session>`.
Check how many episodes it has, then replay one episode (cameras and joint plots) in Rerun:

```bash
python scripts/push_dataset.py --setup julian_desk --task lego_box --session main1 --dry-run
lerobot-dataset-viz --repo-id lazy-learners-lair/lego_box_julian_desk_main1 --episode-index 0
```

## Push the dataset to Hugging Face

Recording never pushes. When you are happy with a session, log in once (`hf auth login`, with a
token that can write to the org), then:

```bash
python scripts/push_dataset.py --setup julian_desk --task lego_box --session main1
```

It pushes to the same repo id, private unless you add `--public`. It uses LeRobot's own push, not
`hf upload`, because LeRobot needs the version tag that its push adds to load the dataset back.

Your notes and bad episodes go on the dataset's page, and the pushed version is written to the file in
`recordings/`: commit it. Don't edit the page on the Hub, because each push rewrites it.

## Run a trained policy on the arm

Put the arm in the rest pose, clear the table except for the Lego block and the box, and keep a
hand near Ctrl-C or the power switch. Then:

```bash
python scripts/run_policy.py --setup julian_desk --task lego_box \
    --policy lazy-learners-lair/smolvla_lego_box_julian_desk_01 --display-data
```

One run is one trial (40 s, `--duration` to change it). The script refuses to start if the arm
is not at rest, and moves it back to where it started at the end or on Ctrl-C. It uses your
setup's cameras and the camera renaming the model was trained with, so it works for any model
trained on data recorded with these scripts. `--dry-run` checks everything without moving the arm.

## Evaluate a policy

`run_eval.py` loads the model once and runs as many trials as you want. Start with the arm at rest,
as above, and give each set of conditions its own `--variation` name:

```bash
python scripts/run_eval.py --setup julian_desk --task lego_box --variation blue_lego \
    --evaluation evaluations/smolvla_lego_box_julian_desk_01b.toml --display-data
```

`--evaluation` adds the variation to a file you already have and runs the policy named in it. For a
model's first evaluation, give `--policy <Hub repo id>` instead: it creates `evaluations/<model name>.toml`.

| When | Key (in this terminal) |
|---|---|
| READY: set up the desk | Enter: start the trial · `q`: finish |
| During a trial | → end it · ← discard it · Esc: discard it and finish |
| After it, once the arm is back | the score's number (or `d` to discard), then an optional note |

A trial also ends after `--duration` seconds (40). Ctrl-C ends the session; scored trials are kept.

- **Scores and notes** go to the evaluation file: one file per model, one `[[evaluation]]`
  section per variation. Trials are only ever added at the end, so you can edit your notes during the
  session. Save the file before the next trial is scored.
- **Cameras, joints and actions** go to a local dataset, `rollout_<model name>_<variation>`, one episode
  per trial. The log is in `outputs/evaluations/`.

When your notes are finished, push the trials. The scores and notes go on the dataset's page, the log
in its `logs/` folder, and the pushed version in the evaluation file: commit it.

```bash
python scripts/push_eval.py --evaluation evaluations/smolvla_lego_box_julian_desk_01b.toml --variation blue_lego
```
