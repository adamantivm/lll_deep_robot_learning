# SO-101: keyboard driving and a Quoridor pawn pick

Drive an SO-101 follower arm from your keyboard while you watch its cameras. Optionally,
it can also find the orange Quoridor pawn on the board and pick it up by itself.

- **Keyboard teleop**: hold a key to move a joint. You see each joint's position, effort
  (load), current and temperature. If a joint hits something, the program eases off before
  the servo's overload protection cuts in. When you quit, the arm glides back to the pose it
  started in, then releases the motors.
- **Pawn pick** (optional): an overhead camera finds the board and the pawn. The arm moves
  above the pawn, lines up using a camera on the gripper, then goes down, grips and lifts.
  You teach it once by hand (about 5 minutes).

Tested on macOS with lerobot 0.7.0. It should also run on Linux. It does not run on Windows.

## Get the code

```bash
git clone https://github.com/adamantivm/lll_deep_robot_learning.git
```

```bash
cd lll_deep_robot_learning/playground/alejandro/so101_pawn_pick
```

This folder works on its own: you don't need the rest of the repo or its devcontainer.

## What you need

- An SO-101 **follower** arm with its motors set up through lerobot. You don't need the
  leader arm.
- macOS or Linux, and Python 3.12 or newer (`setup.sh` can get it for you, see below).
- For the pawn pick only:
  - a Quoridor board: a 9×9 grid of dark squares with reddish grooves, about 2.3 cm per square,
  - the orange pawn,
  - an **overhead camera** that sees the whole board,
  - a **claw camera** mounted on the gripper and looking down past the jaws.

## Install

```bash
./setup.sh
```

```bash
source .venv/bin/activate
```

`setup.sh` creates a `.venv/` folder in this directory and installs lerobot, pygame and
their dependencies. Run `source .venv/bin/activate` in every new terminal before you use the
scripts. lerobot pulls in PyTorch, so expect a large download (a few GB on Linux).

If you don't have Python 3.12, the easiest fix is to install [uv](https://docs.astral.sh/uv/)
and run `./setup.sh` again, because the script then uses uv to fetch Python 3.12. If you prefer
conda:

```bash
conda create -n so101 python=3.12 -y && conda activate so101 && pip install -r requirements.txt
```

**Inside this repo's devcontainer** (Linux hosts only), lerobot is already installed and
only pygame is missing. Skip `setup.sh` and add pygame when you run a script, for example:

```bash
uv run --with pygame python so101_keyboard_teleop.py --no-robot
```

**Linux:** your user needs permission for the serial port and the cameras. Add yourself to
these groups, then log out and back in:

```bash
sudo usermod -aG dialout,video $USER
```

**macOS:** the first time a script opens a camera, macOS asks whether your terminal app
(Terminal, iTerm, VS Code…) may use it. If you missed the prompt, go to System Settings >
Privacy & Security > Camera.

## 1. Find the arm's serial port

If the follower is the only arm plugged in, the script finds the port by itself. If the
leader is plugged in too, find out which port is the follower:

```bash
lerobot-find-port
```

It looks like `/dev/tty.usbmodem58FA0123451` on macOS and `/dev/ttyACM0` on Linux. Pass it
with `--port`, or set it once per terminal:

```bash
export SO101_PORT=/dev/ttyACM0
```

On Linux, `/dev/ttyACM0` and `/dev/ttyACM1` can swap when you replug the arms. The names in
`/dev/serial/by-id/` don't change, so it's better to use those.

## 2. Calibrate the arm with lerobot (skip this if you already did)

```bash
lerobot-calibrate --robot.type=so101_follower --robot.port=/dev/ttyACM0 --robot.id=SO101
```

The scripts look for the calibration named `SO101`. If you calibrated under another name
(the lerobot tutorial uses `my_awesome_follower_arm`), add `--robot-id my_awesome_follower_arm`
to the commands below. If the name doesn't match, the script lists the calibrations it found.

## 3. Find your cameras

```bash
python so101_keyboard_teleop.py --no-robot
```

This opens a window with every camera it finds. Each picture is labelled with its index.
Write down which index is the overhead camera and which one is the claw camera. You can also
run `python snap_cameras.py`, which saves one picture from each camera into `snapshots/`.

- On a Mac with a built-in camera, that camera is often index 0. On a Mac, an iPhone nearby
  can also appear as a camera (Continuity Camera).
- On Linux, each USB camera often takes two `/dev/video*` numbers, so your cameras may be
  0, 2, 4…
- If a camera is missing, list the indices yourself, for example `--cameras 0 2`.

## 4. Drive the arm

Put the arm in a resting pose first. It returns to this pose when you quit, before the motors
let go.

```bash
python so101_keyboard_teleop.py --no-pick
```

Click the window so it has keyboard focus, then:

| Key | Action |
|---|---|
| Q / A | shoulder_pan + / − |
| W / S | shoulder_lift + / − |
| E / D | elbow_flex + / − |
| R / F | wrist_flex + / − |
| T / G | wrist_roll + / − |
| Y / H | gripper open / close |
| − / = | slower / faster |
| SPACE | glide back to the startup pose |
| ENTER | turn torque back on after a servo's own protection cut it |
| ESC | glide back to the startup pose, release the motors and quit. Press ESC again during the glide to release at once (**the arm drops**). |

Add `--log run.csv` to record targets, positions, load and current on every cycle.

## 5. Pawn pick

### Camera setup

- **Overhead:** the whole board must be in view, with good, even light. Put the robot at the
  top of the picture: the square names then match the board, with columns a–i from left to
  right and rows 1–9 starting from the robot's side. The board can be up to about 30° off
  square.
- **Claw:** fix it to the gripper so that it looks down past the jaws. It must not move
  after you calibrate.

Run with your camera indices:

```bash
python so101_keyboard_teleop.py --overhead 0 --claw 1
```

### Calibrate once: press C, then C again

The arm goes limp, so **hold it**. You teach 5 placements, on squares b2, h2, h6, b6 and e4
(the bottom of the screen tells you which one comes next). For each one:

1. Put the pawn on the square and give the overhead camera a moment to see it standing still.
2. Guide the gripper down over the pawn. Squeeze the jaws shut on it, with the fingertips
   touching the board. Keep the wrist roll the same each time.
3. Press ENTER.

BACKSPACE undoes the last point and ESC stops the calibration. After the last point (e4), keep
holding the arm still. After 3 seconds the motors come on. Let go, and the arm rises and
calibrates the claw camera by itself.

The result goes into `pawn_pick_calibration.json`. It only fits your setup, so do it again if
you move the board, the robot or a camera. **K** redoes only the claw camera step.

### Pick: press P

Any joint key stops a pick and gives you control back. After a successful pick the arm holds
the pawn 4 cm up. Y opens the gripper.

Each pick saves pictures and a CSV trace in `pick_logs/`, which help you work out what went
wrong. You can delete that folder whenever you like.

### Using a different board or pawn

The colour thresholds are tuned for an orange pawn and a dark grey-green board:

- `PAWN_HSV_LOW` / `PAWN_HSV_HIGH` and `CLAW_PAWN` in `pawn_vision.py`
- `SQUARE_SPACING` (the square size) in `pawn_pick.py`

## Safety

- The arm holds its pose when torque comes on, stays inside its calibrated joint limits, and
  eases off when it pushes against something. It is still a robot: keep your face clear, and
  be ready to unplug its power.
- During the pick calibration the motors are off and the arm falls if you let go.
- If the program crashes, it still tries to return the arm to the startup pose before it
  releases the motors.

## Troubleshooting

| Message | What to do |
|---|---|
| `Several USB serial ports could be the follower arm` | The leader is plugged in too: use `--port` or `SO101_PORT` (step 1). |
| `No calibration file at …` | Pass your calibration name with `--robot-id`, or calibrate (step 2). |
| `The motors … hold a different calibration` | `--port` is probably the leader. Otherwise, recalibrate. |
| `No camera gave a picture` | macOS: camera permission. Linux: the `video` group. |
| `board not found` in the overhead view | The whole board must be visible and evenly lit, with no hand or arm over it. |
| `torque cut on …` | A servo protected itself: press ENTER once whatever blocked the arm is gone. |
| macOS prints `Class SDLApplication is implemented in both …` | Harmless: OpenCV and pygame each ship their own copy of SDL. |

## Files

| File | What it is |
|---|---|
| `so101_keyboard_teleop.py` | The program you run: window, keys, arm control, contact handling |
| `pawn_pick.py` | Pick calibration and the pick itself (used by the teleop program) |
| `pawn_vision.py` | Finds the board grid and the pawn in camera pictures |
| `so101_kinematics.py` | SO-101 forward and inverse kinematics |
| `snap_cameras.py` | Saves one picture from each camera into `snapshots/` |

The arm geometry in `so101_kinematics.py` comes from `so101_new_calib.urdf` in the
SO-ARM100 project. The motor access uses [lerobot](https://github.com/huggingface/lerobot).
