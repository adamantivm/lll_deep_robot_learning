# Robot calibration

Makes forward kinematics of an SO-101 follower match where its gripper really is, using a printed
sheet on the table and the wrist camera. It can calibrate an arm, or check an arm's present
calibration and say how far off the tool point is.

Why: LeRobot's zero for a joint is the middle of the range that was swept by hand when the arm was
calibrated. Nothing ties that to the robot model, so "elbow_flex = 30°" is a different pose on every
arm, and forward kinematics is off by centimetres.

## What you get

- `setups/<setup>/calibration/kinematics/<id>.json`: for each joint the tick at which it is at the
  model's zero, plus the wrist camera's intrinsics and where it sits on the gripper.
- A report: how far the tool point is from where the present calibration says, before and after.
- Candidate LeRobot calibration files whose zeros are the measured ones (optional to use, see below).

Code that needs forward kinematics:

```python
sys.path.insert(0, "shared/robot_calibration")
sys.path.insert(0, "shared/lego_box")
from common import load_config
from kinematics import Kinematics

# The setup's kinematics file; LeRobot's file (zeros at mid-range) while there is none.
kin = Kinematics.for_setup(load_config("jon_desk"))
# ticks: raw Present_Position of the five arm joints. Metres; base frame x forward, y left, z up.
T_base_gripper = kin.gripper_pose(ticks)
tool_point = kin.tcp(ticks)
```

## Steps

1. **Print** `fiducial/charuco_5x7_35mm_letter.pdf` on US-letter paper at 100 % (no "fit to page").
   Measure the board between the outer edges of its squares; it should be 175.0 x 245.0 mm.
2. **Place** it flat on the table the robot stands on, taped down, the edge marked ROBOT SIDE towards
   the robot and about 5 cm in front of the base, centre mark on the robot's centre line. It need not
   be exact: the sheet's position is measured too.
3. **Look** (never moves anything): `python shared/robot_calibration/probe.py --setup <setup>`.
   The overhead camera should report the target; the wrist camera of a folded arm looks at the ceiling.
4. **Collect** (moves the arm; run it yourself in a terminal):
   `python shared/robot_calibration/collect.py --setup <setup> --board-measured 175.0x245.0`
5. **Solve** (offline): `python shared/robot_calibration/solve.py <session folder>`, or with `--check`
   to only report.
6. **Apply**: `python shared/robot_calibration/apply.py <session folder>` writes the kinematics file.
   Commit it.

An arm that was calibrated elsewhere and has no LeRobot file in the repo: `probe.py --setup <setup>
--write-calibration-from-eeprom` saves what its servos hold.

## While the arm moves

`collect.py` and `park.py` are the only commands that move the arm.

- **Any key, or Ctrl-C, freezes the arm.** Frozen means: every servo's goal is set to where it is,
  torque stays on. The arm does not fall, and nothing pushes any more. The script ends.
  (An arm stopped before it has left its rest pose is simply switched off again.)
  `park.py --setup <setup>` then brings it home; `park.py --setup <setup> --release` lets it go limp
  (hold it first). Switching the power off is the last resort: the arm falls.
- **Speed** is `--speed`, in degrees per second for the fastest joint: default 10, at most 30. The
  first unfold of a run never exceeds 6.
- **Collisions**: 100 times a second the motor currents are read and filtered. The arm freezes when
  a joint's current exceeds its ceiling, when a lifting joint's current is far from what the arm's
  weight explains at that pose (this is how pressing on the table shows first), or when a joint stops
  following its goal. `--current-limit-scale` loosens or tightens all current limits. These checks
  catch firm contact, not a light brush.
- **The camera is a second opinion**: at every pose the height of the jaw above the sheet as the
  camera sees it is compared with what the model says, and the run stops when they disagree.
- A **new arm** (no kinematics file) is treated as if every joint zero could be 12° off. The run
  starts with high poses that are safe even then, fits, and only then goes lower, pausing for ENTER
  between stages. A calibrated arm goes straight to the full set.
- First time on an arm, go step by step: `--until hold` (torque on, nothing moves: try the stop key),
  `--until unfold`, `--until sweep` (the arm swings in free air: block the forearm lightly by hand,
  it must freeze), then the full run.
- `--dry-run` plans and draws the poses without touching the motors.

Keep the space the script prints clear, and take the leader arm, cables and cups out of it.

## Reading the report

- **Joint zeros**: the correction to add to the angle the present calibration gives, with its
  uncertainty (from refitting on resampled poses). "Unexplained per view" is how far a joint appears
  to be from what its encoder says, pose by pose: encoder nonlinearity, play, flex.
- **Tool point**: three rows. The present calibration against the camera; the fitted calibration on
  poses that were left out of the fit; and the difference between the two models. The second row is
  the floor: camera noise plus what the encoders do not see. A check on a well-calibrated arm shows
  rows one and two alike and corrections near zero.
- **Servo droop**: where the arm was told to go against where it went. This is the position
  controller sagging under load, not a calibration error, and is often the larger number.
- **Sheet as found**: if you laid the sheet square to the robot, its "turned" value is how far the
  pan zero is off. `solve.py --pan-from-board` uses the sheet for the pan zero.

Pan and wrist-roll zeros are not fitted: no such data can tell a wrong pan zero from a turned sheet,
or a wrong roll zero from a camera turned in its mount.

## LeRobot's own calibration file

The kinematics file does not change anything LeRobot does. To make LeRobot's degrees themselves the
model's angles, `apply.py --lerobot-json shrink|extend --write-eeprom` replaces the LeRobot file and
the limits in the servos. Read the impact table in the report first:

- LeRobot can only put zero halfway between a joint's limits, so moving the zero moves a limit.
  `shrink` pulls one in and costs travel; `extend` pushes one out past the recorded end stop.
- Every joint value then means something else: recordings, policies and the shared rest pose from
  before are off by the "reads" column. That is a decision for the whole team.

## Files

| | |
|---|---|
| `make_fiducial.py`, `probe.py`, `solve.py`, `apply.py` | do not move the arm |
| `collect.py`, `park.py` | move the arm |
| `kinematics.py` | the arm model, tick/angle conversion, the kinematics file |
| `so101_calib.xml` | joint frames, masses and collision shapes (from MuJoCo Menagerie, Apache-2.0) |
| `_*.py` | internals: target, cameras, planner, arm gate, monitor, solver, sessions |
| `tests/` | `pytest shared/robot_calibration/tests` (offline: simulated servos and camera) |

Sessions and previews are written to `outputs/robot_calibration/<setup>/` (not in git).

## Limits

- The zeros are effective values for the poses that were visited: link flex and gear play are folded
  into them. Calibrate over poses like the ones the task uses.
- The leader arm is not calibrated by this (it has no camera).
- The overhead camera is only used to notice a bumped sheet; its own pose is not calibrated yet.
