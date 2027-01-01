# Robot calibration

Makes forward kinematics of an SO-101 follower match where its gripper really is, using a printed
sheet on the table and the wrist camera. It can calibrate an arm, or check an arm's present
calibration and say how far off the tool point is. Along the way it places the setup's overhead
camera in the robot's base frame.

Why: LeRobot's zero for a joint is the middle of the range that was swept by hand when the arm was
calibrated. Nothing ties that to the robot model, so "elbow_flex = 30°" is a different pose on every
arm, and forward kinematics is off by centimetres.

## What you get

- `setups/<setup>/calibration/kinematics/<id>.json`: for each joint the tick at which it is at the
  model's zero, plus the wrist camera's intrinsics and where it sits on the gripper, and (where
  the setup has one) the overhead camera's focal length and its pose in the base frame.
- A report: how far the tool point is from where the present calibration says, before and after.
- Candidate LeRobot calibration files whose zeros are the measured ones (optional to use, see below).

Code that needs forward kinematics:

```python
sys.path.insert(0, "shared/robot_calibration")
sys.path.insert(0, "shared/lego_box")
from common import load_config
from kinematics import Kinematics

# The setup's kinematics file; LeRobot's file (zeros at mid-range) while there is none.
kin = Kinematics.for_setup(load_config("jon_cart"))
# ticks: raw Present_Position of the five arm joints. Metres; base frame x forward, y left, z up.
T_base_gripper = kin.gripper_pose(ticks)
tool_point = kin.tcp(ticks)
# The overhead camera, once calibrated (None before): base-frame points -> its pixels.
pixel = kin.top_camera.pixels(tool_point)
T_base_top = kin.top_camera.T_base_camera
```

## Steps

1. **Print** `fiducial/charuco_7x5_35mm_letter.pdf` (US-letter) or `charuco_7x5_35mm_a4.pdf`
   (A4): two landscape pages, at 100 % (no "fit to page"). The pattern is the same size on both
   papers; only the margins differ. Measure the pattern of page 1 between the outer edges of its
   squares; it should be 245.0 x 175.0 mm.
2. **Place** the two pages flat on the table the robot stands on:
   - Page 2 (NEAR) first: stand the robot on the drawing at its bottom, to see that the runners
     under your base land on the grey bars. Then cut along its two heavy lines: the one at the
     top, and the one near the bottom, around the tab.
   - Lay page 2's top edge onto the bottom margin of page 1 (FAR), which stays whole. Each page
     holds one half of three X marks: slide page 2 until every half meets its other half and each
     stroke runs straight on across the edge. Tape the pages together at the sides.
   - Slide the tab under the front of the base, between the two inner runners, until page 2's
     edge meets the ends of the runners the base stands on. Tape both pages to the table.

   Where the target lies is measured too, so by eye is good enough for the joint zeros; the
   cut-out is what makes it square to the robot, which `solve.py --pan-from-board` relies on.
   How the two pages really lie against each other is measured from the wrist pictures that show
   both, so a join that is a little off does no harm: the report says how far off it was.
3. **Look** (never moves anything): `python shared/robot_calibration/probe.py --setup <setup>`.
   The overhead camera should report the target; the wrist camera of a folded arm looks at the ceiling.
4. **Collect** (moves the arm; run it yourself in a terminal):
   `python shared/robot_calibration/collect.py --setup <setup> --board-measured 245.0x175.0`
5. **Solve** (offline): `python shared/robot_calibration/solve.py <session folder>`, or with `--check`
   to only report.
6. **Apply**: `python shared/robot_calibration/apply.py <session folder>` writes the kinematics file.
   Commit it.
7. **See** how far off things were: `python shared/robot_calibration/compare.py <setup>` opens a
   window with the pictures (and saves them to `outputs/robot_calibration/compare/comparison.png`):
   the arm in one pose against where LeRobot's zeros put it, how far the gripper is off over the
   working poses, and how the wrist and overhead cameras sit and see. The window is a live
   matplotlib figure: point at a dot, a camera or a cell for its exact numbers, zoom and pan
   with the toolbar, resize at will. Without a setup name it compares
   every calibrated arm; `--no-show` only saves the picture.

An arm that was calibrated elsewhere and has no LeRobot file in the repo: `probe.py --setup <setup>
--write-calibration-from-eeprom` saves what its servos hold.

## Comparing arms

`python shared/robot_calibration/compare.py` reads every setup that has a kinematics file and
says how alike the arms are, for data that is shared between them: how far each arm's gripper
really is from where the simple model (LeRobot degrees as model angles) puts it, how far apart two
arms' grippers are at the same joint values, how differently their wrist cameras sit and see, and
where each setup's overhead camera sits and looks relative to its robot.
It prints a short table, shows the picture in a window and saves it to
`outputs/robot_calibration/compare/comparison.png`. To take
part, calibrate your arm and commit its kinematics file.

## While the arm moves

`collect.py` and `park.py` are the only commands that move the arm.

- **Any key, or Ctrl-C, freezes the arm.** Frozen means: every servo's goal is set to where it is,
  torque stays on. The arm does not fall, and nothing pushes any more. The script ends.
  (An arm stopped before it has left its rest pose is simply switched off again.)
  `park.py --setup <setup>` then brings it home; `park.py --setup <setup> --release` lets it go limp
  (hold it first). Switching the power off is the last resort: the arm falls.
- **Speed** is `--speed`, in degrees per second for the fastest joint: default 50, at most 200,
  which is about what the servos reach (asked for 300, jon_cart's topped out near 200 and the lag
  check stopped the run; at 200 that check is close to its limit, 120 leaves room). The first
  movement of a run (opening the gripper, unfolding to the first look-down pose) has its own
  `--initial-speed`, in the same units: default 6. Most of a run is spent standing still for the pictures, not
  moving: ten poses took 125 s at 60°/s and 109 s at 200°/s.
- **Pictures are only taken at rest**: the joint readings must not have changed for 0.15 s before
  a frame counts, five frames in a row must show the target in the same place, and any joint
  movement in between starts that over. Each view records how long the arm had been still
  (`rest_ms`) and how much the joint readings changed meanwhile (`ticks_spread`).
- **Collisions**: 100 times a second the motor currents are read and filtered. The arm freezes when
  a joint's current exceeds its ceiling, when a lifting joint's current is far from what the arm's
  weight explains at that pose, or when a joint stops following its goal. `--current-limit-scale`
  loosens or tightens all current limits. These checks catch firm contact, not a light brush.
- **Following the goal** is the check that notices contact first: at LeRobot's follower gain the
  servos are soft, and a push of a few newtons at the gripper already holds a joint back by degrees.
  A healthy joint trails a moving goal by about 0.1 s (3° at 30°/s), and the lifting joints stand up
  to 3° short under the arm's weight, so the arm freezes when a joint is more than `--lag-deg`
  (default 6) from where its goal was 0.1 s ago.
- **The camera is a second opinion**: at every pose the height of the jaw above the sheet as the
  camera sees it is compared with what the model says, and the run stops when they disagree.
- A **new arm** (no kinematics file) is treated as if every joint zero could be 12° off. The run
  starts with high poses that are safe even then (stage A), fits, and only then goes lower (B, C),
  pausing for ENTER between stages (`--no-pause`: straight on). A calibrated arm goes straight to
  the full set.
- The first poses of a new arm are aimed with those unknown zeros and may see little of the sheet.
  When the fit after them leaves the zeros too uncertain to go lower, stage A is run again, aimed
  with that fit: up to three rounds. A run that cannot go on (a fit that looks wrong, zeros that
  stay uncertain) brings the arm home before it ends.
- **Going home**: straight up to the first look-down pose when the model shows that line to be
  clear, otherwise back the way the arm came, pose by pose, until it is; then the fold down to
  rest. `park.py` does the same after a stop, from what the session recorded.
- The servos now and then answer with a wrong temperature or voltage for a single read. A reading
  past its limit is read four more times and only the median can stop the arm; a dismissed reading
  is printed as a `note:` at the end.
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
- **Sheet as found**: if you laid the target square to the robot, its "turned" value is how far the
  pan zero is off. `solve.py --pan-from-board` uses the target for the pan zero. The line on the
  FAR page says how far page 1 lies from where the X marks put it against page 2 (the page the
  robot's base holds), and from how many pictures that was measured. The target's frame goes with
  page 2. When no picture showed enough of both pages, the pages are taken as the marks put them.
- **Overhead camera**: its focal length and where it is in the base frame, from what it saw of
  the sheet during the session. It only ever sees the sheet from one place, and one view of a flat
  sheet does not make a whole camera calibration: seen at a slant (jon_cart: 27°) it decides one
  focal length and the pose, to about 1 % and 5 mm; the image centre and the lens distortion are
  taken as the middle of the picture and none. A camera that looks squarely down at the sheet
  cannot tell a longer lens from a greater height, and the report says so. The pose goes through
  the sheet, so it is as good as the arm's fit of where the sheet lay, and it turns with the pan
  zero like everything else in the base frame. Move the camera and it has to be solved again.
  `top_check.png` is the check: six overhead pictures with the fitted arm drawn in, base to jaw tip.
  The lines lie on the arm when the camera, the zeros and the pan zero agree.

Pan and wrist-roll zeros are not fitted: no such data can tell a wrong pan zero from a turned sheet,
or a wrong roll zero from a camera turned in its mount.
`collect.py` settles the first of these while it runs by taking page 2 to lie square to the robot
(the base it is pushed against holds it so): its fits after each stage report a pan correction.
`solve.py` keeps the pan zero unless given `--pan-from-board`.

The fit leans on what is believed beforehand: zeros near LeRobot's, the camera near where the CAD
model has it, the sheet flat on the table the robot stands on. That keeps a fit of a few similar
views (the first stage of a new arm) from running off; a full session outweighs it completely.

A check that needs no fit: the fixed jaw is in every wrist picture. `solve.py` writes
`jaw_check.png`, six pictures with a cross where the fitted camera says the jaw tip is. A cross that
sits on the tip in all of them says the camera mount is right, and that the wrist-flex zero has not
been traded against it.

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

- Sessions recorded with the first target (one portrait page, `"version": 1` in their
  `session.json`) can still be solved; that target can no longer be printed from here.

- The zeros are effective values for the poses that were visited: link flex and gear play are folded
  into them. Calibrate over poses like the ones the task uses.
- The leader arm is not calibrated by this (it has no camera).
- The overhead camera's image centre and lens distortion are not calibrated (see above): that
  would take pictures of the sheet held at several angles in front of it.
