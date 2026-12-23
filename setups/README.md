# Setups

One folder per **physical setup**: one robot on one desk, with its cameras and teleop. Every tool
reads the robot's port, calibration and cameras from here, so they live in one versioned place
instead of in each experiment.

```
setups/
  setup.example.toml        # template
  <setup>/                  # e.g. julian_desk; the name is also in dataset names (lego_box_<setup>_<session>)
    setup.toml              # robot port/id, calibration dir, teleop, cameras, Hub org, notes
    vr-teleop.toml          # only for VR teleop (see shared/vr_teleop)
    calibration/            # LeRobot calibration, in LeRobot's own layout:
      robots/so_follower/<id>.json
      teleoperators/so_leader/<id>.json   # with a leader arm
      kinematics/<id>.json                # measured joint zeros + wrist camera (shared/robot_calibration)
```

## Add yours

```bash
mkdir setups/<you>_desk && cp setups/setup.example.toml setups/<you>_desk/setup.toml
```

Fill it in, then calibrate straight into the folder (use an absolute path; a relative one is taken
from wherever you run the command):

```bash
lerobot-calibrate --robot.type=so101_follower --robot.port=<port> --robot.id=<id> \
  --robot.calibration_dir=$PWD/setups/<you>_desk/calibration/robots/so_follower
```

With a leader arm, calibrate it the same way:

```bash
lerobot-calibrate --teleop.type=so101_leader --teleop.port=<port> --teleop.id=<id> \
  --teleop.calibration_dir=$PWD/setups/<you>_desk/calibration/teleoperators/so_leader
```

Check it with `python shared/lego_box/check_setup.py --setup <you>_desk`.

`calibration/kinematics/<id>.json` is written by `shared/robot_calibration/` (see its README). It says
at which tick each joint is at the robot model's zero, which LeRobot's file cannot: forward
kinematics that should match the real arm reads it. LeRobot itself ignores it.

## Rules

- **Only edit your own setups**, as with `playground/<you>/`.
- **Commit every calibration change.** Git history is then the calibration history, and a dataset
  can be traced back to the calibration it was recorded with.
- **New desk, new setup name.** A big change in the environment (another table, cameras moved a
  lot) gets a new folder, so datasets from the old and new environment stay distinguishable.
  If an arm moves to another desk, copy its calibration along.
