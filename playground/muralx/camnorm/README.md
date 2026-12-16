# camnorm: the same camera view on every rig

Every rig's cameras sit a little differently, with different lenses, colours and desks. camnorm turns each rig's
raw frames into one **canonical view**, so the team can share episodes and policies. The canonical view is a frozen
**profile**, taken from one reference rig. Each rig is calibrated against it once, from a printed sheet. After
that, no markers stay on the table.

Per frame, four switchable steps run, all of them configured in the profile:

| step | what it does | camera |
|---|---|---|
| geometry | undistort, then warp onto the reference view (overhead: table-plane homography; wrist: mount rotation) | both |
| colour | 3×4 colour correction fitted on a printed colour card; camera auto-modes locked | both |
| region | grey everything outside the table region | top |
| background | grey whatever matches the clean background plate (desk, static clutter); keep the arm and task objects | top |

It applies to ACT and from-scratch policies. Raw data is always recorded and kept; training uses a rendered,
normalized copy. Trained checkpoints carry the normalization as their first preprocessor step, so at inference
they take raw frames from any calibrated rig.

Run everything inside the devcontainer, from `playground/muralx`: `python -m camnorm <command> --help`.

## Workflow

**Once for the team (reference rig):**
1. `python -m camnorm sheet`: print `outputs/camnorm/sheet.pdf` on A3 at 100%. Check the 100 mm bar with a ruler.
2. Clean the reference desk. `python -m camnorm capture --out outputs/camnorm/ref_capture --rig <name> --top
   /dev/v4l/by-id/... --wrist /dev/v4l/by-id/... --port /dev/serial/by-id/... --robot-id <follower id>`. It guides
   you through lens views, the sheet in the template (arm in its start pose), the wrist pose, then background
   poses with the sheet removed. It only reads joints; pose the arm by hand with torque off.
3. Copy and edit `params.example.toml` (canonical sizes, region and keep polygons, steps). Then run
   `python -m camnorm profile create --capture outputs/camnorm/ref_capture --params my_params.toml`. This writes
   `camnorm/profiles/<name>_v<version>/`; commit it. Profiles are frozen: to change one, bump `version`.

**Once per rig, and again whenever a camera or the arm is moved** (the reference rig too):

4. `python -m camnorm capture ... --profile <id>`, then
   `python -m camnorm calibrate --capture <folder> --profile <id>`. Calibration refuses with a reason and a fix when:
   - the lens fit or sheet error is too high;
   - the camera can't see the whole canonical view;
   - the wrist pose is too far from the reference one;
   - colour patches are clipped;
   - part of the table is never free of the arm.

   Look at the check images in `<calibration>.check/`, particularly `top_vs_reference.png` and
   `arm_silhouettes.png`.

**Every recording session:**

5. `python -m camnorm session start --calibration <rig calibration .json>`. It re-applies the locked camera
   settings and refuses if the overhead view has moved since calibration.
6. Record with `lerobot-record` as usual (raw frames), then `python -m camnorm session stamp <dataset root>`.

**Training and inference:**

7. `python -m camnorm render --raw <raw dataset> --out <normalized dataset>`. The calibration comes from the stamp.
8. `python -m camnorm train -- --dataset.repo_id=local/x --dataset.root=<normalized> --policy.type=act
   --output_dir=...`. It refuses raw data and mixed profiles, then adds the camnorm step to the checkpoints.
9. On any calibrated rig: `session start`, then `python -m camnorm record-policy -- <lerobot-record args with
   --policy.path=...>`. The checkpoint reads the rig's calibration from `CAMNORM_CALIBRATION`, which the wrapper
   sets from the session.

## See what it does: `view`

```
python -m camnorm view --calibration <cal.json> --capture <folder>              # the sheet frames
python -m camnorm view --calibration <cal.json> --image frame.png --camera wrist
python -m camnorm view --calibration <cal.json> --dataset <raw dataset> --episode 3   # MP4 + HTML slider
python -m camnorm view --calibration <cal.json>                                 # live, from the rig's cameras
```

The view shows each camera in one row:
- **raw**, with the part that becomes the canonical view outlined in yellow;
- **geometry**;
- **colour**;
- **region**, with the greyed pixels tinted magenta;
- **background**, with the greyed pixels tinted cyan;
- **the profile's reference view**, and a 50/50 blend of the result with it. Misalignment shows up as doubled
  edges in the blend.

Pass `--no-overlay` to see the real grey output. Output goes to `outputs/camnorm/view/`. The HTML page has a frame
slider and a play button; the arrow keys step through frames.

## Status

**Verified in simulation** (`python -m pytest camnorm/tests -q`, 48 tests): a MuJoCo SO-101 with textured tables and
real lens distortion. The second rig moves, rolls and changes the overhead camera, uses other lenses, tilts the
wrist mount, adds a colour cast, changes the desk and adds clutter. Tested:
- Its normalized frames land on the reference: top within 1 px, wrist within parallax.
- The colour cast is removed. The background mask greys the desk and clutter but keeps the arm and new objects.
- The mount correction is the same for hand-set wrist poses within tolerance.
- Render matches the per-frame pipeline up to codec noise.
- A tiny ACT is trained through `train`. Its checkpoint, fed raw frames from the other rig, outputs exactly the
  canonical frames and an action.
- The refusals: raw data at training, the wrong rig or calibration, a bumped camera, clipped colours, a wrist pose
  out of tolerance, missing calibration at inference.

**Needs a real rig:**
- The joint map. LeRobot degrees are assumed to match the MuJoCo model's zero and signs. Check
  `arm_silhouettes.png` and fix `[joint_map]` in the params if the rendered arm doesn't line up.
- `capture` against real cameras and motors.
- `camera_lock` on the actual UVC cameras (control names vary by camera; uses `v4l2-ctl`).
- How well the colour correction and background threshold hold up under real light and shadows.

## Notes
- Lens model: 5 coefficients with k3 fixed at 0. k3 extrapolates badly in image corners the sheet views didn't
  reach. For very wide lenses, set `rational_lens` in the capture's `meta.json` and take more views.
- Keep zone: the table touching the base, and the strip behind it as seen from the overhead camera, are covered by
  the arm in every pose. They can never be photographed as clean background, so they belong in `keep_mm` or outside
  `region_mm`. Calibration says so when it happens.
- The background plate goes through the same AV1 encode and decode as recorded datasets, so codec noise doesn't
  show up as foreground.
