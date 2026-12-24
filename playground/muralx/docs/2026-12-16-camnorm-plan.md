# camnorm implementation plan

> **For agentic workers:** REQUIRED SUB-SKILL: use superpowers:subagent-driven-development (recommended) or
> superpowers:executing-plans to implement this plan task by task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** build `playground/muralx/camnorm/`, which turns each rig's raw `top` and `wrist` camera frames into one
canonical view with a fixed transform per rig, as specified in
[2026-12-16-camnorm-design.md](2026-12-16-camnorm-design.md).

**Architecture:** pure numpy and OpenCV functions do the per-frame work (`pipeline`). They are driven by two data
objects, `Profile` (frozen, versioned, shared by the team) and `RigCalibration` (per rig). Calibration and profile
creation read **captured frame folders**, so simulation, recorded frames and live hardware share one code path; a
separate capture tool writes those folders from real cameras. LeRobot integration is a dataset renderer plus a
registered processor step that is inserted into saved checkpoints after training.

**Tech stack:** Python 3.12, numpy, OpenCV 4.13 (ChArUco in `cv2.aruco`), MuJoCo 4.0.1 with the SO-101 MJCF from
TheRobotStudio/SO-ARM100 (fetched into `outputs/camnorm/`), LeRobot 0.7.0, pytest. All of these are already in the
team environment, so there are no new dependencies.

---

## Decisions made while planning (each one refines the design and is written back into it)

1. **Arm masks are rendered per rig, not per profile.** Calibration reads the actual joint angles of each background
   pose from the arm's encoders and renders the arm's silhouette with MuJoCo through that rig's own `top` camera pose
   (solvePnP on the sheet plus the template's sheet-to-base offset). So the operator can move the arm by hand or by
   teleop, with no motor commands from camnorm, and coverage (every pixel arm-free in at least two poses) is checked
   on each rig against model-based masks, not against the median. The check image overlays the silhouettes on the
   real frames, so a joint-mapping error is visible.
2. **The colour card sits in a printed outline on the calibration sheet.** Patch positions then follow from the
   sheet's corners; the installed OpenCV has no colour-card detector. Card geometry (size, patch grid) is a profile
   parameter.
3. **Region and keep zone are polygons in millimetres on the table, in the robot base frame.** They are mapped into
   the canonical `top` view through the sheet. They don't depend on any image, and can be edited by hand.
4. **No passthrough mode.** `camnorm.train` runs `lerobot-train` unchanged on rendered data, then inserts the camnorm
   step at the front of every saved checkpoint's `policy_preprocessor.json`. Training never runs the step, so it can't
   be applied twice. Loading a patched checkpoint requires `overrides={"camnorm": {"calibration_path": ...}}`, and
   fails loudly without it.
5. **The step's input format.** At inference LeRobot hands the preprocessor float `[0, 1]` tensors shaped
   `(B, C, H, W)`. The step converts them to `uint8` height × width × channel arrays (`round(x * 255)`, exact for
   values that came from `uint8`), runs the pipeline and converts back.
6. **Maps go straight from canonical pixels to raw pixels.** Each canonical pixel is back-projected to the rig's raw,
   distorted pixel (`H⁻¹` for `top`, `Rᵀ` on rays for `wrist`, then `cv2.projectPoints` with the lens model). That
   gives one exact `cv2.remap` table and a coverage number: the fraction of the table that lands inside the raw image.
7. **Images are RGB everywhere.** The capture tool converts OpenCV's BGR at the edge.
8. **The wrist correction is a mount rotation, measured through forward kinematics.**
   - **Mount rotation:** `M = R_base←gripper(q_measured)ᵀ · R_base←cam`, where `R_base←cam` comes from the sheet
     (solvePnP plus the template's sheet-to-base transform). `M` is the camera's orientation relative to the gripper.
   - **Correction:** rig camera to canonical camera, `R = M_refᵀ · M_rig`.
   - **Why:** errors in how the arm is posed by hand cancel out. Calibration also refuses if the measured wrist pose is
     more than 5° from the profile's wrist pose, which keeps errors in the joint mapping small.
   - **Test:** the simulation test perturbs the wrist pose and checks that the correction is unchanged.
9. **The joint mapping carries a per-joint sign and offset in the profile.**
   - The assumed default is LeRobot degrees to model radians, same sign, zero offset; the gripper maps 0–100 % linearly
     onto the joint range.
   - This can't be verified without a real arm: unit tests would be circular. Verification is the silhouette overlay in
     the check image, on hardware.
10. **The profile travels inside the checkpoint.**
    - The step's config embeds the profile (it is small; reference images are left out) and its hash.
    - At inference only the rig calibration is needed. It is found from the `calibration_path` override or the
      `CAMNORM_CALIBRATION` environment variable, and the step checks the calibration's profile hash.
    - `python -m camnorm record-policy -- <lerobot-record args>` runs `session start`, sets the variable, registers the
      step and calls `lerobot-record`. That is how a patched checkpoint runs on hardware.
11. **The step runs on any device.** Input tensors are moved to the CPU, processed, and returned on the original device
    and dtype.
12. **Training checks the profile tags.** `train.py` reads the profile tag of every rendered dataset, refuses if any
    tag is missing or they differ, and patches that profile in. Tags are written both to `meta/camnorm.json` and into
    `meta/info.json`, so a merge that keeps either one keeps the tag.
13. **The clean plate goes through the video codec.** Background pose frames are encoded and decoded with LeRobot's
    own video encoder before the median, so the plate has the same codec noise as rendered data. The render test
    measures the background-mask disagreement between live (uncompressed) frames and rendered ones.
14. **Camera controls are part of the rig calibration.** The locked values, plus any control that couldn't be locked
    (allowed only with `--allow-unlocked`), are stored in the calibration and in the capture `meta.json`.
15. **Data containers come early.** `Profile` and `RigCalibration` (their fields and save/load) are defined in Task 1;
    only their creation from capture folders waits for Task 7.

## File map

```
playground/muralx/camnorm/
  __init__.py
  __main__.py        # `python -m camnorm <command>`: dispatches to the CLIs below
  spec.py            # dataclasses: BoardSpec, CardSpec, TemplateSpec, StepSettings; TOML load and dump
  board.py           # ChArUco board from a BoardSpec, corner detection, printable sheet + template + card outline
  robot_model.py     # SO-101 MJCF loading, base footprint, joint mapping (LeRobot degrees -> model radians), silhouettes
  geometry.py        # intrinsics calibration, board pose, top homography, wrist rotation, canonical->raw maps
  colour.py          # patch sampling, 3x4 colour fit (gamma or linear), application
  masks.py           # mm polygons -> canonical raster, clean plate from per-pose masks, background mask
  profile.py         # Profile: create from a reference capture folder, save/load/hash
  calibration.py     # RigCalibration: create from a rig capture folder, save/load, check images
  pipeline.py        # Pipeline(profile, calib).process(frame, camera) -> canonical frame
  render.py          # raw LeRobot dataset -> canonical LeRobot dataset
  lerobot_step.py    # CamnormProcessorStep, registered as "camnorm"
  train.py           # run lerobot-train, then patch the checkpoints
  camera_lock.py     # v4l2-ctl: read, lock, verify controls
  session.py         # `session start`, `stamp`
  capture.py         # live capture of calibration folders from real cameras and the arm (hardware, interactive)
  tests/
    conftest.py      # adds playground/muralx to sys.path; fixtures: SO-101 model path, tmp dirs
    synth.py         # synthetic scenes: a sheet rendered through known cameras, colour distortions
    sim_scene.py     # MuJoCo scene: SO-101 + table + textured sheet + cameras
    test_board.py  test_geometry.py  test_colour.py  test_masks.py  test_pipeline.py
    test_profile_calibration_sim.py  test_render.py  test_lerobot_step.py  test_train_patch.py
    test_camera_lock.py  test_session.py
```

Capture folder layout (written by `capture.py`, by the simulation, or by hand):

```
<folder>/
  meta.json                       # rig name, camera devices, image size, joint units
  intrinsics_top/*.png            # sheet at varied angles (optional if intrinsics are given in meta.json)
  intrinsics_wrist/*.png
  sheet_top.png                   # arm in start pose, sheet + card in template
  sheet_wrist.png                 # arm in wrist calibration pose
  poses/<i>_top.png + poses/joints.json    # background poses with measured joint angles
```

## Tasks

Run tests from the repo root inside the dev container:
`cd playground/muralx && python -m pytest camnorm/tests -q`

### Task 1: specs and board
- [ ] Tests: `BoardSpec` round-trips through TOML; a generated board image re-detects all inner corners with the
      right ids; the printable sheet PNG has the requested physical size at the given DPI; the card outline and
      template cut-out land at the specced millimetre positions.
- [ ] Implement `spec.py` and `board.py`: `make_board(spec)`, `detect(img, spec) -> (ids, corners_px)`,
      `board_points_mm(ids)`, `render_sheet(spec, template, card, dpi) -> image` and PDF export (matplotlib, exact size).
- [ ] Run tests, commit.

### Task 2: robot model
- [ ] Tests: the MJCF loads from `outputs/camnorm/SO-ARM100` (fetched on first use like `shared/vr_teleop`); the
      footprint polygon matches the base mesh extents; joint mapping is degrees to radians for five joints and a
      linear map for the gripper; a silhouette rendered through a known camera is non-empty and lies where the arm
      projects.
- [ ] Implement `robot_model.py`: `load_model()`, `base_footprint_mm()`, `lerobot_to_qpos(deg_dict)`,
      `render_silhouette(qpos, K, R_cw, t_cw, size)`. The camera is added with `MjSpec.add_camera`, rendered with
      segmentation at a centred-principal-point intrinsics and warped to `K` by the exact intrinsics homography.
- [ ] Run tests, commit.

### Task 3: geometry
- [ ] Tests, synthetic, using `tests/synth.py`:
  - `calibrate_intrinsics` recovers K within 2 %;
  - `board_pose` recovers a known pose;
  - `fit_top_homography` maps rig corners onto reference corners within 0.5 px;
  - `wrist_rotation` recovers a known rotation within 0.2°;
  - `build_map` round-trips points, and its coverage reports 1.0 or below 1.0 correctly.
- [ ] Implement `geometry.py`.
- [ ] Run tests, commit.

### Task 4: colour
- [ ] Tests:
  - a known 3×4 matrix applied to patches is recovered;
  - linear mode recovers a matrix applied in linear space;
  - `apply` is deterministic and clips to 0–255;
  - `patch_centres` follow a board homography.
- [ ] Implement `colour.py`.
- [ ] Run tests, commit.

### Task 5: masks
- [ ] Tests:
  - mm polygons rasterise through a homography;
  - the plate's median skips masked poses;
  - coverage fails when a pixel is arm-free in fewer than two poses;
  - the background mask greys static pixels and keeps changed ones;
  - the keep zone is never greyed;
  - the output is identical across runs.
- [ ] Implement `masks.py`.
- [ ] Run tests, commit.

### Task 6: pipeline
- [ ] Tests:
  - each step can be toggled;
  - output shape matches the profile;
  - the same input gives byte-identical output;
  - under 5 ms per frame per camera at 640×480 (measured, reported, asserted at 15 ms for CI slack).
- [ ] Implement `pipeline.py`: precompute remap tables, the colour matrix, region raster, keep raster and plate at
      construction; `process(frame_rgb_uint8, camera) -> uint8`.
- [ ] Run tests, commit.

### Task 7: profile and rig calibration, end to end in simulation
- [ ] `tests/sim_scene.py`: SO-101 on a table, the sheet texture with a synthetic colour card at the template
      position, and cameras placed at given poses; it writes capture folders, including background poses with known
      joint angles and a colour-distorted copy for a rig.
- [ ] Tests:
  - a profile created from the reference folder saves, loads and hashes identically;
  - calibrating a rig a few centimetres and degrees away passes;
  - sheet corners in the rig's canonical `top` image land within 2 px of the reference;
  - colour error after correction is below the threshold;
  - the plate contains no arm (compared with a render without the arm, inside the region and outside the keep zone);
  - a rig placed too far off fails with the coverage message;
  - a profile whose poses leave pixels uncovered fails.
- [ ] Implement `profile.py` and `calibration.py`, including check images: blended top/wrist over the reference, the
      silhouette overlay and the coverage map.
- [ ] Run tests, commit.

### Task 8: render
- [ ] Tests: build a tiny raw LeRobot dataset (2 episodes × 12 frames, `top` + `wrist` videos, 6-D state and action)
      with `camnorm.json`. Render it, then check:
  - non-image columns are equal;
  - image shapes match the profile;
  - frames equal `pipeline.process` on the decoded raw frames, within video-codec tolerance;
  - the metadata tag is present;
  - a missing `camnorm.json`, or a mismatched calibration, refuses.
- [ ] Implement `render.py`: read with `LeRobotDataset`, write with `LeRobotDataset.create`/`add_frame`/
      `save_episode`/`finalize`; frames as `uint8` height × width × channel.
- [ ] Run tests, commit.

### Task 9: LeRobot step and train wrapper
- [ ] Tests:
  - the step on a float `(B, C, H, W)` batch equals `pipeline.process` on the `uint8` frame;
  - `transform_features` reports canonical shapes;
  - a profile version mismatch raises;
  - patching a saved preprocessor inserts the step first and keeps the other steps' state files;
  - a patched pipeline loads with the calibration override and fails without it.
  - End to end: `lerobot-train` ACT for a few steps on the rendered tiny dataset, patch, load, and run one raw
    observation through the preprocessor and policy.
- [ ] Implement `lerobot_step.py` and `train.py`.
- [ ] Run tests, commit.

### Task 10: camera lock, session, capture
- [ ] Tests with a fake `v4l2-ctl` runner: parse `--list-ctrls`; lock writes the auto controls off then the values;
      verify reports mismatches; `session start` refuses on a missing device, wrong resolution or drifted control;
      `stamp` writes `meta/camnorm.json`.
- [ ] Implement `camera_lock.py`, `session.py` and `capture.py`. Capture is interactive: it prompts for each step,
      grabs frames with OpenCV, and reads joint angles through LeRobot's SO-101 follower bus **without sending motor
      commands**. It asks the operator to confirm the arm is clear and powered as expected before connecting.
      Capture is hardware-only and untested here.
- [ ] Run tests, commit.

### Task 10b: command line
- [ ] Implement `__main__.py` with the subcommands `sheet`, `profile create`, `calibrate`, `render`, `train`,
      `session start`, `stamp`, `capture` and `record-policy`.
- [ ] Smoke-test each subcommand's `--help`, and `profile create` / `calibrate` / `render` on the simulation folders
      from Task 7.
- [ ] Commit.

### Additional tests (from the plan review)
- [ ] Synthetic lens distortion in `synth.py`, so the undistortion path is exercised. MuJoCo renders without distortion.
- [ ] Refusal paths: too few corners, reprojection error over the threshold, a wrist lens too narrow, wrist pose too far
      from the profile, a step on another device (CUDA when available).

### Task 11: docs and the design update
- [ ] Write `camnorm/README.md` covering: the reference session, rig calibration, record, render, train, run;
      printing the sheet; and what was verified in simulation versus what still needs hardware.
- [ ] Update the design document with decisions 1–7 above.
- [ ] Run the whole suite, commit.
