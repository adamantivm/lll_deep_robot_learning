# camnorm: deterministic camera normalization across SO-101 setups

**Status:** design, agreed in a brainstorm on 2026-12-16. Nothing built yet.
**Location:** `playground/muralx/camnorm/` (package) and this document. It can move to `shared/` later through a PR,
once it works for at least two rigs.

## Goal

Every team member's rig turns its camera streams into the **same canonical view**, with a fixed, deterministic
transformation computed once per rig. Two things follow:

1. Episodes recorded on different rigs can be pooled into one training set.
2. A model trained by one person (with the same framework and tooling) can run on anyone else's rig.

Training augmentation still applies on top. Normalization reduces the gap between rigs as far as a fixed transform
can; augmentation covers what is left (lighting changes after calibration, small parallax, wear).

### Scope decisions

| Decision | Choice | Why |
|---|---|---|
| Models | ACT and models trained from scratch. Not SmolVLA. | A model pretrained on raw community camera views would lose its pretraining with strongly transformed images. ACT doesn't care. |
| When normalization happens | Record **raw** video plus the rig's calibration. A render step writes a normalized copy of the dataset for training. Inference applies the same transform live. | A bad calibration or a later profile change is fixed by re-rendering, not by re-recording. Training uses LeRobot through a thin wrapper. |
| Anchoring | A **one-off calibration session** per rig: arm in its starting pose, a printed calibration sheet laid in a template that hugs the robot base, then removed. Nothing stays on the table. | The team member's requirement: no permanent markers or grids. A moved camera means recalibrating. |
| Canonical view | A **frozen reference capture**: one clean reference session on one rig, saved as the profile. Every rig, including the one it came from, calibrates against the saved capture. | Defined by data, not by a person's live hardware, so it never changes by accident. |
| Steps | Geometry, camera-settings lock plus colour correction, workspace region mask, background mask. Each can be switched on or off and configured. | All four were requested; per-step switches let us measure which ones matter. |
| Colour and lighting | Lock the camera's auto settings, plus one **fixed** colour correction per rig from a colour card. | Deterministic. Per-frame auto-normalization was rejected because the same object would change colour from frame to frame. |
| Irrelevant content | A fixed workspace region (everything outside painted grey) plus a background snapshot of the rig (anything matching it painted grey). | Works on any desk with things around it, needs no task-specific rules. |
| Model compatibility | The normalization is a LeRobot preprocessing step saved inside each checkpoint, and it refuses to run if the rig's calibration belongs to a different profile version. | Someone else's model cannot be run with the wrong normalization by mistake. |

### Conventions taken from `shared/lego_box` (PR #8)

Camera names `top` (overhead) and `wrist`, raw capture at 640×480 and 30 fps, LeRobot datasets, `use_degrees=True`.
camnorm itself doesn't depend on any task.

## Concepts

- **Profile:** the canonical view, named and versioned (for example `lego_box`, version 1). It holds the reference
  capture plus the settings of every step. It is created once from the reference session and then frozen. Changing it
  means a new version.
- **Rig calibration:** one rig's measured values for one profile version: lens parameters, geometry corrections, colour
  matrices, locked camera settings and a background snapshot.
- **Pipeline:** the fixed per-frame chain that turns a raw frame into a canonical frame, using a profile and a rig
  calibration.

## Components

```
playground/muralx/camnorm/
  profile.py        # load and validate profiles; create one from a reference session
  calibrate.py      # CLI: calibrate a rig for a profile version; writes the rig calibration and a check image
  camera_lock.py    # read, apply and verify v4l2 camera controls
  session.py        # CLI: `session start` (lock + verify cameras before recording or inference),
                    #      `stamp <dataset>` (write camnorm.json next to a raw recording)
  train.py          # thin wrapper around LeRobot training that adds the camnorm step to the saved preprocessor
  pipeline.py       # the per-frame chain (pure functions on numpy arrays; no I/O)
  render.py         # CLI: raw LeRobot dataset + rig calibration -> normalized LeRobot dataset
  lerobot_step.py   # the pipeline registered as a LeRobot processor step
  board.py          # generate the printable calibration sheet, template and colour-card layout
  profiles/         # frozen profiles: <name>_v<N>/profile.toml + reference images and corner data
  tests/
```

Rig calibrations are personal and live in each person's own folder, for example
`playground/muralx/camnorm_calib/<profile>_v<N>.json`.

Each unit has one job and a narrow interface:

| Unit | Input | Output | Depends on |
|---|---|---|---|
| `pipeline` | raw frame, camera name, profile, rig calibration | canonical frame | numpy, OpenCV |
| `calibrate` | live cameras (or recorded frames), profile | rig calibration file, check images | `pipeline`, `camera_lock`, `profile` |
| `camera_lock` | camera device path, control values | applied and verified controls | `v4l2-ctl` |
| `session` | rig calibration; a raw dataset path (for `stamp`) | locked, verified cameras, or a refusal naming the mismatch; `camnorm.json` in the dataset | `camera_lock`, `profile` |
| `train` | LeRobot training arguments, profile | a checkpoint whose saved preprocessor contains the camnorm step | LeRobot training API, `lerobot_step` |
| `render` | raw dataset path, rig calibration | normalized dataset | `pipeline`, LeRobot dataset API |
| `lerobot_step` | observation dict | observation dict with canonical images | `pipeline`, LeRobot processor API |

`render` and `lerobot_step` call the same `pipeline` code. That is the single guarantee that training and inference see
identical images.

## The calibration sheet, template and colour card

- **Calibration sheet:** one printed ChArUco board (a checkerboard with markers, so partial views still give
  identified corners), with its square size and layout fixed in the profile. People print at 100 % scale and check one
  square with a ruler.
- **Template:** the sheet is printed on, or attached to, a template whose cut-out fits around the SO-101 base
  footprint, so it can only sit in one place relative to the base. The template's dimensions come from the SO-101 base
  measurements and are part of the profile, together with the resulting offset from the sheet to the robot base frame.
- **Colour card:** every rig must use the **same commercial colour card model**. A card printed on each person's
  printer would differ in colour and defeat the correction. The chosen card model and its patch layout are part of the
  profile.

## Reference session (once per profile)

1. Clean desk. Arm in the starting pose. Cameras placed where we want the canonical view.
2. Lens calibration for both cameras: wave the sheet at different angles, 15 to 20 views per camera.
3. Lock the camera settings: let the auto modes settle on the scene, read the values, switch the auto modes off and
   apply the read values.
4. Lay the sheet in its template. Capture undistorted frames from both cameras and detect the sheet's corners.
5. Place the colour card in view of both cameras and record the reference patch colours.
6. Define the canonical framing:
   - `top`: an output size and a crop **inside** the reference view, around the workspace, leaving margin so other
     rigs (a few centimetres off) still cover it fully.
   - `wrist`: an output size and a field of view **no wider than the narrowest wrist lens on the team**, so every rig
     can fill it.
7. Draw the workspace region polygon on the canonical `top` view: the table area plus the space the arm moves through,
   drawn generously. Also draw the **keep zone**: the area around the robot base where the base, shoulder and lower
   arm appear in every pose. The background mask never greys it out (see rig calibration step 6).
8. Define the **wrist calibration pose**: a fixed set of joint angles in which the wrist camera clearly sees the sheet
   in its template. The starting pose may not show it. Also define the **background poses** (four to six arm poses)
   and render their arm masks (see rig calibration step 6). Every pixel outside the keep zone must be arm-free in at
   least two of them.
9. Save everything as `profiles/<name>_v1/`, including the reference images for the visual check, and commit it.

## Rig calibration (once per rig, again whenever a camera or the robot moves)

1. **Lens:** 15 to 20 sheet views per camera, giving camera matrix and distortion coefficients.
2. **Camera lock:** same as in the reference session, using this rig's camera. The values are stored in the rig
   calibration, because they depend on the camera model.
3. **Geometry, `top`:** with the arm in the starting pose and the sheet in its template, detect the sheet's corners in
   the undistorted frame. Fit the homography that maps this rig's corner positions onto the reference corner positions
   (RANSAC). Compose undistortion, homography and canonical crop/resize into **one precomputed remap table**.
4. **Geometry, `wrist`:** move the arm to the profile's wrist calibration pose (operator confirms the arm is clear) and
   detect the sheet in the wrist view. Estimate the board pose for this rig and for the reference (solvePnP). Take the
   rotation between them, giving a rotation-only correction `H = K_canon · R · K_rig⁻¹`. A rotation-only correction is
   exact at every distance, which suits a camera fixed to the gripper. The few millimetres of mount position offset are
   not corrected.

   The measured rotation also absorbs this arm's joint calibration error at that pose, not only the mount angle. That
   is acceptable: it is a fixed offset, and demos recorded on the rig absorb the rest. The check image shows the
   gripper jaws over the reference, because a wrong rotation shows up as shifted jaws.
5. **Colour:** colour card in view of each camera. Fit a 3×3 matrix plus offset per camera that maps this rig's patch
   colours (after the camera lock) onto the reference patch colours. A matrix on gamma-encoded colours is an
   approximation. If the per-patch error fails the threshold, fit in linearized colour instead (decode the gamma, fit,
   re-encode).
6. **Background snapshot (`top` only):** task objects removed. The arm moves through the profile's background poses
   and a canonical frame is captured in each. For every pixel, the plate takes the median over **only the poses where
   the profile's arm masks say the arm is absent** at that pixel. So the plate never depends on a majority vote, which
   can't tell the arm from the table when the arm covers a pixel in most poses. The base, shoulder and lower arm are in
   the same pixels in every pose, so no pose sees behind them: that area is the profile's keep zone, which the
   background mask never greys out.

   - **Arm masks come from the profile, not from the frames.** When the profile is created, the arm's silhouette in
     each background pose is rendered from the MuJoCo SO-101 model through the reference `top` camera. Its full pose
     comes from the sheet (solvePnP) combined with the sheet-to-base offset that the template fixes, and the joint angles
     are the profile's. The silhouettes are warped into the canonical `top` frame and stored there, because the plate
     is built in that frame. They are dilated to cover rigs a few centimetres and degrees away, and the arm's shadows
     on the table. If rendering proves impractical, the silhouettes are
     drawn by hand on the reference frames once; either way they are stored the same way.
   - **Coverage is a property of the profile.** At profile creation, every pixel outside the keep zone must be
     arm-free in at least two background poses. Profile creation refuses otherwise and shows the failing pixels, so
     the poses get adjusted once, on the reference rig. Rig calibration then needs no coverage vote.
   - **Same colour space:** the plate is stored after pipeline steps 1 and 2 (geometry and colour), so the background
     difference is computed in one colour space at render and at inference.
   - **Same compression:** the pose frames pass through the same video encode and decode as recordings before the
     median, so the plate carries the same compression artefacts as rendered data. Live inference frames aren't
     compressed, so the background threshold needs margin for that difference. The render round-trip test measures it.
   - **Safety:** the arm moves here, so the operator confirms first that it is clear and powered as expected (repo rule).
7. **Check image:** the rig's canonical `top` and `wrist` views blended over the reference images, plus numbers:
   corner reprojection error, coverage of the canonical frame, colour error per patch. The operator looks at it and
   accepts it.

The output is one JSON file per rig and profile version. It records the profile name and version, a hash of the
profile files, the rig name, camera device paths (`/dev/v4l/by-id/...`), all fitted values and the acceptance numbers.
The background snapshot is saved as an image next to it.

## Pipeline (per frame)

`top`:

1. undistort + geometry correction + crop/resize: one `cv2.remap` with the precomputed table
2. colour correction: fixed 3×3 matrix plus offset
3. region mask: pixels outside the profile's polygon set to the profile's constant grey
4. background mask: pixels outside the keep zone whose colour difference from the clean plate is below the profile's
   threshold are set to the same grey, after a fixed morphological clean-up (open, then dilate)

`wrist`:

1. undistort + rotation correction + canonical field of view and size: one `cv2.remap`
2. colour correction

Every step has a switch and its settings in the profile. A disabled step passes the frame through. The pipeline is pure:
the same frame, profile and calibration always give byte-identical output. Target: under 5 ms per frame per camera at
640×480 on the CPU.

## Data flow

1. **Record:**
   1. Run `camnorm session start`. It applies the camera lock (v4l2 settings reset when a camera is replugged, so they
      are applied at every session start). Then it checks each camera's device path, resolution and locked controls
      against the rig calibration, and refuses on any mismatch.
   2. Record **raw** frames with the existing tooling (`shared/lego_box` or `lerobot-record`).
   3. Run `camnorm stamp <dataset>`. It writes a small `camnorm.json` with the profile name and version and the rig
      calibration's hash next to the dataset, so the raw dataset knows which calibration it belongs to.

   Later, these two commands can be called from `shared/lego_box`'s recording script instead of by hand.
2. **Render:** `render.py <raw dataset>` reads `camnorm.json`, loads the matching rig calibration, decodes the videos,
   runs the pipeline on every frame and writes a new LeRobot dataset. Non-image data (joint states, actions,
   timestamps, episode boundaries) is copied unchanged. Image features take the canonical shapes. The new dataset's
   metadata records the profile name and version and the rig calibration hash. Name: `<raw name>_canon_<profile>_v<N>`.
3. **Merge and train:** rendered datasets from several rigs are merged with LeRobot's own tools and trained with
   augmentation on. Stock `lerobot-train` doesn't add a custom step to the saved preprocessor, so training goes through
   `camnorm/train.py`, a thin wrapper that adds the camnorm step and otherwise passes everything to LeRobot's training.
4. **Run anywhere:** the run script first does what `camnorm session start` does (lock and verify the cameras), then
   loads the checkpoint with the path to this rig's calibration. The camnorm step checks that the profile name and
   version match, then normalizes every live frame before the policy sees it. The step itself does no device I/O:
   locking and verifying the cameras belongs to `session` alone.

**No double application.** Rendered datasets already contain canonical images, so during training the step must pass
them through, checking only that the dataset's profile tag matches. At inference it must apply the full pipeline. The
step therefore has a mode (`passthrough` while training on rendered data, `apply` for live inference) and takes the rig
calibration path at load time. The implementation plan must check how LeRobot 0.7 saves step configuration and applies
overrides when a checkpoint is loaded (the ODSC `rollout.py` passes `preprocessor_overrides` per step name), and choose
the defaults so that a loaded checkpoint applies the pipeline unless told otherwise.

**Where the step sits.** The pipeline works on raw `uint8` frames in height × width × channel layout, so the step must
run before LeRobot converts images to float tensors, batches them and normalizes them. The plan chooses between
LeRobot's robot-observation processing and the very first step of the policy preprocessor, whichever still sees raw
frames in LeRobot 0.7.

## Error handling

Calibration refuses, and says what to change:

- too few corners detected, or a reprojection error above the profile's threshold (default 1.0 px)
- the rig's camera doesn't cover the whole canonical frame (it would leave empty borders). The message gives the
  direction to move or angle the camera.
- the wrist lens is too narrow for the profile's wrist field of view
- colour error after correction above the profile's threshold
- a camera control can't be locked. Calibration continues only with an explicit flag, and the calibration file records
  the control as unlocked.

At recording and inference:

- the rig calibration's profile version differs from the model's or the dataset's: refuse
- the camera's device, resolution or locked controls don't match the calibration: refuse, naming the difference
- the render step finds no `camnorm.json`, or no matching rig calibration: refuse
- profile creation: some pixel outside the keep zone is arm-free in fewer than two background poses: refuse, and show
  the failing pixels

Bumped cameras are not detected automatically. That is a deliberate trade-off of not having markers on the table; the
procedure is to recalibrate after anything moves.

## Testing

- **Unit, synthetic:** render a ChArUco board through known homographies and rotations and check the recovered
  transforms. Fit the colour matrix from synthetic patches with a known matrix. Check the masks on synthetic scenes.
  Check that the pipeline output is byte-identical across runs. Measure time per frame.
- **Simulation, before hardware:** in the MuJoCo SO-101 scene, put two virtual `top` cameras a few centimetres and a
  few degrees apart, with the sheet in the template on the table. Make one the reference, calibrate the other against
  it, and check that table-plane points land within a few pixels in canonical coordinates. Also check the expected
  parallax for raised points.
- **Render round trip:** render a small raw LeRobot dataset and check that non-image data is identical, that image
  shapes match the profile and that the metadata tags are present.
- **Hardware acceptance:** the check image on each real rig. The end goal is two rigs: record on both, train on the
  merge or on one, run on the other.

## Build order

Each phase is testable on its own, and phases 1–3 need no hardware:

1. `pipeline` plus synthetic unit tests
2. `profile` (including the rendered arm masks), `board` and `calibrate`, on recorded or simulated frames, plus the
   simulation test. The camera-lock step is skipped here, because simulated and recorded frames have no camera
   controls.
3. `render` plus the round-trip test
4. `lerobot_step` and `train`
5. `camera_lock` and `session`, plus hardware acceptance

## Out of scope for this version

- a keep-list mask, for clutter that enters the workspace during recording: robot drawn from joint angles (the
  rendered arm silhouettes above are a starting point), task objects found by colour
- wrist mount calibration from arm poses (hand-eye calibration)
- automatic detection of moved cameras
- SmolVLA and other pretrained vision-language-action models
- moving the package to `shared/`

## Constraints and choices still to settle

These are needed before or during the reference session. They don't change the design.

- **Colour card model:** one commercial card that everyone buys.
- **Template dimensions:** from SO-101 base measurements. The size depends on the base footprint and the sheet: A3, or
  two A4 sheets taped together.
- **Canonical output sizes and wrist field of view:** set from the reference rig and the narrowest wrist lens on the
  team (around 90° diagonal is a likely value).
- **Camera placement guidance:** rigs should keep the overhead camera within a few centimetres and a few degrees of the
  reference. Raised objects shift by about height × the difference in the tangent of the viewing angles, so a 5°
  difference moves a 2 cm block's top by about 2 mm.

## Implementation notes (2026-12-16)

These were settled or changed while building, and the code is the reference for them. The implementation plan is in
`2026-12-16-camnorm-plan.md`, and the usage guide is in `../camnorm/README.md`.

- **Sheet orientation.** OpenCV's ChArUco board z axis points into the board. A sheet lying face up therefore has
  board z = base −z: board x points to the robot's left (+y), and board y points forward (+x). The first version
  printed the sheet mirrored, and the markers didn't decode.
- **Board defaults.** 7×5 squares, 32 mm squares, `DICT_4X4_50`. Coarser markers read better at 640×480 from about
  60 cm.
- **Lens model.** k3 is fixed at 0 by default, and the rational model is opt-in. With views that don't reach the image
  corners, a free k3 fitted −3.3 in tests and broke undistortion at the edges.
- **Colour.** Patches with a channel at 250 or above are left out of the fit, and more than 3 such patches refuse the
  calibration with an exposure message. An affine fit cannot undo clipping: it tints all whites.
- **Background coverage.** The table touching the base, and the strip behind it as seen from the overhead camera,
  are covered or hidden by the arm in every pose. They have to be in `keep_mm` or outside `region_mm`, and the
  refusal message says so. The capture guide asks for the folded start pose as one of the background poses.
- **Background mask semantics.** It greys pixels that match the plate (desk, static clutter) and keeps pixels that
  changed (the arm, task objects, anything new).
- **Checkpoint step.** The step is stored by class path (`camnorm.lerobot_step.CamnormStep`), so LeRobot imports it on
  load when `playground/muralx` is on `PYTHONPATH`; it is also registered as `camnorm`. Its input can be any layout
  (CHW/BCHW, float or uint8, any device), and its output has the same layout.
- **Session drift check.** Phase correlation between the normalized overhead frame and the plate. Both images are made
  zero-mean inside a feathered mask, because otherwise the shared mask edge dominates and always reports no shift.
- **Stage viewer** (`view`, added at the user's request). Every stage side by side, with tinted masks and a blend
  against the reference. Output is a PNG for one frame, and an MP4 plus an HTML slider for an episode.
- **Joint reading during capture.** The capture tool opens the follower's motor bus, reads `Present_Position`, and
  closes it with `disable_torque=False`. It writes nothing to the motors.
