"""End to end in simulation: a reference rig creates the profile, a different rig calibrates against it, and its
normalized frames must match the reference's.

The second rig differs in everything camnorm is meant to absorb: overhead camera moved, rolled and with another lens,
wrist camera with another lens and a tilted mount, a colour cast, a different desk and clutter on it.
"""

from pathlib import Path

import cv2
import numpy as np
import pytest

from camnorm import board as B
from camnorm import calibration, measure, viewer
from camnorm import profile as P
from camnorm.folder import CaptureFolder
from camnorm.pipeline import Pipeline

from .sim_scene import BACKGROUND_Q, START_Q, WRIST_Q, SimRig

PARAMS = {
    "name": "simtest", "version": 1,
    "top": {"size": [320, 240]},
    "wrist": {"size": [320, 240], "fov_diag_deg": 80.0},
    # Table region (base frame, mm) and the work area that is never greyed by the background mask.
    "region_mm": [[-90, -330], [470, -330], [470, 330], [-90, 330]],  # from the back of the base forward
    "keep_mm": [[-90, -110], [160, -110], [160, 110], [-90, 110]],  # base plus the table it always shadows
}

# A warm, slightly dark camera. Whites stay below 255: clipping cannot be undone (see test_clipped_card_is_refused).
CAST = np.hstack([np.diag([0.96, 0.9, 0.78]), np.array([[4.0], [-3.0], [8.0]])])
CLUTTER = [(250.0, -300.0, 60.0, 80.0, (30, 60, 200)), (380.0, 200.0, 50.0, 50.0, (220, 220, 40))]


def other_rig() -> SimRig:
    return SimRig("rig_b", top_pos_mm=(560.0, 40.0, 620.0), top_target_mm=(170.0, 15.0, 0.0), top_roll_deg=3.0,
                  top_f=540.0, top_D=(-0.09, 0.03, 0.0, 0.0, 0.0), wrist_f=320.0, wrist_D=(-0.22, 0.05, 0, 0, 0),
                  mount_rot_deg=(4.0, -3.0, 2.0), colour=CAST, desk_seed=7, clutter=CLUTTER)


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("camnorm")
    ref = SimRig("ref")
    ref_cap = CaptureFolder(ref.write_capture(tmp / "ref_capture", WRIST_Q))
    prof, ref_top, ref_wrist = P.create(ref_cap, PARAMS, arm=ref.arm)
    pdir = prof.save(tmp / "profile", ref_top, ref_wrist)
    prof = P.Profile.load(pdir)
    b = other_rig()
    b_cap = CaptureFolder(b.write_capture(tmp / "b_capture", WRIST_Q))
    calib = calibration.calibrate(b_cap, prof, tmp / "b_calib.json", arm=b.arm)
    ref_calib = calibration.calibrate(ref_cap, prof, tmp / "ref_calib.json", arm=ref.arm)
    return dict(tmp=tmp, ref=ref, b=b, prof=prof, calib=calibration.RigCalibration.load(tmp / "b_calib.json"),
                ref_calib=calibration.RigCalibration.load(tmp / "ref_calib.json"), ref_top=ref_top,
                ref_wrist=ref_wrist, raw_calib=calib, ref_raw_calib=ref_calib)


def _corner_error(img_a, img_b, board) -> float:
    ia, pa = B.detect(img_a, board)
    ib, pb = B.detect(img_b, board)
    common, a_idx, b_idx = np.intersect1d(ia, ib, return_indices=True)
    assert len(common) >= 8, f"only {len(common)} common corners"
    return float(np.sqrt(((pa[a_idx] - pb[b_idx]) ** 2).sum(1).mean()))


def test_profile_roundtrip_and_hash(world):
    prof = world["prof"]
    again = P.Profile.from_json(prof.to_json())
    assert again.hash == prof.hash


def test_calibration_acceptance_numbers(world):
    acc = world["calib"].acceptance
    assert acc["top_coverage"] >= 0.999 and acc["wrist_coverage"] >= 0.999
    assert acc["top_homography_rms_px"] < 0.5
    assert acc["top_colour_error"] < 4.0 and acc["wrist_colour_error"] < 6.0
    assert 3.0 < acc["wrist_mount_diff_deg"] < 9.0  # the tilted mount was measured


def test_reference_rig_is_identity_on_itself(world):
    acc = world["ref_calib"].acceptance
    assert acc["wrist_mount_diff_deg"] < 0.5
    assert acc["top_colour_error"] < 3.0


def test_top_views_align_with_reference(world):
    """A scene seen by rig B, normalized, lands where the reference rig puts it (sheet still on the table)."""
    pipe_b = Pipeline(world["prof"], world["calib"])
    pipe_r = Pipeline(world["prof"], world["ref_calib"])
    can_b = pipe_b.process(world["b"].top(START_Q), "top", upto="colour")
    can_r = pipe_r.process(world["ref"].top(START_Q), "top", upto="colour")
    big = lambda im: cv2.resize(im, (640, 480), interpolation=cv2.INTER_CUBIC)  # noqa: E731
    assert _corner_error(big(can_b), big(can_r), world["prof"].board) < 2.0  # 1 px at 320x240


def test_wrist_views_align_with_reference(world):
    pipe_b = Pipeline(world["prof"], world["calib"])
    pipe_r = Pipeline(world["prof"], world["ref_calib"])
    can_b = pipe_b.process(world["b"].wrist(WRIST_Q), "wrist", upto="colour")
    can_r = pipe_r.process(world["ref"].wrist(WRIST_Q), "wrist", upto="colour")
    big = lambda im: cv2.resize(im, (640, 480), interpolation=cv2.INTER_CUBIC)  # noqa: E731
    # The camera centres differ (the mount moved), so only the rotation is normalized: allow a few px of parallax.
    assert _corner_error(big(can_b), big(can_r), world["prof"].board) < 8.0


def test_wrist_pose_perturbation_cancels(world, tmp_path):
    """The wrist pose is set by hand; a different pose (within tolerance) must give the same mount correction."""
    b = world["b"]
    q2 = WRIST_Q + np.radians([3.0, 2.0, -2.0, 2.0, 0.0, 0.0])
    cap = CaptureFolder(b.write_capture(tmp_path / "cap2", q2, poses=BACKGROUND_Q, known_intrinsics=True))
    c2 = calibration.calibrate(cap, world["prof"], tmp_path / "c2.json", arm=b.arm)
    from camnorm.geometry import rotation_angle_deg

    assert rotation_angle_deg(c2.R_wrist @ world["calib"].R_wrist.T) < 0.7


def test_wrist_pose_out_of_tolerance_is_refused(world, tmp_path):
    b = world["b"]
    q2 = WRIST_Q + np.radians([10.0, 0, 0, 0, 0, 0])
    cap = CaptureFolder(b.write_capture(tmp_path / "cap3", q2, poses=BACKGROUND_Q[:1], known_intrinsics=True))
    with pytest.raises(measure.CalibrationError, match="wrist calibration pose"):
        calibration.calibrate(cap, world["prof"], tmp_path / "c3.json", arm=b.arm)


def test_colour_cast_is_removed(world):
    pipe_b = Pipeline(world["prof"], world["calib"])
    from camnorm.measure import patches_top

    pts, half = patches_top(world["prof"].card, world["prof"].H_board_to_canon)
    from camnorm import colour

    got = colour.sample_patches(pipe_b.process(world["b"].top(START_Q), "top", upto="colour"), pts, half)
    assert colour.mean_error(got, world["prof"].ref_patches_top) < 5.0


def test_background_mask_greys_desk_and_clutter_keeps_arm_and_new_object(world):
    b = world["b"]
    pipe = Pipeline(world["prof"], world["calib"])
    assert pipe.plate is not None
    q = np.array([0.6, -0.6, 0.6, 1.0, 0.0, 0.0])  # a pose not among the background poses
    tex = b.tex_clear.copy()
    # A task object (red block) dropped at base (300, -150) mm, outside the keep zone.
    from .synth import TEX_PX_PER_MM as s, X0, Y0

    cv2.rectangle(tex, (round((280 - X0) * s), round((-170 - Y0) * s)), (round((320 - X0) * s), round((-130 - Y0) * s)),
                  (200, 30, 30), -1)
    frame = b.top(q, tex=tex)
    stages, greyed = pipe.stages(frame, "top", with_masks=True)
    bg = greyed["background"]
    H = world["prof"].H_base_to_canon
    to_px = lambda x, y: np.round(cv2.perspectiveTransform(np.array([[[x, y]]], float), H)[0, 0]).astype(int)  # noqa
    ox, oy = to_px(300, -150)
    assert not bg[oy - 2:oy + 3, ox - 2:ox + 3].any(), "the new object was greyed"
    cx, cy = to_px(275, -260)  # inside the first clutter box (static, in the plate)
    assert bg[cy - 2:cy + 3, cx - 2:cx + 3].all(), "static clutter was not greyed"
    # The arm itself is kept: its silhouette is mostly not greyed.
    sil = b.arm.silhouette(q, world["calib"].top_K, world["calib"].top_R_cam_from_base, world["calib"].top_t_cam_mm)
    from camnorm.geometry import canon_to_undistorted

    ux, uy = canon_to_undistorted(world["calib"].H_top, world["prof"].top_size)
    arm = cv2.remap(sil, ux, uy, cv2.INTER_NEAREST) > 0
    region = pipe.region
    assert (bg & arm & region).sum() < 0.1 * (arm & region).sum()
    # Desk far from anything changes is greyed.
    dx, dy = to_px(-60, 280)
    assert bg[dy - 2:dy + 3, dx - 2:dx + 3].all()


def test_profile_mismatch_is_refused(world):
    other = P.Profile.from_json({**world["prof"].to_json(), "version": 2})
    with pytest.raises(measure.CalibrationError):
        world["calib"].check_profile(other)


def test_calibration_writes_check_images(world):
    check = world["tmp"] / "b_calib.check"
    for name in ("top_canonical.png", "wrist_canonical.png", "top_vs_reference.png", "pose_coverage.png",
                 "arm_silhouettes.png"):
        assert (check / name).exists(), name


def test_viewer_stage_grid(world):
    pipe = Pipeline(world["prof"], world["calib"])
    b = world["b"]
    g = viewer.frame_grid(pipe, {"top": b.top(BACKGROUND_Q[0]), "wrist": b.wrist(WRIST_Q)},
                          references={"top": world["ref_top"], "wrist": world["ref_wrist"]})
    out = Path(__file__).resolve().parents[4] / "outputs" / "camnorm" / "test_views"
    viewer.write_png(out / "stages_rig_b.png", g)
    assert g.shape[0] == 2 * viewer.PANEL_H + 4
    html = viewer.write_html(out / "stages_rig_b.html", [g, g], [0, 1], "test")
    assert html.stat().st_size > 1000


def test_clipped_card_is_refused(world, tmp_path):
    """An over-exposed camera clips the light patches; the colour fit must refuse rather than tint everything."""
    hot = other_rig()
    hot.colour = np.hstack([np.diag([1.35, 1.3, 1.25]), np.array([[20.0], [20.0], [20.0]])])
    cap = CaptureFolder(hot.write_capture(tmp_path / "hot", WRIST_Q, poses=BACKGROUND_Q[:1], known_intrinsics=True))
    with pytest.raises(measure.CalibrationError, match="clipped"):
        calibration.calibrate(cap, world["prof"], tmp_path / "hot.json", arm=hot.arm)


# ---- render a raw dataset -------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def rendered(world):
    from camnorm import render

    from .sim_dataset import record

    raw = record(world["b"], world["tmp"] / "raw_b", episodes=2, frames=12)
    render.write_stamp(raw, {"rig": "rig_b", "calibration_hash": world["calib"].hash})
    out = render.render(raw, world["tmp"] / "norm_b", world["prof"], world["calib"], progress=lambda *_: None)
    return raw, out


def test_render_matches_pipeline_up_to_codec_noise(world, rendered):
    from camnorm import datasets

    raw, out = rendered
    pipe = Pipeline(world["prof"], world["calib"])
    for cam in ("top", "wrist"):
        src = list(datasets.episode_frames(raw, 1, cam))
        got = list(datasets.episode_frames(out, 1, cam))
        assert len(src) == len(got) == 12
        want = np.stack([pipe.process(f, cam) for f in src]).astype(int)
        err = np.abs(np.stack(got).astype(int) - want)
        assert err.mean() < 3.0, (cam, err.mean())
    # Greyed pixels stay grey through the codec (the background threshold has margin over codec noise).
    _, greyed = pipe.stages(src_top := next(datasets.episode_frames(raw, 0, "top")), "top", with_masks=True)
    first = next(datasets.episode_frames(out, 0, "top")).astype(int)
    inner = cv2.erode((greyed["background"] | greyed["region"]).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    assert np.abs(first[inner] - world["prof"].steps.grey).mean() < 3.0
    assert world["prof"].steps.background_threshold > 4 * np.abs(first[inner] - world["prof"].steps.grey).mean()


def test_render_stamps_profile_and_loads_in_lerobot(world, rendered):
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    from camnorm import render

    raw, out = rendered
    assert render.profile_tag(out) == (world["prof"].id, world["prof"].hash)
    assert render.profile_tag(raw) is None
    ds = LeRobotDataset(f"local/{out.name}", root=out)
    item = ds[0]
    assert tuple(item["observation.images.top"].shape) == (3, 240, 320)
    np.testing.assert_allclose(item["action"].numpy(), LeRobotDataset(f"local/{raw.name}", root=raw)[0]["action"])


def test_render_refuses_wrong_rig_and_normalized_input(world, rendered, tmp_path):
    from camnorm import render

    raw, out = rendered
    with pytest.raises(measure.CalibrationError, match="already normalized"):
        render.render(out, tmp_path / "x", world["prof"], world["calib"])
    with pytest.raises(measure.CalibrationError, match="recorded on rig"):
        render.render(raw, tmp_path / "y", world["prof"], world["ref_calib"])


def test_viewer_episode_video_and_html(world, rendered):
    raw, _ = rendered
    pipe = Pipeline(world["prof"], world["calib"])
    out = Path(__file__).resolve().parents[4] / "outputs" / "camnorm" / "test_views"
    paths = viewer.view_episode(pipe, raw, 0, out, html_frames=6,
                                references={"top": world["ref_top"], "wrist": world["ref_wrist"]})
    import av

    with av.open(str(paths["video"])) as c:
        assert sum(1 for _ in c.decode(video=0)) == 12
    assert paths["html"].read_text().count("data:image/jpeg") == 6


# ---- train + inference --------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def trained(world, rendered):
    from camnorm import train

    _, norm = rendered
    out = world["tmp"] / "train_out"
    args = [f"--dataset.repo_id=local/{norm.name}", f"--dataset.root={norm}", "--policy.type=act",
            "--policy.device=cpu", "--policy.push_to_hub=false", "--policy.dim_model=64", "--policy.n_heads=2",
            "--policy.dim_feedforward=128", "--policy.n_encoder_layers=1", "--policy.n_decoder_layers=1",
            "--policy.chunk_size=4", "--policy.n_action_steps=4", "--steps=2", "--batch_size=2", "--save_freq=2",
            "--num_workers=0", f"--output_dir={out}", "--log_freq=1"]
    patched = train.train(args, profile_dir=world["tmp"] / "profile")
    return out, patched


def test_train_refuses_raw_dataset(rendered):
    from camnorm import train

    raw, _ = rendered
    with pytest.raises(measure.CalibrationError, match="not normalized"):
        train.check_datasets([raw])


def test_checkpoint_normalizes_raw_frames_and_acts(world, trained, monkeypatch):
    import torch
    from lerobot.policies.act.modeling_act import ACTPolicy
    from lerobot.processor.pipeline import DataProcessorPipeline

    out, patched = trained
    assert patched
    model_dir = patched[-1]
    monkeypatch.setenv("CAMNORM_CALIBRATION", str(world["tmp"] / "b_calib.json"))
    pre = DataProcessorPipeline.from_pretrained(model_dir, config_filename="policy_preprocessor.json")
    b = world["b"]
    q = np.array([0.3, -1.0, 0.8, 1.2, 0.0, 0.2])
    raw_top, raw_wrist = b.top(q), b.wrist(q)
    to_t = lambda im: torch.from_numpy(im).permute(2, 0, 1)[None].float() / 255.0  # noqa: E731
    obs = {"observation.images.top": to_t(raw_top), "observation.images.wrist": to_t(raw_wrist),
           "observation.state": torch.zeros(1, 6)}
    # The camnorm step alone: exact match with the pipeline.
    step = pre.steps[0]
    got = step.observation(dict(obs))
    pipe = Pipeline(world["prof"], world["calib"])
    want = pipe.process(raw_top, "top")
    np.testing.assert_array_equal(np.round(got["observation.images.top"][0].permute(1, 2, 0).numpy() * 255), want)
    # The whole preprocessor + policy: an action comes out.
    policy = ACTPolicy.from_pretrained(model_dir)
    batch = pre(obs)
    with torch.no_grad():
        action = policy.select_action(batch)
    assert action.shape[-1] == 6


def test_checkpoint_without_calibration_says_what_to_do(world, trained, monkeypatch):
    from lerobot.processor.pipeline import DataProcessorPipeline
    import torch

    monkeypatch.delenv("CAMNORM_CALIBRATION", raising=False)
    pre = DataProcessorPipeline.from_pretrained(trained[1][-1], config_filename="policy_preprocessor.json")
    with pytest.raises(RuntimeError, match="CAMNORM_CALIBRATION"):
        pre.steps[0].observation({"observation.images.top": torch.zeros(1, 3, 480, 640)})


def test_checkpoint_refuses_calibration_for_other_profile(world, trained, monkeypatch, tmp_path):
    from lerobot.processor.pipeline import DataProcessorPipeline
    import torch

    from camnorm.calibration import RigCalibration

    c = RigCalibration.load(world["tmp"] / "b_calib.json")
    c.profile_version = 9
    c.save(tmp_path / "other.json", None)
    monkeypatch.setenv("CAMNORM_CALIBRATION", str(tmp_path / "other.json"))
    pre = DataProcessorPipeline.from_pretrained(trained[1][-1], config_filename="policy_preprocessor.json")
    with pytest.raises(measure.CalibrationError, match="recalibrate"):
        pre.steps[0].observation({"observation.images.top": torch.zeros(1, 3, 480, 640)})
