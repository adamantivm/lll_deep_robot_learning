"""Unit tests for the building blocks: spec, board, geometry, colour, masks (no MuJoCo)."""

import cv2
import numpy as np
import pytest

from camnorm import board as B
from camnorm import colour, geometry, masks
from camnorm.spec import BoardSpec, CardSpec, StepSettings, TemplateSpec, from_dict, to_dict

from . import synth


# ---- spec --------------------------------------------------------------------------------------------------
def test_spec_roundtrip_and_strict_keys():
    s = StepSettings(background_threshold=30)
    assert from_dict(StepSettings, to_dict(s)) == s
    with pytest.raises((KeyError, TypeError, ValueError)):
        from_dict(StepSettings, {"no_such_setting": 1})


# ---- board -------------------------------------------------------------------------------------------------
def test_board_detects_its_own_image():
    spec = BoardSpec()
    img = B.board_image(spec, px_per_mm=3.0)
    img = cv2.copyMakeBorder(img, 40, 40, 40, 40, cv2.BORDER_CONSTANT, value=(255, 255, 255))
    ids, px = B.detect(img, spec)
    assert len(ids) == (spec.squares_x - 1) * (spec.squares_y - 1)
    mm = B.corner_points_mm(spec)[ids]
    np.testing.assert_allclose(px, mm * 3.0 + 40, atol=1.0)


def test_board_to_base_is_a_proper_rotation_and_sheet_is_not_mirrored():
    t = TemplateSpec(gap_mm=10, board_origin_mm=(100.0, -50.0, 0.0), paper_mm=(297, 420))
    R, tr = B.board_to_base(t)
    assert np.isclose(np.linalg.det(R), 1.0)
    # Board x runs to the robot's left (+y), board y forward (+x).
    np.testing.assert_allclose(R @ [1, 0, 0], [0, 1, 0])
    np.testing.assert_allclose(R @ [0, 1, 0], [1, 0, 0])
    np.testing.assert_allclose(tr, [100, -50, 0])


# ---- geometry ----------------------------------------------------------------------------------------------
K = synth.K_from(500.0)
D = np.array([-0.15, 0.03, 0.0, 0.0, 0.0])  # k3 = 0: the default lens model


def _views(n=20, seed=0):
    spec = BoardSpec()
    tex, T = synth.board_texture(spec)
    rng = np.random.default_rng(seed)
    w, h = spec.size_mm
    out = []
    for _ in range(n):
        R = synth.rot(rng.uniform(-30, 30), rng.uniform(-30, 30), rng.uniform(-15, 15))
        # Close and spread out, so corners reach the edges of the image (as the capture guide asks for).
        t = np.array([rng.uniform(-150, 150), rng.uniform(-110, 110), rng.uniform(300, 420)]) - R @ [w / 2, h / 2, 0]
        out.append(synth.distort(synth.plane_view(tex, T, K, R, t, background=(90, 90, 90)), K, D))
    return spec, out


def test_intrinsics_recover_known_lens():
    spec, views = _views()
    intr = geometry.calibrate_intrinsics(views, spec, min_corners=12)
    assert intr.rms_px < 0.5
    np.testing.assert_allclose(intr.K[0, 0], K[0, 0], rtol=0.02)
    # Same undistortion of the image corners within a pixel.
    pts = np.array([[80.0, 60.0], [560.0, 420.0], [320.0, 240.0]])
    a = geometry.undistort_px(pts, intr)
    b = cv2.undistortPoints(pts.reshape(-1, 1, 2), K, D, P=K).reshape(-1, 2)
    np.testing.assert_allclose(a, b, atol=1.5)


def test_intrinsics_refuse_too_few_views():
    spec, views = _views(n=2)
    with pytest.raises(ValueError):
        geometry.calibrate_intrinsics(views, spec, min_corners=12)


def test_top_map_undoes_distortion_and_homography():
    # A known undistorted->canonical homography; the map must send canonical pixels to the right raw pixels.
    intr = geometry.Intrinsics(K=K, D=D, size=(640, 480))
    H = np.array([[0.5, 0.02, -20.0], [-0.01, 0.5, -10.0], [0.0, 0.0, 1.0]])
    mx, my, cov = geometry.top_map(H, intr, (240, 180))
    assert cov > 0.99
    canon = np.array([[10.0, 10.0], [200.0, 150.0], [120.0, 90.0]])
    und = cv2.perspectiveTransform(canon.reshape(-1, 1, 2), np.linalg.inv(H)).reshape(-1, 2)
    raw = cv2.projectPoints(np.c_[cv2.undistortPoints(und.reshape(-1, 1, 2), K, None).reshape(-1, 2),
                                  np.ones(3)], np.zeros(3), np.zeros(3), K, D)[0].reshape(-1, 2)
    got = np.stack([mx[canon[:, 1].astype(int), canon[:, 0].astype(int)],
                    my[canon[:, 1].astype(int), canon[:, 0].astype(int)]], 1)
    np.testing.assert_allclose(got, raw, atol=0.05)


def test_wrist_map_identity_is_undistortion_and_reports_coverage():
    intr = geometry.Intrinsics(K=K, D=D, size=(640, 480))
    Kc = geometry.canonical_wrist_K((320, 240), 60.0)
    _, _, cov = geometry.wrist_map(np.eye(3), Kc, intr, (320, 240))
    assert cov > 0.999
    _, _, cov_wide = geometry.wrist_map(np.eye(3), geometry.canonical_wrist_K((320, 240), 140.0), intr, (320, 240))
    assert cov_wide < 0.9


# ---- colour ------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("linear", [False, True])
def test_colour_fit_recovers_affine(linear):
    rng = np.random.default_rng(0)
    target = synth.PATCH_COLOURS.astype(float)
    M_true = np.hstack([np.eye(3) * 0.85 + rng.normal(0, 0.03, (3, 3)), rng.normal(0, 4, (3, 1))])
    src = np.clip(target @ M_true[:, :3].T + M_true[:, 3], 0, 255)
    M = colour.fit(src, target, linear=False)
    assert colour.mean_error(colour.apply_to_colours(src, M, False), target) < 1.0
    img = np.round(src).astype(np.uint8).reshape(4, 6, 3)
    out = colour.apply(img, colour.fit(img.reshape(-1, 3).astype(float), target, linear), linear)
    assert np.abs(out.reshape(-1, 3).astype(float) - target).mean() < (3.0 if linear else 1.5)


def test_colour_fit_needs_patches():
    with pytest.raises(ValueError):
        colour.fit(np.full((3, 3), np.nan), np.zeros((3, 3)), False)


def test_sample_patches_marks_offimage_nan():
    img = np.zeros((50, 50, 3), np.uint8)
    img[10:20, 10:20] = (10, 20, 30)
    s = colour.sample_patches(img, np.array([[15.0, 15.0], [200.0, 15.0]]), 3)
    np.testing.assert_allclose(s[0], [10, 20, 30])
    assert np.isnan(s[1]).all()


# ---- masks -------------------------------------------------------------------------------------------------
def test_clean_plate_ignores_arm_and_reports_uncovered():
    h, w = 40, 60
    bg = np.full((h, w, 3), 100, np.uint8)
    frames, arms = [], []
    for x0 in (0, 20, 40):
        f = bg.copy()
        m = np.zeros((h, w), bool)
        m[:, x0:x0 + 20] = True
        f[m] = 250
        frames.append(f)
        arms.append(m)
    care = np.ones((h, w), bool)
    plate, count, unc = masks.clean_plate(np.stack(frames), np.stack(arms), care, min_free=2)
    assert not unc.any()
    assert (plate == 100).all()
    arms[1][:, :] = True  # arm everywhere in pose 1: columns 20..40 are now free in only 0 poses? (0 and 2 hide them)
    _, _, unc = masks.clean_plate(np.stack(frames), np.stack(arms), care, min_free=2)
    assert unc[:, :40].any()


def test_background_mask_greys_static_scene_keeps_new_objects_and_keep_zone():
    rng = np.random.default_rng(0)
    plate = np.full((60, 80, 3), 120, np.uint8)
    plate[5:15, 60:75] = (30, 30, 200)  # static clutter, present when the plate was taken
    frame = np.clip(plate + rng.normal(0, 3, plate.shape), 0, 255).astype(np.uint8)  # sensor noise
    frame[10:30, 10:30] = (20, 200, 20)  # a task object that is not in the plate
    keep = np.zeros((60, 80), bool)
    keep[40:60, 40:80] = True  # e.g. the gripper's work area
    bg = masks.background(frame, plate, keep, threshold=24, open_px=3, dilate_px=3)
    assert not bg[12:28, 12:28].any()  # the new object stays
    assert bg[7:13, 63:72].all()  # static clutter is greyed
    assert bg[0:5, 0:40].all()  # plain desk is greyed despite noise
    assert not bg[keep].any()  # never inside the keep zone


def test_polygon_raster_in_canonical_space():
    H = np.array([[2.0, 0, 10], [0, 2.0, 5], [0, 0, 1]])
    poly = masks.polygon_to_canon(np.array([[0, 0], [10, 0], [10, 10], [0, 10]], float), H)
    m = masks.raster(poly, (40, 40))
    assert m[15, 20] and not m[2, 2] and not m[30, 35]
