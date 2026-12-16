import numpy as np

from camnorm import robot_model as rm

from . import synth


def test_joint_map_roundtrip_with_signs_and_offsets():
    jm = rm.JointMap(sign=(1, -1, 1, -1, 1), offset_rad=(0.1, 0, -0.2, 0, 0.05))
    q = np.array([0.3, -1.1, 0.9, 1.2, -0.4, 0.6])
    readings = jm.from_qpos(q)
    assert set(readings) == {f"{j}.pos" for j in ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex",
                                                  "wrist_roll", "gripper")}
    np.testing.assert_allclose(jm.to_qpos(readings), q, atol=1e-9)
    np.testing.assert_allclose(jm.to_qpos({k.split(".")[0]: v for k, v in readings.items()}), q, atol=1e-9)


def test_silhouette_matches_rendered_arm():
    arm = rm.ArmModel(640, 480)
    K = synth.K_from(520.0)
    R, t = synth.look_at((520.0, 0.0, 600.0), (160.0, 0.0, 0.0))
    q = np.array([0.4, -0.8, 0.9, 0.7, 0.0, 0.3])
    rgb, mask = arm.render(q, K, R, t)
    assert 2_000 < (mask > 0).sum() < 0.5 * mask.size
    # Outside the silhouette MuJoCo shows its background (no floor in the model); inside, the arm's colours.
    bg = np.median(rgb[mask == 0], axis=0)
    inside_differs = (np.abs(rgb[mask > 0].astype(int) - bg).max(axis=1) > 10).mean()
    assert inside_differs > 0.9
    arm.close()


def test_footprint_is_around_the_origin():
    fp, z = rm.base_footprint_mm()
    assert fp[:, 0].min() < 0 < fp[:, 0].max() and fp[:, 1].min() < 0 < fp[:, 1].max()
    assert abs(z) < 10
