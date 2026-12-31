"""From views of the target to joint zeros.

A view is one arm pose: the ticks of the five arm joints and what the wrist camera detected. The fit
explains every detected point through the chain

    sheet -> base -> arm (ticks, joint zeros) -> gripper -> camera -> pixel

and solves for the joint zeros, the pose of the sheet, the pose of the camera on the gripper, and a
small unknown deviation of every joint in every view. Those per-view deviations stand for what the
encoders do not report (their nonlinearity, play, flex); without them the fit would push that error
into the pixels and the zeros would come out several times less accurate.

Two things cannot be told apart by any such data and are held fixed unless asked otherwise:
the pan zero versus a rotation of the sheet about the pan axis, and the wrist-roll zero versus a
rotation of the camera about the roll axis.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field, replace

import cv2
import numpy as np
from _board import Board, Detection, compose_offsets, move_points
from kinematics import (
    ARM_JOINTS,
    CameraIntrinsics,
    FixedCamera,
    JointMap,
    Kinematics,
    fk,
    invert,
    model,
    pose_matrix,
    pose_vector,
    rotation_angle_deg,
)
from scipy import sparse

PITCH_JOINTS = (1, 2, 3)  # shoulder_lift, elbow_flex, wrist_flex
FULL_LENS_VIEWS = 10  # views with enough corners before the whole lens model is fitted


@dataclass
class View:
    ticks: np.ndarray  # (5,) Present_Position of the arm joints when the frame was taken
    detection: Detection
    goal: np.ndarray | None = None  # (5,) Goal_Position at that moment
    name: str = ""


@dataclass
class FitOptions:
    free_joints: tuple[int, ...] = PITCH_JOINTS
    latent: bool = True  # per-view joint deviations
    sigma_joint_deg: float = 0.3  # how far a joint may be from what its encoder says, per view
    sigma_corner_px: float = 0.3
    sigma_marker_px: float = 0.6
    use_markers: bool = True  # marker corners as extra, less precise points (they fill close-ups)
    huber: float = 2.5  # residuals beyond this many sigmas count linearly
    max_iterations: int = 60
    min_points: int = 6  # a view with fewer points than this is left out
    # The two pages of the target are joined by hand: where the FAR page really lies against the
    # NEAR one is measured from the pictures that show both (fit_page_offset), gently held to
    # where the alignment marks put it.
    fit_pages: bool = True
    sigma_page_m: float = 0.005
    sigma_page_deg: float = 1.5
    min_page_points: int = 8  # points of each page that such a picture must show


@dataclass
class Prior:
    """What is believed before any view is seen. A few views, or views from similar poses, leave
    whole directions open (the wrist-flex zero against the tilt of the camera in its mount, the lift
    zero against a sheet that slopes); the prior decides those, and the fit reports them as unknown.
    Forty good views outweigh it a thousand times over."""

    joint_map: JointMap  # the zeros as assumed
    T_gripper_camera: np.ndarray  # the camera where the CAD model, or the last calibration, has it
    sigma_zero_deg: float = 6.0
    # Wide: on jon_desk the camera turned out to sit 47 mm from where the CAD model has it, 9° turned.
    sigma_camera_deg: float = 10.0
    sigma_camera_m: float = 0.030
    # The sheet lies flat on the table the robot stands on: the plane z = table_z of the base frame.
    table_z: float = 0.0
    sigma_tilt_deg: float = 2.0
    sigma_height_m: float = 0.010


@dataclass
class Fit:
    zero_offsets: np.ndarray  # (5,) radians to add to the angles of the starting joint map
    zero_std: np.ndarray  # (5,) radians: what the fit itself says it does not know (0 = held fixed)
    T_base_board: np.ndarray
    T_gripper_camera: np.ndarray
    latent: np.ndarray  # (n_views, 5) radians
    cost: float
    reprojection_rms_px: float  # chessboard corners only, unweighted
    view_rms_px: np.ndarray
    converged: bool


# ---- the camera alone


def view_points(
    board: Board, detection: Detection, markers: bool = True
) -> tuple[np.ndarray, np.ndarray, int]:
    """Board points and their pixels for one detection: chessboard corners first, then marker corners.
    Also returns how many of them are chessboard corners."""
    points, pixels = [board.corner_points[detection.ids]], [detection.corners]
    if markers and len(detection.marker_ids):
        rows = np.searchsorted(board.marker_ids, detection.marker_ids)
        points.append(board.marker_points[rows].reshape(-1, 3))
        pixels.append(detection.marker_corners.reshape(-1, 2))
    return np.concatenate(points), np.concatenate(pixels), len(detection.ids)


def on_far_page(board: Board, detection: Detection, markers: bool = True) -> np.ndarray:
    """For the points of view_points, in that order: whether each lies on the target's FAR page."""
    far = [board.corner_far[detection.ids]]
    if markers and len(detection.marker_ids):
        rows = np.searchsorted(board.marker_ids, detection.marker_ids)
        far.append(np.repeat(board.marker_far[rows], 4))
    return np.concatenate(far)


def calibrate_intrinsics(
    board: Board,
    views: list[View],
    size: tuple[int, int],
    lens: str = "k2",
    min_corners: int = 8,
    start: CameraIntrinsics | None = None,
    pages_apart: bool = True,
) -> tuple[CameraIntrinsics, float, int]:
    """Camera matrix and distortion from the images alone (no robot involved).

    pages_apart: each page of the target is taken as a flat target of its own, so that the lens
    does not depend on how exactly the pages were joined. False once that is known: a view of
    both pages then counts as one view of one larger target, which says more.

    lens: "k2" = k1 k2 p1 p2, "k3" adds k3, "rational" adds k3..k6.
    Returns the intrinsics, the RMS reprojection error in pixels and the number of views used.
    """
    usable, object_points, image_points = [], [], []
    for view in views:
        ids, corners = view.detection.ids, view.detection.corners
        seen = False
        far = board.corner_far[ids]
        for on_page in (far, ~far) if pages_apart else (np.ones(len(ids), bool),):
            if on_page.sum() >= min_corners:
                object_points.append(board.corner_points[ids[on_page]].astype(np.float32))
                image_points.append(corners[on_page].astype(np.float32))
                seen = True
        usable += [view] if seen else []
    start = start or CameraIntrinsics.nominal(size)
    if len(usable) < 4:
        return start, float("nan"), len(usable)
    used_views = len(usable)
    flags = cv2.CALIB_USE_INTRINSIC_GUESS
    count = {"k2": 4, "k3": 5, "rational": 8}[lens]
    if used_views < FULL_LENS_VIEWS:
        # A handful of views cannot tell the principal point or the finer distortion from the
        # poses they were taken from, and a free fit of them comes out wild: one focal length
        # and one distortion term only.
        flags |= cv2.CALIB_FIX_PRINCIPAL_POINT | cv2.CALIB_FIX_ASPECT_RATIO
        flags |= cv2.CALIB_ZERO_TANGENT_DIST | cv2.CALIB_FIX_K2 | cv2.CALIB_FIX_K3
        count = 4
    else:
        flags |= {"k2": cv2.CALIB_FIX_K3, "k3": 0, "rational": cv2.CALIB_RATIONAL_MODEL}[lens]
    # One view that the lens cannot explain (a marker read wrongly, a reflection) bends the lens
    # for all the others: such views are left out and the rest is calibrated again.
    for _ in range(4):
        rms, K, dist, _, _, _, _, per_view = cv2.calibrateCameraExtended(
            object_points, image_points, tuple(size), start.K.copy(), np.zeros(5), flags=flags
        )
        per_view = per_view.ravel()
        keep = per_view <= max(1.0, 4 * float(np.median(per_view)))
        if keep.all() or keep.sum() < 4:
            break
        object_points = [p for p, k in zip(object_points, keep) if k]
        image_points = [p for p, k in zip(image_points, keep) if k]
    return CameraIntrinsics(tuple(size), K, dist.reshape(-1)[:count].copy()), float(rms), used_views


def board_in_camera(
    board: Board, detection: Detection, intrinsics: CameraIntrinsics, markers: bool = True
) -> tuple[np.ndarray, float] | None:
    """T_camera_board from one image, and its RMS reprojection error. None with too few points."""
    points, pixels, _ = view_points(board, detection, markers)
    if len(points) < 6:
        return None
    dist = np.asarray(intrinsics.dist, float)
    try:
        # IPPE returns both poses that a flat target allows, best first.
        found, rvecs, tvecs, _errors = cv2.solvePnPGeneric(
            points, pixels, intrinsics.K, dist, flags=cv2.SOLVEPNP_IPPE
        )
    except cv2.error:
        return None
    if not found:
        return None
    rvec, tvec = cv2.solvePnPRefineLM(points, pixels, intrinsics.K, dist, rvecs[0], tvecs[0])
    T = pose_matrix(np.concatenate([rvec.reshape(3), tvec.reshape(3)]))
    in_camera = points @ T[:3, :3].T + T[:3, 3]
    error = float(np.sqrt(np.mean((intrinsics.project(in_camera) - pixels) ** 2) * 2))
    return T, error


def average_pose(poses: np.ndarray) -> np.ndarray:
    """A robust middle of (n, 4, 4) poses: median position, mean rotation of the nearer half."""
    poses = np.asarray(poses)
    position = np.median(poses[:, :3, 3], axis=0)
    distance = np.linalg.norm(poses[:, :3, 3] - position, axis=1)
    near = poses[distance <= np.median(distance)]
    U, _, Vt = np.linalg.svd(near[:, :3, :3].sum(axis=0))
    R = U @ np.diag([1.0, 1.0, np.linalg.det(U @ Vt)]) @ Vt
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, position
    return T


def initial_board_pose(
    board: Board,
    views: list[View],
    intrinsics: CameraIntrinsics,
    joint_map: JointMap,
    T_gripper_camera: np.ndarray,
) -> np.ndarray:
    """Where the sheet is in the base frame, from every view's own estimate of it."""
    estimates = []
    for view in views:
        found = board_in_camera(board, view.detection, intrinsics)
        if found is not None:
            estimates.append(fk(joint_map.angles(view.ticks)) @ T_gripper_camera @ found[0])
    if not estimates:
        raise ValueError("the target was not found in any view")
    return average_pose(np.array(estimates))


# ---- how the target's two pages lie against each other


def fit_page_offset(
    board: Board,
    detections: list[Detection],
    intrinsics: CameraIntrinsics,
    options: FitOptions | None = None,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Where the FAR page really lies against the NEAR one, from the pictures that show both.

    The pages are joined by hand, by their alignment marks. A picture that shows enough of both
    says how far off that came out, with nothing but the lens in between: the arm is not involved,
    so a join that is a little off cannot leak into the joint zeros. Least squares over the page's
    offset and the camera pose of every such picture.

    Returns the step (dx, dy, angle) to give to board.moved(), what the fit says it does not know
    of it, and the number of pictures used. With fewer than two there is nothing to go by: zeros,
    the spread of the belief the fit is held to, and that number.
    """
    from scipy.optimize import least_squares

    options = options or FitOptions()
    sigma_page = np.r_[
        options.sigma_page_m, options.sigma_page_m, np.radians(options.sigma_page_deg)
    ]
    blocks, poses = [], []
    for detection in detections:
        points, pixels, n_corners = view_points(board, detection, options.use_markers)
        far = on_far_page(board, detection, options.use_markers)
        if min(far.sum(), (~far).sum()) < options.min_page_points:
            continue
        found = board_in_camera(board, detection, intrinsics, options.use_markers)
        if found is None:
            continue
        sigma = np.r_[
            np.full(n_corners, options.sigma_corner_px),
            np.full(len(points) - n_corners, options.sigma_marker_px),
        ]
        blocks.append((points, pixels, sigma, far))
        poses.append(pose_vector(found[0]))
    if len(blocks) < 2:
        return np.zeros(3), sigma_page, len(blocks)

    def residuals(x):
        parts = []
        for i, (points, pixels, sigma, far) in enumerate(blocks):
            T = pose_matrix(x[3 + 6 * i : 9 + 6 * i])
            laid = np.where(far[:, None], move_points(points, board.pivot, x[:3]), points)
            in_camera = laid @ T[:3, :3].T + T[:3, 3]
            in_camera[:, 2] = np.maximum(in_camera[:, 2], 1e-3)
            parts.append(((intrinsics.project(in_camera) - pixels) / sigma[:, None]).ravel())
        # held to where the alignment marks put the page, not to where this fit began
        parts.append(compose_offsets(board.page_offset, x[:3]) / sigma_page)
        return np.concatenate(parts)

    x0 = np.r_[np.zeros(3), np.concatenate(poses)]
    result = least_squares(
        residuals, x0, x_scale="jac", loss="huber", f_scale=options.huber, max_nfev=60
    )
    r, J = residuals(result.x), result.jac
    weight = np.where(np.abs(r) <= options.huber, 1.0, options.huber / np.maximum(np.abs(r), 1e-12))
    covariance = np.linalg.pinv(J.T @ (J * weight[:, None]))
    inflate = max(1.0, float((weight * r * r).sum()) / max(1, len(r) - len(result.x)))
    std = np.sqrt(np.maximum(np.diag(covariance)[:3], 0.0) * inflate)
    if not np.all(std < sigma_page):  # no better than the belief it began with: not a measurement
        return np.zeros(3), sigma_page, 0
    return result.x[:3].copy(), std, len(blocks)


# ---- a camera that stands still (the overhead camera)


@dataclass
class FixedCameraFit:
    camera: FixedCamera
    T_camera_board: np.ndarray
    rms_px: float  # chessboard corners, unweighted
    frames: int  # pictures that showed the sheet
    points: int  # distinct points (chessboard and marker corners) that entered the fit
    focal_std_px: float  # what the fit itself says it does not know
    position_std_mm: float  # ... of the camera against the sheet, mostly along its line of sight
    tilt_deg: float  # between the camera's line of sight and the sheet's normal

    @property
    def focal_decided(self) -> bool:
        """False when the camera looks so squarely at the sheet that a longer lens further away
        would have taken the same picture."""
        return self.focal_std_px < 0.05 * self.camera.intrinsics.K[0, 0]


def merge_static(detections: list[Detection], share: float = 0.25) -> tuple[Detection, int]:
    """One detection from many pictures of a sheet that did not move, taken while the arm passed
    in front of it: per point, the median of the pictures that show it. A point seen in fewer than
    `share` of the pictures that show the sheet at all is left out. Also returns that number of
    pictures."""
    seen = [d for d in detections if len(d.ids) or len(d.marker_ids)]
    need = max(1, int(np.ceil(share * len(seen))))

    def merge(ids_of, points_of, shape):
        found: dict[int, list] = {}
        for d in seen:
            for point_id, point in zip(ids_of(d), points_of(d)):
                found.setdefault(int(point_id), []).append(point)
        keep = sorted(i for i, points in found.items() if len(points) >= need)
        merged = np.array([np.median(found[i], axis=0) for i in keep], float).reshape(shape)
        return np.array(keep, int), merged

    ids, corners = merge(lambda d: d.ids, lambda d: d.corners, (-1, 2))
    marker_ids, marker_corners = merge(
        lambda d: d.marker_ids, lambda d: d.marker_corners, (-1, 4, 2)
    )
    return Detection(ids, corners, marker_ids, marker_corners), len(seen)


def fit_fixed_camera(
    board: Board,
    detections: list[Detection],
    size: tuple[int, int],
    T_base_board: np.ndarray,
    options: FitOptions | None = None,
) -> FixedCameraFit:
    """Focal length and pose of a camera that saw the sheet from one place only.

    One view of one flat sheet cannot give a whole camera calibration. Seen at a slant it does
    decide one focal length (how fast the far squares shrink) and the camera's pose; it does not
    decide the principal point or the lens distortion, which are taken as the image centre and
    none. Seen squarely it does not even decide the focal length (see FixedCameraFit.focal_decided).
    T_base_board is where the arm's fit found the sheet: it turns the pose into one in the base frame.
    """
    from scipy.optimize import least_squares

    options = options or FitOptions()
    merged, frames = merge_static(detections)
    points, pixels, n_corners = view_points(board, merged, options.use_markers)
    if len(points) < 12:
        raise ValueError(f"the overhead camera shows only {len(points)} points of the sheet")
    sigma = np.r_[
        np.full(n_corners, options.sigma_corner_px),
        np.full(len(points) - n_corners, options.sigma_marker_px),
    ]
    width, height = size
    centre = ((width - 1) / 2, (height - 1) / 2)

    def lens(focal: float) -> CameraIntrinsics:
        K = np.array([[focal, 0, centre[0]], [0, focal, centre[1]], [0, 0, 1.0]])
        return CameraIntrinsics((width, height), K, np.zeros(4))

    def residuals(x):
        T = pose_matrix(x[1:])
        in_camera = points @ T[:3, :3].T + T[:3, 3]
        in_camera[:, 2] = np.maximum(in_camera[:, 2], 1e-3)
        return ((lens(x[0]).project(in_camera) - pixels) / sigma[:, None]).ravel()

    # Where to start: the focal length, out of a wide range, whose best pose fits best.
    starts = []
    for focal in width * np.geomspace(0.4, 4.0, 14):
        found = board_in_camera(board, merged, lens(focal), options.use_markers)
        if found is not None:
            starts.append((found[1], np.r_[focal, pose_vector(found[0])]))
    if not starts:
        raise ValueError("no camera pose explains what the overhead camera shows of the sheet")
    x0 = min(starts, key=lambda s: s[0])[1]
    result = least_squares(
        residuals, x0, x_scale="jac", loss="huber", f_scale=options.huber, max_nfev=200
    )
    x, r, J = result.x, residuals(result.x), result.jac
    weight = np.where(np.abs(r) <= options.huber, 1.0, options.huber / np.maximum(np.abs(r), 1e-12))
    inflate = max(1.0, float((weight * r * r).sum()) / max(1, len(r) - len(x)))
    # Not a pseudo-inverse: that would drop a direction the picture says nothing about (focal length
    # against distance, for a camera square to the sheet) and report it as known exactly.
    scale = np.maximum(np.linalg.norm(J, axis=0), 1e-12)
    values, vectors = np.linalg.eigh((J / scale).T @ ((J / scale) * weight[:, None]))
    values = np.maximum(values, 1e-12 * values.max())
    covariance = (vectors / values) @ vectors.T / np.outer(scale, scale) * inflate
    T_camera_board = pose_matrix(x[1:])
    # The camera's position in the sheet's frame is -R' t: its spread follows from that of (r, t).
    step, where = 1e-6, lambda v: -(pose_matrix(v)[:3, :3].T @ pose_matrix(v)[:3, 3])
    D = np.column_stack(
        [(where(x[1:] + step * np.eye(6)[k]) - where(x[1:])) / step for k in range(6)]
    )
    position = D @ covariance[1:, 1:] @ D.T
    errors = (r.reshape(-1, 2) * sigma[:, None])[:n_corners]
    return FixedCameraFit(
        camera=FixedCamera(T_base_board @ invert(T_camera_board), lens(float(x[0]))),
        T_camera_board=T_camera_board,
        rms_px=float(np.sqrt((errors**2).sum(axis=1).mean())) if n_corners else float("nan"),
        frames=frames,
        points=len(points),
        focal_std_px=float(np.sqrt(max(covariance[0, 0], 0.0))),
        position_std_mm=float(np.sqrt(max(np.trace(position), 0.0)) * 1e3),
        tilt_deg=float(np.degrees(np.arccos(np.clip(abs(T_camera_board[2, 2]), 0.0, 1.0)))),
    )


# ---- the kinematic fit


def fit(
    board: Board,
    views: list[View],
    intrinsics: CameraIntrinsics,
    joint_map: JointMap,
    T_gripper_camera: np.ndarray,
    T_base_board: np.ndarray,
    options: FitOptions | None = None,
    start: Fit | None = None,
    prior: Prior | None = None,
) -> Fit:
    """Least squares over the joint zeros, the sheet pose, the camera pose and the per-view joint
    deviations. T_gripper_camera and T_base_board are where the search starts; `start` continues
    from an earlier fit of the same views (same order). `prior` adds what was believed beforehand."""
    options = options or FitOptions()
    n = len(views)
    free = list(options.free_joints)
    q0 = joint_map.angles(np.array([v.ticks for v in views], float))

    view_index, points, pixels, sigma, is_corner = [], [], [], [], []
    for i, view in enumerate(views):
        p, px, n_corners = view_points(board, view.detection, options.use_markers)
        view_index.append(np.full(len(p), i))
        points.append(p)
        pixels.append(px)
        sigma.append(
            np.r_[
                np.full(n_corners, options.sigma_corner_px),
                np.full(len(p) - n_corners, options.sigma_marker_px),
            ]
        )
        is_corner.append(np.arange(len(p)) < n_corners)
    view_index, points, pixels = (
        np.concatenate(view_index),
        np.concatenate(points),
        np.concatenate(pixels),
    )
    sigma, is_corner = np.concatenate(sigma), np.concatenate(is_corner)
    sigma_joint = np.radians(options.sigma_joint_deg)

    n_free, n_latent = len(free), n * 5 if options.latent else 0
    board_at, camera_at, latent_at = n_free, n_free + 6, n_free + 12

    def unpack(x):
        zero = np.zeros(5)
        zero[free] = x[:n_free]
        latent = x[latent_at:].reshape(n, 5) if options.latent else np.zeros((n, 5))
        return zero, x[board_at:camera_at], x[camera_at:latent_at], latent

    def pixel_errors(x):
        zero, board_step, camera_step, latent = unpack(x)
        T_base_camera = fk(q0 + zero + latent) @ (T_gripper_camera @ pose_matrix(camera_step))
        T_camera_board = invert(T_base_camera) @ (T_base_board @ pose_matrix(board_step))
        T = T_camera_board[view_index]
        in_camera = np.einsum("mij,mj->mi", T[:, :3, :3], points) + T[:, :3, 3]
        in_camera[:, 2] = np.maximum(in_camera[:, 2], 1e-3)  # keep a bad start finite
        return intrinsics.project(in_camera) - pixels

    if prior is not None:
        # The zeros of joint_map, as angle offsets from the prior's zeros (the signs are shared).
        apart = joint_map.angles(np.zeros(5)) - prior.joint_map.angles(np.zeros(5))
        T_camera_prior = invert(prior.T_gripper_camera)
        sigma_camera = np.r_[
            np.full(3, np.radians(prior.sigma_camera_deg)), np.full(3, prior.sigma_camera_m)
        ]
        centre = np.r_[board.corner_points.mean(axis=0), 1.0]

    def prior_errors(x):
        zero, board_step, camera_step, _ = unpack(x)
        camera = pose_vector(T_camera_prior @ T_gripper_camera @ pose_matrix(camera_step))
        sheet = T_base_board @ pose_matrix(board_step)
        return np.concatenate(
            [
                (apart + zero)[free] / np.radians(prior.sigma_zero_deg),
                camera / sigma_camera,
                sheet[:2, 2] / np.radians(prior.sigma_tilt_deg),  # the sheet's normal off vertical
                [((sheet @ centre)[2] - prior.table_z) / prior.sigma_height_m],
            ]
        )

    def residuals(x):
        parts = [(pixel_errors(x) / sigma[:, None]).ravel()]
        if options.latent:
            parts.append(x[latent_at:] / sigma_joint)
        if prior is not None:
            parts.append(prior_errors(x))
        return np.concatenate(parts)

    pixel_rows = 2 * len(points)
    row_view = np.repeat(view_index, 2)

    def jacobian(x):
        # Forward differences. The per-view deviations of different views touch different rows, so
        # one evaluation serves a whole column group: 12 + n_free + 5 evaluations in all.
        base = residuals(x)
        J = np.zeros((len(base), len(x)))
        step = 1e-6
        for k in range(latent_at):
            moved = x.copy()
            moved[k] += step
            J[:, k] = (residuals(moved) - base) / step
        if options.latent:
            rows = np.arange(pixel_rows)
            for joint in range(5):
                moved = x.copy()
                moved[latent_at + joint :: 5] += step
                change = (residuals(moved)[:pixel_rows] - base[:pixel_rows]) / step
                J[rows, latent_at + row_view * 5 + joint] = change
            J[pixel_rows + np.arange(n_latent), latent_at + np.arange(n_latent)] = 1 / sigma_joint
        return J

    x0 = np.zeros(latent_at + n_latent)
    if start is not None:
        x0[:n_free] = start.zero_offsets[free]
        if options.latent and start.latent.shape == (n, 5):
            x0[latent_at:] = start.latent.ravel()
    x, cost, converged = _levenberg_marquardt(
        residuals, jacobian, x0, options.huber, options.max_iterations
    )
    zero, board_step, camera_step, latent = unpack(x)
    errors = pixel_errors(x)
    squared = (errors**2).sum(axis=1)
    # What the fit itself says about its zeros: the curvature of the cost at the solution, made
    # wider when the residuals are larger than the sigmas promised.
    r, J = residuals(x), jacobian(x)
    weight = np.where(np.abs(r) <= options.huber, 1.0, options.huber / np.maximum(np.abs(r), 1e-12))
    covariance = np.linalg.pinv(J.T @ (J * weight[:, None]))
    inflate = max(1.0, float((weight * r * r).sum()) / max(1, len(r) - len(x)))
    zero_std = np.zeros(5)
    zero_std[free] = np.sqrt(np.maximum(np.diag(covariance)[:n_free], 0.0) * inflate)
    view_rms = np.array(
        [
            np.sqrt(squared[(view_index == i) & is_corner].mean())
            if ((view_index == i) & is_corner).any()
            else np.nan
            for i in range(n)
        ]
    )
    return Fit(
        zero_offsets=zero,
        zero_std=zero_std,
        T_base_board=T_base_board @ pose_matrix(board_step),
        T_gripper_camera=T_gripper_camera @ pose_matrix(camera_step),
        latent=latent.copy(),
        cost=cost,
        reprojection_rms_px=float(np.sqrt(squared[is_corner].mean()))
        if is_corner.any()
        else float("nan"),
        view_rms_px=view_rms,
        converged=converged,
    )


def _levenberg_marquardt(residuals, jacobian, x0, huber: float, max_iterations: int):
    """Minimise the Huber loss of residuals(x). Returns x, the cost and whether it settled.

    The Jacobian is mostly zeros (a view's rows only see that view's joint deviations), so the
    normal equations are formed from a sparse copy; a dense SVD of it, which is what scipy's
    least_squares does, took nine tenths of the time.
    """

    def robust(r):
        size = np.abs(r)
        inside = size <= huber
        weight = np.where(inside, 1.0, huber / np.maximum(size, 1e-12))
        return weight, float(np.where(inside, 0.5 * r * r, huber * (size - 0.5 * huber)).sum())

    x = np.array(x0, float)
    r = residuals(x)
    weight, cost = robust(r)
    damping, converged = 1e-3, False
    for _ in range(max_iterations):
        J = sparse.csr_matrix(jacobian(x))
        weighted = J.multiply(weight[:, None]).tocsr()
        A = (J.T @ weighted).toarray()
        gradient = J.T @ (weight * r)
        scale = np.maximum(np.diag(A), 1e-12)
        improved = False
        while damping < 1e10:
            try:
                step = np.linalg.solve(A + damping * np.diag(scale), -gradient)
            except np.linalg.LinAlgError:
                damping *= 10
                continue
            r_new = residuals(x + step)
            weight_new, cost_new = robust(r_new)
            if np.isfinite(cost_new) and cost_new < cost:
                improved = True
                break
            damping *= 4
        if not improved:
            converged = True  # no step helps any more: a minimum as far as we can tell
            break
        gain = (cost - cost_new) / max(cost, 1e-300)
        small = np.linalg.norm(step) < 1e-9 * (1 + np.linalg.norm(x))
        x, r, weight, cost = x + step, r_new, weight_new, cost_new
        damping = max(damping / 3, 1e-9)
        if gain < 1e-10 or small:
            converged = True
            break
    return x, cost, converged


def find_signs(
    board: Board,
    views: list[View],
    intrinsics: CameraIntrinsics,
    joint_map: JointMap,
    T_gripper_camera: np.ndarray,
    options: FitOptions,
) -> tuple[np.ndarray, float]:
    """Which way each joint turns with growing ticks: the sign combination that fits best.

    Returns the signs and how much worse the runner-up fits (cost ratio; near 1 = not decided).
    Flipping a sign leaves the zero tick where it is, so every combination starts equally well off.
    """
    quick = replace(options, latent=False, max_iterations=12)
    costs = []
    for flips in itertools.product([1.0, -1.0], repeat=5):
        candidate = JointMap(joint_map.zero_ticks, joint_map.signs * np.array(flips))
        try:
            board_pose = initial_board_pose(board, views, intrinsics, candidate, T_gripper_camera)
            cost = fit(
                board, views, intrinsics, candidate, T_gripper_camera, board_pose, quick
            ).cost
        except (ValueError, np.linalg.LinAlgError):
            cost = np.inf
        costs.append((cost, flips))
    costs.sort(key=lambda c: c[0])
    return joint_map.signs * np.array(costs[0][1]), float(costs[1][0] / max(costs[0][0], 1e-12))


def sheet_yaw(T_base_board: np.ndarray) -> float:
    """How far the sheet's "away from the robot" axis is turned from the base's x axis, radians,
    anticlockwise seen from above."""
    away = -T_base_board[:3, 1]
    return float(np.arctan2(away[1], away[0]))


def square_to_sheet(board: Board, found: Fit) -> Fit:
    """The same fit expressed in a base frame turned about the pan axis until the sheet lies square
    to it. Every prediction stays what it was: the turn goes into the pan zero and the sheet pose."""
    yaw = sheet_yaw(found.T_base_board)
    axis = model().fixed[0][:3, 3]  # a point on the pan axis; the axis itself is vertical
    c, s = np.cos(-yaw), np.sin(-yaw)
    turn = np.eye(4)
    turn[:2, :2] = [[c, -s], [s, c]]
    turn[:2, 3] = axis[:2] - turn[:2, :2] @ axis[:2]
    # The pan joint turns clockwise seen from above (its axis points down), so a base frame turned
    # anticlockwise by yaw reads every pan angle larger by yaw.
    return replace(
        found,
        zero_offsets=found.zero_offsets + np.array([yaw, 0, 0, 0, 0]),
        T_base_board=turn @ found.T_base_board,
    )


# ---- measuring a calibration against the camera


def gripper_from_camera(
    board: Board,
    views: list[View],
    intrinsics: CameraIntrinsics,
    T_base_board: np.ndarray,
    T_gripper_camera: np.ndarray,
) -> list[np.ndarray | None]:
    """T_base_gripper as each image alone says it is, given where the sheet and the camera are."""
    T_camera_gripper = invert(T_gripper_camera)
    out = []
    for view in views:
        found = board_in_camera(board, view.detection, intrinsics)
        out.append(None if found is None else T_base_board @ invert(found[0]) @ T_camera_gripper)
    return out


def pose_errors(
    predicted: np.ndarray, measured: list[np.ndarray | None]
) -> tuple[np.ndarray, np.ndarray]:
    """Tool-point distance (mm) and rotation (deg) between predicted and measured gripper poses.
    NaN where there is no measurement."""
    tcp = model().T_gripper_tcp
    distance, angle = np.full(len(measured), np.nan), np.full(len(measured), np.nan)
    for i, (a, b) in enumerate(zip(predicted, measured)):
        if b is not None:
            distance[i] = np.linalg.norm((a @ tcp)[:3, 3] - (b @ tcp)[:3, 3]) * 1e3
            angle[i] = rotation_angle_deg(a[:3, :3].T @ b[:3, :3])
    return distance, angle


def summary(values) -> dict:
    values = np.asarray(values, float)
    values = values[np.isfinite(values)]
    if len(values) == 0:
        return {"n": 0}
    return {
        "n": len(values),
        "mean": float(values.mean()),
        "median": float(np.median(values)),
        "p95": float(np.percentile(values, 95)),
        "max": float(values.max()),
    }


# ---- the whole thing


@dataclass
class Solution:
    kinematics: Kinematics  # the fitted arm
    reference: Kinematics  # the arm as it was assumed before
    T_base_board: np.ndarray
    zero_offsets_deg: np.ndarray  # (5,) fitted minus reference, as model-angle corrections
    zero_std_deg: np.ndarray  # (5,) from the bootstrap; NaN when not run
    zero_formal_std_deg: np.ndarray  # (5,) from the fit's own curvature (see Fit.zero_std)
    zero_interval_deg: np.ndarray  # (5, 2) 2.5 % and 97.5 %
    latent_deg: np.ndarray  # (n, 5) per-view joint deviations
    signs: np.ndarray
    sign_margin: float  # how much worse the next-best sign combination fits; NaN when not searched
    reprojection_rms_px: float
    intrinsics_rms_px: float
    intrinsics_views: int
    intrinsics_fitted: bool
    used: list[int]  # indices of the views that entered the fit
    metrics: dict = field(default_factory=dict)
    # The target with its two pages as the pictures show them to lie: what T_base_board, and
    # everything measured against the target afterwards, goes with.
    board: Board | None = None
    page_std: np.ndarray = field(default_factory=lambda: np.zeros(3))  # of board.page_offset
    page_views: int = 0  # pictures that showed enough of both pages to measure it (0: not measured)


def solve(
    board: Board,
    views: list[View],
    size: tuple[int, int],
    reference: Kinematics,
    options: FitOptions | None = None,
    intrinsics: CameraIntrinsics | None = None,
    lens: str = "k2",
    search_signs: bool = False,
    bootstrap: int = 100,
    folds: int = 5,
    seed: int = 0,
    pan_from_board: bool = False,
    prior: Prior | bool = True,
    initial: Kinematics | None = None,
) -> Solution:
    """Calibrate from views. `reference` is the arm as assumed before these views: what the result
    is compared with, what the prior is centred on (prior=True; False for none) and, unless
    `initial` gives a better guess (an earlier fit of some of the views), where the search starts.
    With `intrinsics` given, the camera's own calibration is taken as known instead of being
    estimated from these images.

    pan_from_board: the data cannot tell a wrong pan zero from a turned sheet. Normally the pan zero
    is kept; with this, the sheet is trusted to lie square to the robot instead, and the pan zero is
    set so that the sheet's long axis is the robot's forward direction."""
    options = options or FitOptions()
    rng = np.random.default_rng(seed)
    used = [
        i
        for i, v in enumerate(views)
        if len(view_points(board, v.detection, options.use_markers)[0]) >= options.min_points
    ]
    if len(used) < 6:
        raise ValueError(
            f"only {len(used)} usable views: the target must be seen from at least 6 poses"
        )
    kept = [views[i] for i in used]

    fitted_intrinsics, intrinsics_rms, intrinsics_views = intrinsics is None, float("nan"), 0
    if intrinsics is None:
        intrinsics, intrinsics_rms, intrinsics_views = calibrate_intrinsics(
            board, kept, size, lens, start=reference.intrinsics
        )
    joint_map, T_gripper_camera = reference.joint_map, reference.T_gripper_camera

    sign_margin = float("nan")
    if search_signs:
        signs, sign_margin = find_signs(
            board, kept, intrinsics, joint_map, T_gripper_camera, options
        )
        joint_map = JointMap(joint_map.zero_ticks, signs)

    if prior is True:
        prior = Prior(joint_map, T_gripper_camera)
    prior = prior or None

    def run(subset: list[View], start: Fit | None = None, board_pose=None, camera_pose=None) -> Fit:
        camera_pose = T_gripper_camera if camera_pose is None else camera_pose
        guess = None
        if start is None and initial is not None:
            # Angle offsets that turn the reference's zeros into the initial guess's.
            offsets = initial.joint_map.angles(np.zeros(5)) - joint_map.angles(np.zeros(5))
            guess = Fit(
                offsets, np.zeros(5), np.eye(4), np.eye(4), np.zeros((0, 5)), 0, 0, 0, False
            )
            camera_pose = initial.T_gripper_camera
            board_pose = initial_board_pose(
                board, subset, intrinsics, initial.joint_map, camera_pose
            )
        if board_pose is None:
            board_pose = initial_board_pose(board, subset, intrinsics, joint_map, camera_pose)
        if (
            start is None and options.latent
        ):  # first without the per-view deviations: a robust start
            start = fit(
                board,
                subset,
                intrinsics,
                joint_map,
                camera_pose,
                board_pose,
                replace(options, latent=False),
                guess,
                prior,
            )
            board_pose, camera_pose = start.T_base_board, start.T_gripper_camera
            start = replace(start, latent=np.zeros((0, 5)))
        return fit(
            board, subset, intrinsics, joint_map, camera_pose, board_pose, options, start, prior
        )

    page_std, page_views = np.zeros(3), 0
    if board.two_pages and options.fit_pages:
        # From here on the target is the one the pictures show: its FAR page where they have it.
        step, page_std, page_views = fit_page_offset(
            board, [v.detection for v in kept], intrinsics, options
        )
        board = board.moved(step)
        if fitted_intrinsics and page_views:
            intrinsics, intrinsics_rms, intrinsics_views = calibrate_intrinsics(
                board, kept, size, lens, start=reference.intrinsics, pages_apart=False
            )

    full = run(kept)
    if pan_from_board:
        full = square_to_sheet(board, full)
    fitted_map = joint_map.shifted(-np.degrees(full.zero_offsets) * joint_map.signs)

    # Bootstrap over views: refit on resampled sets of poses, continuing from the full solution.
    draws = []
    for _ in range(bootstrap):
        pick = rng.integers(len(kept), size=len(kept))
        again = run(
            [kept[i] for i in pick],
            start=replace(full, latent=full.latent[pick]),
            board_pose=full.T_base_board,
            camera_pose=full.T_gripper_camera,
        )
        if pan_from_board:
            again = square_to_sheet(board, again)
        draws.append(np.degrees(again.zero_offsets))
    if draws:
        draws = np.array(draws)
        std, interval = draws.std(axis=0, ddof=1), np.percentile(draws, [2.5, 97.5], axis=0).T
    else:
        std, interval = np.full(5, np.nan), np.full((5, 2), np.nan)

    kinematics = Kinematics(
        joint_map=fitted_map,
        T_gripper_camera=full.T_gripper_camera,
        intrinsics=intrinsics,
        homing_offsets=reference.homing_offsets,
        calibrated=True,
    )
    solution = Solution(
        kinematics=kinematics,
        reference=reference,
        T_base_board=full.T_base_board,
        zero_offsets_deg=np.degrees(full.zero_offsets),
        zero_std_deg=std,
        zero_formal_std_deg=np.degrees(full.zero_std),
        zero_interval_deg=interval,
        latent_deg=np.degrees(full.latent),
        signs=joint_map.signs.copy(),
        sign_margin=sign_margin,
        reprojection_rms_px=full.reprojection_rms_px,
        intrinsics_rms_px=intrinsics_rms,
        intrinsics_views=intrinsics_views,
        intrinsics_fitted=fitted_intrinsics,
        used=used,
        board=board,
        page_std=page_std,
        page_views=page_views,
    )
    solution.metrics = measure(board, kept, solution, full, run, folds, rng)
    return solution


def measure(board, views, solution: Solution, full: Fit, run, folds: int, rng) -> dict:
    """How far the gripper is from where each calibration says it is."""
    fitted, reference = solution.kinematics, solution.reference
    ticks = np.array([v.ticks for v in views], float)
    measured = gripper_from_camera(
        board, views, fitted.intrinsics, full.T_base_board, full.T_gripper_camera
    )
    metrics: dict = {"view_rms_px": np.nan_to_num(full.view_rms_px).round(3).tolist()}

    # The assumed arm against the camera, and against the fitted arm (the systematic part).
    reference_map = JointMap(reference.joint_map.zero_ticks, solution.signs)
    before = fk(reference_map.angles(ticks))
    after = fk(fitted.joint_map.angles(ticks))
    distance, angle = pose_errors(before, measured)
    metrics["reference_vs_camera"] = {"tcp_mm": summary(distance), "rotation_deg": summary(angle)}
    distance, angle = pose_errors(after, measured)
    metrics["fitted_vs_camera_in_sample"] = {
        "tcp_mm": summary(distance),
        "rotation_deg": summary(angle),
    }
    distance, angle = pose_errors(before, list(after))
    metrics["reference_vs_fitted"] = {"tcp_mm": summary(distance), "rotation_deg": summary(angle)}

    # The fitted arm on poses it was not fitted to.
    if folds >= 2 and len(views) >= 2 * folds:
        order = rng.permutation(len(views))
        distances, angles = np.full(len(views), np.nan), np.full(len(views), np.nan)
        for fold in range(folds):
            test = order[fold::folds]
            train = np.setdiff1d(order, test)
            part = run(
                [views[i] for i in train],
                start=replace(full, latent=full.latent[train]),
                board_pose=full.T_base_board,
                camera_pose=full.T_gripper_camera,
            )
            held = [views[i] for i in test]
            seen = gripper_from_camera(
                board, held, fitted.intrinsics, part.T_base_board, part.T_gripper_camera
            )
            predicted = fk(reference_map.angles(ticks[test]) + part.zero_offsets)
            distances[test], angles[test] = pose_errors(predicted, seen)
        metrics["fitted_vs_camera_held_out"] = {
            "tcp_mm": summary(distances),
            "rotation_deg": summary(angles),
        }

    metrics["latent_rms_deg"] = dict(
        zip(ARM_JOINTS, np.sqrt((solution.latent_deg**2).mean(axis=0)).round(4).tolist())
    )

    # Servo droop: where the arm was told to go against where it went.
    goals = [v.goal for v in views]
    if all(g is not None for g in goals):
        goals = np.array(goals, float)
        told = fk(fitted.joint_map.angles(goals))
        distance, angle = pose_errors(told, list(after))
        lag = np.abs(goals - ticks) * 360 / 4096
        metrics["droop"] = {
            "tcp_mm": summary(distance),
            "rotation_deg": summary(angle),
            "joint_deg_mean": dict(zip(ARM_JOINTS, lag.mean(axis=0).round(3).tolist())),
            "joint_deg_max": dict(zip(ARM_JOINTS, lag.max(axis=0).round(3).tolist())),
        }
        # Repeatability: the same goal reached more than once.
        groups: dict[tuple, list[int]] = {}
        for i, goal in enumerate(goals):
            groups.setdefault(tuple(np.round(goal).astype(int)), []).append(i)
        spreads = []
        for members in groups.values():
            positions = np.array(
                [
                    (measured[i] @ model().T_gripper_tcp)[:3, 3]
                    for i in members
                    if measured[i] is not None
                ]
            )
            if len(positions) >= 2:
                spreads += list(np.linalg.norm(positions - positions.mean(axis=0), axis=1) * 1e3)
        if spreads:
            metrics["repeatability"] = {
                "tcp_mm": summary(spreads),
                "revisited_poses": sum(len(m) >= 2 for m in groups.values()),
            }
    return metrics
