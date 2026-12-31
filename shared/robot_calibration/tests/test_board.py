import json
import re

import cv2
import numpy as np
import pytest
from _board import (
    BASE_OUTLINE_MM,
    BASE_RUNNERS_MM,
    CONTENT_MM,
    DEFAULT_SPEC_NAME,
    FAR_TOP_MM,
    MARK_MM,
    NEAR_TOP_MM,
    PAGES,
    PAPERS_MM,
    PLATE_FRONT_MM,
    RUNNER_FRONT_MM,
    TAB_HALF_WIDTH_MM,
    TAB_LENGTH_MM,
    Board,
    BoardSpec,
    Detector,
    layout_json,
    load_spec,
    mark_strokes_mm,
    move_points,
    page_image,
    page_origin_mm,
    render,
    save_sheet,
    tab_cut_mm,
)
from _session import DEFAULT_BOARD


@pytest.fixture(scope="module")
def board():
    return Board()


def test_default_board_layout(board):
    assert board.two_pages
    assert board.corner_points.shape == (36, 3) and board.corner_far.sum() == 24
    assert board.marker_points.shape == (27, 4, 3) and board.marker_far.sum() == 17
    assert np.array_equal(board.marker_ids, np.arange(27)), "the NEAR page's ids follow the FAR's"
    assert all(len(markers) == 2 for markers in board.corner_markers)
    for corner, markers in enumerate(board.corner_markers):
        assert np.all(board.marker_far[markers] == board.corner_far[corner]), "own page's markers"
    # x right, y down (towards the robot), corners numbered row by row from the top-left, FAR first
    assert np.allclose(board.corner_points[0], [0.035, 0.035, 0])
    assert np.allclose(board.corner_points[23], [0.210, 0.140, 0])
    assert np.allclose(board.corner_points[24], [0.035, 0.195 + 0.035, 0])
    assert np.allclose(board.corner_points[-1], [0.210, 0.195 + 0.070, 0])
    assert board.size_mm == (245.0, 300.0) and board.robot_edge_mm == 315.0


def test_version_1_sessions_still_have_their_board():
    """A session recorded with the one-page portrait target describes it like this."""
    old = Board(
        BoardSpec.from_json(
            {
                "squares_x": 5,
                "squares_y": 7,
                "square_mm": 35.0,
                "marker_mm": 26.0,
                "dictionary": "DICT_4X4_50",
                "version": 1,
                "measured_width_mm": 175.2,
                "measured_height_mm": None,
            }
        )
    )
    assert not old.two_pages and old.corner_points.shape == (24, 3)
    assert np.allclose(old.corner_points[-1], [0.140 * 175.2 / 175, 0.210, 0])
    assert old.size_mm == (175.0, 245.0)
    assert len(Detector(old).detect(render(old, 3))) == 24
    with pytest.raises(ValueError):
        Board(old.spec, (0.001, 0, 0))


def test_page_offset_moves_the_far_page_only(board):
    step = (0.002, -0.001, np.radians(0.5))
    moved = board.moved(step)
    near = ~board.corner_far
    assert np.array_equal(moved.corner_points[near], board.corner_points[near])
    assert np.array_equal(moved.marker_points[~board.marker_far], board.marker_points[17:])
    expected = move_points(board.corner_points[:24], board.pivot, step)
    assert np.allclose(moved.corner_points[:24], expected, atol=1e-12)
    assert np.allclose(board.pivot, [0.1225, 0.185]), "the middle of the joint line"
    # the pivot only shifts; a point 100 mm from it swings 0.87 mm
    at_pivot = move_points(np.r_[board.pivot, 0.0], board.pivot, step)
    assert np.allclose(at_pivot[:2] - board.pivot, step[:2])
    # two moves in a row are one move
    again = moved.moved((-0.0005, 0.0003, np.radians(-0.2)))
    twice = move_points(expected, board.pivot, (-0.0005, 0.0003, np.radians(-0.2)))
    assert np.allclose(again.corner_points[:24], twice, atol=1e-12)


@pytest.mark.parametrize("px_per_mm", [3, 4, 6])
def test_detected_corners_are_pixel_centres(board, px_per_mm):
    """The detector wrapper must return pixel-centre coordinates, for corners and for markers."""
    margin = 12.0
    detection = Detector(board).detect(render(board, px_per_mm, margin))
    assert len(detection) == 36 and len(detection.marker_ids) == 27
    expected = (board.corner_points[detection.ids, :2] * 1e3 + margin) * px_per_mm - 0.5
    assert np.abs(detection.corners - expected).max() < 0.05
    rows = [list(board.marker_ids).index(i) for i in detection.marker_ids]
    expected = (board.marker_points[rows, :, :2] * 1e3 + margin) * px_per_mm - 0.5
    assert np.abs(detection.marker_corners - expected).max() < 0.3


def test_detection_survives_perspective_blur_and_noise(board):
    px_per_mm, margin = 4, 12.0
    image = render(board, px_per_mm, margin)
    h, w = image.shape
    source = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    target = np.float32([[40, 30], [w - 90, 10], [w - 20, h - 40], [10, h - 80]])
    H = cv2.getPerspectiveTransform(source, target)
    warped = cv2.warpPerspective(image, H, (w, h), flags=cv2.INTER_LINEAR, borderValue=255)
    warped = cv2.GaussianBlur(warped, (0, 0), 0.8)
    noisy = warped.astype(float) * 0.7 + 40 + np.random.default_rng(0).normal(0, 3, warped.shape)
    detection = Detector(board).detect(np.clip(noisy, 0, 255).astype(np.uint8))
    assert len(detection) == 36
    truth = (board.corner_points[detection.ids, :2] * 1e3 + margin) * px_per_mm - 0.5
    # the warp maps pixel centres, so shift to and from pixel-corner coordinates around it
    expected = (
        cv2.perspectiveTransform((truth + 0.5).reshape(-1, 1, 2), H.astype(float)).reshape(-1, 2)
        - 0.5
    )
    assert np.abs(detection.corners - expected).max() < 0.25


@pytest.mark.parametrize("paper", list(PAPERS_MM))
def test_printed_pages_match_the_board(board, paper):
    """The page drawings (the same ones the PDFs hold) have every corner where the board says,
    and each page shows its own pattern only."""
    dpi = 150
    detector = Detector(board)
    for page in PAGES:
        detection = detector.detect(page_image(board, dpi, page, paper))
        assert np.array_equal(detection.ids, np.flatnonzero(board.corner_far == (page == "far")))
        expected = (
            board.corner_points[detection.ids, :2] * 1e3 + page_origin_mm(board, page, paper)
        ) * dpi / 25.4 - 0.5
        assert np.abs(detection.corners - expected).max() < 0.3


def test_pattern_is_the_same_on_every_paper(board):
    """Letter and A4 differ in their margins only: everything sits at the same place from the
    middle of the page, inside the box that both papers hold, clear of what printers leave blank."""
    assert all(w >= CONTENT_MM[0] and h >= CONTENT_MM[1] for w, h in PAPERS_MM.values())
    middles = {
        (page, paper): np.array(page_origin_mm(board, page, paper)) - np.array(PAPERS_MM[paper]) / 2
        for page in PAGES
        for paper in PAPERS_MM
    }
    for page in PAGES:
        assert np.allclose(middles[page, "letter"], middles[page, "a4"])
    spec, blank = board.spec, 12.0
    for paper, (width, height) in PAPERS_MM.items():
        x, y = page_origin_mm(board, "far", paper)
        assert x > blank and x + spec.width_mm < width - blank
        assert y > 10.9 and y + board.joint_mm < height - blank, "pattern and marks of page 1"
        x, y = page_origin_mm(board, "near", paper)
        assert y + board.joint_mm > blank, "the line to cut along"
        assert y + board.robot_edge_mm + TAB_LENGTH_MM < height - blank, "the tab"
    assert FAR_TOP_MM > 10 and NEAR_TOP_MM > 12


def test_pdfs_and_description(board, tmp_path):
    pdfs, description = save_sheet(board, tmp_path)
    assert set(pdfs) == {"letter", "a4"}
    boxes = {"letter": rb"792 612", "a4": rb"841\.8\d* 595\.2\d*"}
    for paper, pdf in pdfs.items():
        data = pdf.read_bytes()
        assert re.search(rb"/MediaBox\s*\[\s*0\s+0\s+" + boxes[paper] + rb"\s*\]", data), paper
        assert len(re.findall(rb"/Type\s*/Page\b", data)) == 2, "FAR, then NEAR"
        assert b"/Subtype /Image" not in data, "the pages must stay vector"
    assert load_spec(description) == board.spec


def test_tracked_target_is_the_default_board():
    """Everybody prints fiducial/*.pdf: it has to be the target the tools assume."""
    assert DEFAULT_BOARD.name == f"{DEFAULT_SPEC_NAME}.json" == f"{BoardSpec().name}.json"
    assert load_spec(DEFAULT_BOARD) == BoardSpec()
    tracked = json.loads(DEFAULT_BOARD.read_text())["layout"]
    assert tracked == json.loads(json.dumps(layout_json(Board())))
    for paper in PAPERS_MM:
        pdf = DEFAULT_BOARD.with_name(f"{DEFAULT_SPEC_NAME}_{paper}.pdf")
        assert len(re.findall(rb"/Type\s*/Page\b", pdf.read_bytes())) == 2, paper


def test_half_marks_meet_on_the_joint_line(board):
    """Page 1 holds the upper half of every X, page 2 the lower half; laid exactly, each stroke
    of one page runs on into a stroke of the other."""
    far, near = mark_strokes_mm(board, "far"), mark_strokes_mm(board, "near")
    assert len(far) == len(near) == 3
    for upper, lower in zip(far, near):
        assert np.allclose(upper[1], lower[1]) and upper[1][1] == board.joint_mm, "same point"
        assert np.allclose(upper[0] - upper[1], -(lower[2] - lower[1])), "one straight stroke"
        assert np.allclose(upper[2] - upper[1], -(lower[0] - lower[1])), "and the other"
        assert np.all(upper[[0, 2], 1] == board.joint_mm - MARK_MM)
    # the marks are spread over most of the width, between the patterns and clear of them
    points = np.array([stroke[1] for stroke in far])
    assert np.ptp(points[:, 0]) > 0.8 * board.spec.width_mm
    assert np.allclose(points[:, 0].mean(), board.spec.width_mm / 2)
    assert board.spec.height_mm < board.joint_mm - MARK_MM
    assert board.joint_mm + MARK_MM < board.page_origins_mm[1][1]


def test_cut_out_puts_the_target_where_the_planner_expects_it(board):
    """Page 2's edge against the runners, its tab between them: that is sheet_pose's default."""
    from _planner import BASE_FRONT_X, describe_sheet, sheet_pose

    assert abs(PLATE_FRONT_MM - BASE_FRONT_X * 1e3) < 1e-9
    T = sheet_pose(board)
    found = describe_sheet(board, T)
    assert abs(found["gap_mm"]) < 1e-9 and abs(found["lateral_mm"]) < 1e-9
    cut = tab_cut_mm(board)
    in_base = (np.c_[cut * 1e-3, np.zeros(len(cut)), np.ones(len(cut))] @ T.T)[:, :3] * 1e3
    assert np.allclose(in_base[[0, -1], 0], RUNNER_FRONT_MM), "the straight edge, at the runners"
    assert np.allclose(in_base[:, 1] + in_base[::-1, 1], 0), "symmetric about the centre line"
    # The tab passes between the innermost runners with a little play, and nothing else that
    # touches the table is in the edge's way before the four front runners are.
    assert np.isclose(np.abs(in_base[1:-1, 1]).max(), TAB_HALF_WIDTH_MM)
    assert np.isclose(in_base[:, 0].min(), RUNNER_FRONT_MM - TAB_LENGTH_MM)
    inner = min(y - width / 2 for y, _rear, _front, width in BASE_RUNNERS_MM)
    assert 0.2 < inner - TAB_HALF_WIDTH_MM < 0.6
    stops = [y for y, _rear, front, _width in BASE_RUNNERS_MM if front == RUNNER_FRONT_MM]
    assert len(stops) == 2 and max(f for _y, _r, f, _w in BASE_RUNNERS_MM) == RUNNER_FRONT_MM
    assert max(x for x, _y in BASE_OUTLINE_MM) == PLATE_FRONT_MM
    # the far pattern ends about where the one-page target's did (382 mm)
    assert RUNNER_FRONT_MM + board.robot_edge_mm < 385


def test_measured_print_scale_moves_the_points():
    spec = BoardSpec(measured_width_mm=245.0 * 1.004, measured_height_mm=175.0 * 0.998)
    scaled, nominal = Board(spec), Board()
    assert np.allclose(scaled.corner_points[:, 0], nominal.corner_points[:, 0] * 1.004)
    assert np.allclose(scaled.corner_points[:, 1], nominal.corner_points[:, 1] * 0.998)
    assert np.allclose(scaled.marker_points[..., 1], nominal.marker_points[..., 1] * 0.998)


def test_odd_by_odd_board_is_immune_to_the_legacy_pattern(board):
    """OpenCV changed the pattern of boards with an even number of rows; ours must not depend on it."""
    for cv_board in board.cv_boards:
        nx, ny = cv_board.getChessboardSize()
        ids = np.asarray(cv_board.getIds()).reshape(-1)
        legacy = cv2.aruco.CharucoBoard((nx, ny), 0.035, 0.026, board.cv_dictionary, ids)
        legacy.setLegacyPattern(True)
        size = (nx * 100, ny * 100)
        assert np.array_equal(legacy.generateImage(size), cv_board.generateImage(size))
