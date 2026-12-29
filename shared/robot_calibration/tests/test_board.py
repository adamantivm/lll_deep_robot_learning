import json
import re

import cv2
import numpy as np
import pytest
from _board import (
    BASE_OUTLINE_MM,
    BASE_RUNNERS_MM,
    BOARD_ORIGIN_ON_PAGE_MM,
    DEFAULT_SPEC_NAME,
    LETTER_MM,
    PLATE_FRONT_MM,
    RUNNER_FRONT_MM,
    SPACER_GAP_MM,
    SPACER_TOP_ON_PAGE_MM,
    TAB_HALF_WIDTH_MM,
    Board,
    BoardSpec,
    Detector,
    load_spec,
    page_image,
    render,
    save_sheet,
    spacer_cut_mm,
    spacer_length_mm,
)
from _session import DEFAULT_BOARD


@pytest.fixture(scope="module")
def board():
    return Board()


def test_default_board_layout(board):
    assert board.corner_points.shape == (24, 3)
    assert board.marker_points.shape == (17, 4, 3)
    assert all(len(markers) == 2 for markers in board.corner_markers)
    # x right, y down, corners numbered row by row from the top-left
    assert np.allclose(board.corner_points[0], [0.035, 0.035, 0])
    assert np.allclose(board.corner_points[-1], [0.140, 0.210, 0])


@pytest.mark.parametrize("px_per_mm", [3, 4, 6])
def test_detected_corners_are_pixel_centres(board, px_per_mm):
    """The detector wrapper must return pixel-centre coordinates, for corners and for markers."""
    margin = 12.0
    detection = Detector(board).detect(render(board, px_per_mm, margin))
    assert len(detection) == 24 and len(detection.marker_ids) == 17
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
    assert len(detection) == 24
    truth = (board.corner_points[detection.ids, :2] * 1e3 + margin) * px_per_mm - 0.5
    # the warp maps pixel centres, so shift to and from pixel-corner coordinates around it
    expected = (
        cv2.perspectiveTransform((truth + 0.5).reshape(-1, 1, 2), H.astype(float)).reshape(-1, 2)
        - 0.5
    )
    assert np.abs(detection.corners - expected).max() < 0.25


def test_printed_sheet_matches_the_board(board, tmp_path):
    """The page drawing (the same one the PDF holds) has every corner where the board says."""
    dpi = 150
    detection = Detector(board).detect(page_image(board, dpi))
    assert len(detection) == 24
    expected = (
        board.corner_points[detection.ids, :2] * 1e3 + BOARD_ORIGIN_ON_PAGE_MM
    ) * dpi / 25.4 - 0.5
    assert np.abs(detection.corners - expected).max() < 0.2

    pdf, description = save_sheet(board, tmp_path)
    data = pdf.read_bytes()
    assert re.search(rb"/MediaBox\s*\[\s*0\s+0\s+612\s+792\s*\]", data), "not US-letter"
    assert len(re.findall(rb"/Type\s*/Page\b", data)) == 2, "the target, then the spacer"
    assert b"/Subtype /Image" not in data, "the sheet must stay vector"
    assert load_spec(description) == board.spec


def test_tracked_sheet_is_the_default_board():
    """Everybody prints fiducial/*.pdf: it has to be the board the tools assume."""
    assert DEFAULT_BOARD.name == f"{DEFAULT_SPEC_NAME}.json"
    assert load_spec(DEFAULT_BOARD) == BoardSpec()
    layout = json.loads(DEFAULT_BOARD.read_text())["layout"]
    assert np.allclose(layout["hover_targets_board_mm"], Board().hover_targets[:, :2] * 1e3)
    assert DEFAULT_BOARD.with_suffix(".pdf").is_file()
    assert layout["spacer"]["length_mm"] == round(spacer_length_mm(BoardSpec()), 3)
    pages = re.findall(rb"/Type\s*/Page\b", DEFAULT_BOARD.with_suffix(".pdf").read_bytes())
    assert len(pages) == 2, "the tracked PDF has no spacer page"


def test_spacer_puts_the_sheet_where_the_planner_expects_it(board):
    """Taped to the ruler and pushed against the runners, the spacer leaves the default gap
    between the base and the sheet's paper edge, with the sheet centred and square."""
    from _planner import BASE_FRONT_X, describe_sheet, sheet_pose

    assert abs(PLATE_FRONT_MM - BASE_FRONT_X * 1e3) < 1e-9
    spec = board.spec
    # Along the robot's x axis, from the base frame's origin: the runner ends, the spacer, then
    # the 3 mm of ruler between the spacer's far edge and the board.
    board_edge_x = RUNNER_FRONT_MM + spacer_length_mm(spec) + 3.0
    paper_edge_x = board_edge_x - (LETTER_MM[1] - BOARD_ORIGIN_ON_PAGE_MM[1] - spec.height_mm)
    assert abs(paper_edge_x - PLATE_FRONT_MM - SPACER_GAP_MM) < 1e-9
    found = describe_sheet(board, sheet_pose(board, SPACER_GAP_MM * 1e-3))
    assert abs(found["gap_mm"] - 50.0) < 1e-6 and abs(found["lateral_mm"]) < 1e-9
    # the board's robot-side edge, in the base frame, is where the spacer puts it
    T = sheet_pose(board, SPACER_GAP_MM * 1e-3)
    near = T @ np.array([spec.width_mm / 2e3, spec.height_mm / 1e3, 0, 1.0])
    assert np.allclose(near[:3], [board_edge_x * 1e-3, 0, 0], atol=1e-9)


def test_spacer_fits_the_base_and_the_page(board):
    cut = spacer_cut_mm(board.spec)
    edge = SPACER_TOP_ON_PAGE_MM + spacer_length_mm(board.spec)
    assert np.allclose(cut[[0, -1]], [[0, edge], [LETTER_MM[0], edge]])
    assert np.allclose(cut[:, 0] + cut[::-1, 0], LETTER_MM[0]), "symmetric about the centre mark"
    assert cut[:, 1].max() < LETTER_MM[1] - 10 and SPACER_TOP_ON_PAGE_MM > 10, "printable"
    # The tab passes between the innermost runners with a little play, and nothing else that
    # touches the table is in the strip's way before the four front runners are.
    inner = min(y - width / 2 for y, _rear, _front, width in BASE_RUNNERS_MM)
    assert 0.2 < inner - TAB_HALF_WIDTH_MM < 0.6
    stops = [y for y, _rear, front, _width in BASE_RUNNERS_MM if front == RUNNER_FRONT_MM]
    assert len(stops) == 2 and max(f for _y, _r, f, _w in BASE_RUNNERS_MM) == RUNNER_FRONT_MM
    assert max(x for x, _y in BASE_OUTLINE_MM) == PLATE_FRONT_MM
    # the drawing of the base (all of it cut away) is on the page
    assert edge + RUNNER_FRONT_MM - min(x for x, _y in BASE_OUTLINE_MM) < LETTER_MM[1] - 10


def test_measured_print_scale_moves_the_points():
    spec = BoardSpec(measured_width_mm=175.0 * 1.004, measured_height_mm=245.0 * 0.998)
    scaled, nominal = Board(spec), Board()
    assert np.allclose(scaled.corner_points[:, 0], nominal.corner_points[:, 0] * 1.004)
    assert np.allclose(scaled.corner_points[:, 1], nominal.corner_points[:, 1] * 0.998)
    assert np.allclose(scaled.marker_points[..., 1], nominal.marker_points[..., 1] * 0.998)


def test_odd_by_odd_board_is_immune_to_the_legacy_pattern(board):
    """OpenCV changed the pattern of boards with an even number of rows; ours must not depend on it."""
    legacy = cv2.aruco.CharucoBoard((5, 7), 0.035, 0.026, board.cv_dictionary)
    legacy.setLegacyPattern(True)
    assert np.array_equal(
        legacy.generateImage((500, 700)), board.cv_board.generateImage((500, 700))
    )
