"""Write the printable calibration target (PDFs) and its description (JSON). Does not touch the robot.

    python shared/robot_calibration/make_fiducial.py

The target in shared/robot_calibration/fiducial/ is tracked so that everybody prints the same one;
run this again only to change it. There is one PDF for US-letter and one for A4 paper; the pattern
is the same size on both, only the margins differ. Print both pages at 100 % (actual size), then
measure the pattern of page 1 with a ruler: the tools ask for the measured size.

Page 1 (FAR) is left whole. Page 2 (NEAR) is cut along two printed lines: its far edge is laid on
page 1 so that the half marks on both pages make X's, its near edge is pushed against the robot's
base, with its tab under the base. That puts the target at a known place in front of the robot.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from _board import (
    PAGES,
    PAPERS_MM,
    RUNNER_FRONT_MM,
    Board,
    BoardSpec,
    Detector,
    page_image,
    page_origin_mm,
    save_sheet,
)

REPO_ROOT = HERE.parents[1]
PREVIEW = REPO_ROOT / "outputs" / "robot_calibration" / "fiducial"


def main() -> int:
    default = BoardSpec()
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--out", type=Path, default=HERE / "fiducial", help="folder for PDFs + JSON"
    )
    parser.add_argument(
        "--squares",
        type=int,
        nargs=3,
        metavar=("X", "FAR", "NEAR"),
        help="squares across, rows on page 1, rows on page 2",
    )
    parser.add_argument("--square-mm", type=float, default=default.square_mm)
    parser.add_argument("--marker-mm", type=float, default=default.marker_mm)
    args = parser.parse_args()
    across, far, near = args.squares or (
        default.squares_x,
        default.squares_y,
        default.near_squares_y,
    )
    spec = BoardSpec(across, far, args.square_mm, args.marker_mm, near_squares_y=near)
    try:
        board = Board(spec)
        pdfs, description = save_sheet(board, args.out)
    except ValueError as e:
        print(f"cannot make this target: {e}")
        return 1

    # Self-check on the same drawings the PDFs hold: every corner must be found where it belongs,
    # on every page of every paper.
    import cv2
    import numpy as np

    dpi = 150
    detector = Detector(board)
    PREVIEW.mkdir(parents=True, exist_ok=True)
    checks, failed = [], False
    for paper in PAPERS_MM:
        for page in PAGES:
            image = page_image(board, dpi, page, paper)
            cv2.imwrite(str(PREVIEW / f"{spec.name}_{paper}_{page}.png"), image)
            detection = detector.detect(image)
            on_page = board.corner_far == (page == "far")
            expected = (
                board.corner_points[detection.ids, :2] * 1e3 + page_origin_mm(board, page, paper)
            ) * dpi / 25.4 - 0.5
            worst = float(np.abs(detection.corners - expected).max()) if len(detection) else np.nan
            good = np.array_equal(detection.ids, np.flatnonzero(on_page)) and worst < 0.3
            failed |= not good
            checks.append(
                f"{paper} page {PAGES.index(page) + 1}: {len(detection)}/{on_page.sum()} corners, "
                f"worst {worst:.2f} px"
            )

    far_edge = RUNNER_FRONT_MM + board.robot_edge_mm
    print(
        f"target  : {spec.squares_x}x{spec.squares_y} squares on page 1 (FAR), {spec.squares_x}x{spec.near_squares_y} on page 2 (NEAR); squares {spec.square_mm:g} mm, markers {spec.marker_mm:g} mm, {spec.dictionary}"
    )
    print(
        f"size    : page 1's pattern {spec.width_mm:g} x {spec.height_mm:g} mm; laid out, the patterns reach from {far_edge - board.size_mm[1]:.0f} to {far_edge:.0f} mm in front of the base frame's origin"
    )
    for paper, pdf in pdfs.items():
        print(f"pdf     : {pdf}  ({paper}, {PAPERS_MM[paper][0]:g} x {PAPERS_MM[paper][1]:g} mm)")
    print(f"spec    : {description}")
    print(f"preview : {PREVIEW}/{spec.name}_<paper>_<page>.png")
    print(f"check   : at {dpi} dpi: " + "; ".join(checks))
    if failed:
        print("FAILED: a rendered page does not match the target's description")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
