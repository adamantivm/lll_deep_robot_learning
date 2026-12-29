"""Write the printable calibration target (PDF) and its description (JSON). Does not touch the robot.

    python shared/robot_calibration/make_fiducial.py

The sheet in shared/robot_calibration/fiducial/ is tracked so that everybody prints the same one;
run this again only to change the board. Print it at 100 % (actual size) on US-letter paper, then
measure the board with a ruler: the tools ask for the measured size. Page 2 is a spacer to cut out:
it sets the sheet at a known distance in front of the robot's base, square to it and centred.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from _board import (
    BOARD_ORIGIN_ON_PAGE_MM,
    LETTER_MM,
    Board,
    BoardSpec,
    Detector,
    page_image,
    save_sheet,
    spacer_length_mm,
)

REPO_ROOT = HERE.parents[1]
PREVIEW = REPO_ROOT / "outputs" / "robot_calibration" / "fiducial"


def main() -> int:
    default = BoardSpec()
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=HERE / "fiducial", help="folder for PDF + JSON")
    parser.add_argument(
        "--squares", type=int, nargs=2, metavar=("X", "Y"), help="squares across, along"
    )
    parser.add_argument("--square-mm", type=float, default=default.square_mm)
    parser.add_argument("--marker-mm", type=float, default=default.marker_mm)
    args = parser.parse_args()
    squares = args.squares or (default.squares_x, default.squares_y)
    board = Board(BoardSpec(squares[0], squares[1], args.square_mm, args.marker_mm))
    spec = board.spec

    pdf, description = save_sheet(board, args.out)

    # Self-check on the same drawing the PDF holds: every corner must be found where it belongs.
    import cv2
    import numpy as np

    dpi = 150
    image = page_image(board, dpi)
    PREVIEW.mkdir(parents=True, exist_ok=True)
    preview = PREVIEW / f"{spec.name}.png"
    cv2.imwrite(str(preview), image)
    detection = Detector(board).detect(image)
    expected = (
        board.corner_points[detection.ids, :2] * 1e3 + BOARD_ORIGIN_ON_PAGE_MM
    ) * dpi / 25.4 - 0.5
    worst = float(np.abs(detection.corners - expected).max()) if len(detection) else float("nan")
    total = len(board.corner_points)

    margins = (
        BOARD_ORIGIN_ON_PAGE_MM[0],
        BOARD_ORIGIN_ON_PAGE_MM[1],
        LETTER_MM[1] - BOARD_ORIGIN_ON_PAGE_MM[1] - spec.height_mm,
    )
    print(
        f"board   : {spec.squares_x}x{spec.squares_y} squares of {spec.square_mm:g} mm, markers {spec.marker_mm:g} mm, {spec.dictionary}"
    )
    print(
        f"size    : {spec.width_mm:g} x {spec.height_mm:g} mm; margins side {margins[0]:g}, top {margins[1]:g}, bottom {margins[2]:g} mm"
    )
    print(
        f"spacer  : page 2, {spacer_length_mm(spec):.2f} mm from the sheet's ruler to the runners under the base"
    )
    print(f"pdf     : {pdf}")
    print(f"spec    : {description}")
    print(f"preview : {preview}")
    print(
        f"check   : {len(detection)}/{total} corners found in the rendered sheet, worst error {worst:.2f} px at {dpi} dpi"
    )
    if len(detection) != total or not worst < 0.3:
        print("FAILED: the rendered sheet does not match the board description")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
