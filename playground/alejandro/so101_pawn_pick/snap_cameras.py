"""Save one full-resolution frame from every camera into ./snapshots/.

Handy to see which camera index is which, and how the board looks to them.

    python snap_cameras.py

On macOS, run it from a terminal app you have allowed to use the camera
(System Settings > Privacy & Security > Camera).
"""
import os
import sys
import time

import cv2

if sys.platform == "darwin":
    BACKEND = cv2.CAP_AVFOUNDATION
elif sys.platform.startswith("linux"):
    BACKEND = cv2.CAP_V4L2
else:
    BACKEND = cv2.CAP_ANY

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "snapshots")
os.makedirs(OUT, exist_ok=True)

saved = 0
for index in range(8):
    cap = cv2.VideoCapture(index, BACKEND)
    if not cap.isOpened():
        continue
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
    frame, start = None, time.time()
    while time.time() - start < 3:  # give auto exposure time to settle
        ok, image = cap.read()
        if ok:
            frame = image
    cap.release()
    if frame is None:
        print(f"camera {index}: opened but sent no frames")
        continue
    path = os.path.join(OUT, f"cam{index}.jpg")
    cv2.imwrite(path, frame)
    saved += 1
    print(f"camera {index}: {frame.shape[1]}x{frame.shape[0]} -> {path}")

if not saved:
    if sys.platform == "darwin":
        sys.exit("No camera could be opened. In System Settings > Privacy & Security > "
                 "Camera, allow the terminal app you ran this from, then try again.")
    sys.exit("No camera could be opened. Check that the cameras show up as /dev/video* "
             "and that your user may open them (usually: be in the 'video' group).")
