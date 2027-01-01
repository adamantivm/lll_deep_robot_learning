"""Camera access for calibration: the setup's cameras, opened the way the recording tools open them."""

from __future__ import annotations

import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Self

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lego_box"))
from common import Config, camera_config


class Camera:
    """One camera of a setup. Frames come back as BGR, the way OpenCV wants them."""

    def __init__(self, cfg: Config, name: str, fourcc: str | None = None):
        from lerobot.cameras.opencv import OpenCVCamera

        self.name = name
        config = camera_config(cfg, name)
        if fourcc:  # e.g. YUYV: uncompressed frames, same resolution and so the same intrinsics
            config = replace(config, fourcc=fourcc)
        self.fourcc = config.fourcc
        self._camera = OpenCVCamera(config)

    def __enter__(self) -> Self:
        self._camera.connect()
        return self

    def __exit__(self, *exc) -> None:
        if self._camera.is_connected:
            self._camera.disconnect()

    def read(self) -> np.ndarray:
        """The next new frame (blocks until the camera delivers one)."""
        return cv2.cvtColor(self._camera.read(), cv2.COLOR_RGB2BGR)

    def measure_fps(self, seconds: float = 1.5) -> tuple[float, np.ndarray]:
        frame = self.read()
        start, count = time.perf_counter(), 0
        while time.perf_counter() - start < seconds:
            frame = self.read()
            count += 1
        return count / (time.perf_counter() - start), frame


def draw_detection(image: np.ndarray, detection) -> np.ndarray:
    """A copy of the image with the detected markers and chessboard corners drawn on it."""
    out = image.copy() if image.ndim == 3 else cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    for quad in detection.marker_corners:
        cv2.polylines(out, [np.round(quad).astype(np.int32)], True, (0, 200, 0), 1, cv2.LINE_AA)
    for corner_id, (x, y) in zip(detection.ids, detection.corners):
        cv2.circle(out, (round(x), round(y)), 3, (0, 0, 255), 1, cv2.LINE_AA)
        cv2.putText(
            out,
            str(corner_id),
            (int(x) + 4, int(y) - 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.3,
            (255, 0, 0),
            1,
        )
    return out


# ---- frames while the arm is being watched


class Frame:
    def __init__(self, number: int, image: np.ndarray, detection):
        self.number, self.image, self.detection = number, image, detection


class FrameStream:
    """A camera read in its own thread, every frame run through the detector, so that the loop
    watching the arm never waits for a camera."""

    def __init__(self, camera: Camera, detector=None):
        import threading

        self.camera, self.detector = camera, detector
        self._lock = threading.Lock()
        self._latest: Frame | None = None
        self._running = False
        self._thread = threading.Thread(target=self._run, daemon=True)
        self.error: Exception | None = None

    def __enter__(self) -> Self:
        self.camera.__enter__()
        self._running = True
        self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self._running = False
        self._thread.join(timeout=3)
        self.camera.__exit__(*exc)

    def _run(self) -> None:
        number = 0
        while self._running:
            try:
                image = self.camera.read()
            except Exception as e:  # noqa: BLE001 (kept for whoever asks; the stream just ends)
                self.error = e
                return
            detection = self.detector.detect(image) if self.detector is not None else None
            number += 1
            with self._lock:
                self._latest = Frame(number, image, detection)

    def latest(self) -> Frame | None:
        with self._lock:
            return self._latest

    def wait_for_frame(self, timeout: float = 5.0) -> Frame:
        deadline = time.perf_counter() + timeout
        while time.perf_counter() < deadline:
            frame = self.latest()
            if frame is not None:
                return frame
            if self.error is not None:
                break
            time.sleep(0.02)
        raise TimeoutError(
            f"camera {self.camera.name} delivers no frames"
            + (f": {self.error}" if self.error else "")
        )


def largest_shift(a, b) -> float:
    """How far the target has moved between two detections, in pixels.

    Judged on the chessboard corners both share (their median shift: single corners jitter), or,
    when they share none, on the marker corners, which are located three times less precisely and
    count for a third. Zero when neither sees the target, infinite when only one does.
    """
    _, in_a, in_b = np.intersect1d(a.ids, b.ids, return_indices=True)
    if len(in_a) >= 3:
        return float(np.median(np.linalg.norm(a.corners[in_a] - b.corners[in_b], axis=1)))
    _, m_a, m_b = np.intersect1d(a.marker_ids, b.marker_ids, return_indices=True)
    if len(m_a):
        moved = np.linalg.norm(a.marker_corners[m_a] - b.marker_corners[m_b], axis=2)
        return float(np.median(moved)) / 3
    return 0.0 if len(a.marker_ids) == 0 and len(b.marker_ids) == 0 else float("inf")


def merge_detections(detections: list):
    """One detection from several of a scene that did not move: the per-point median of what
    most of them saw. Also returns how much the points scattered between frames (pixels)."""
    from _board import Detection

    need = max(1, int(np.ceil(0.8 * len(detections))))

    def merge(ids_of, points_of):
        seen: dict[int, list] = {}
        for d in detections:
            for point_id, point in zip(ids_of(d), points_of(d)):
                seen.setdefault(int(point_id), []).append(point)
        keep = sorted(i for i, points in seen.items() if len(points) >= need)
        merged = np.array([np.median(seen[i], axis=0) for i in keep])
        scatter = [np.abs(np.array(seen[i]) - np.median(seen[i], axis=0)).max() for i in keep]
        return np.array(keep, int), merged, scatter

    ids, corners, scatter = merge(lambda d: d.ids, lambda d: d.corners)
    marker_ids, marker_corners, marker_scatter = merge(
        lambda d: d.marker_ids, lambda d: d.marker_corners
    )
    spread = float(np.max(scatter + marker_scatter)) if scatter or marker_scatter else 0.0
    return Detection(
        ids, corners.reshape(-1, 2), marker_ids, marker_corners.reshape(-1, 4, 2)
    ), spread
