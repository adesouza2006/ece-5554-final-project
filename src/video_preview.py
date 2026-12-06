"""Record annotated frames to disk, then play them without running inference."""

from math import isfinite
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

import cv2


class PreviewRecording:
    def __init__(self, fps):
        self.fps = fps if isfinite(fps) and fps > 0 else 30.0
        self.writer = None

    def __enter__(self):
        self.directory = TemporaryDirectory(prefix="basketball-preview-")
        self.path = Path(self.directory.name) / "preview.mp4"
        print("Processing video. The preview will open when processing finishes.", flush=True)
        return self

    def __exit__(self, *exc):
        try:
            if self.writer is not None:
                self.writer.release()
        finally:
            self.directory.cleanup()

    def add_frame(self, frame):
        height, width = frame.shape[:2]
        if height % 2 or width % 2:
            frame = cv2.copyMakeBorder(frame, 0, height % 2, 0, width % 2, cv2.BORDER_CONSTANT)
        if self.writer is None:
            height, width = frame.shape[:2]
            self.writer = cv2.VideoWriter(
                str(self.path), cv2.VideoWriter_fourcc(*"mp4v"), self.fps, (width, height)
            )
            if not self.writer.isOpened():
                raise RuntimeError("Could not create the temporary preview video.")
        self.writer.write(frame)

    def play(self, window_name, *, step=False):
        """Play the recording and return True if the user presses Q."""
        if self.writer is None:
            return False
        self.writer.release()
        self.writer = None
        capture = cv2.VideoCapture(str(self.path))
        try:
            if not capture.isOpened():
                raise RuntimeError("Could not open the temporary preview video.")
            cv2.namedWindow(window_name)
            deadline = monotonic()
            while True:
                ok, frame = capture.read()
                if not ok:
                    return False
                cv2.imshow(window_name, frame)
                deadline += 1 / self.fps
                delay = 0 if step else max(1, round(1000 * (deadline - monotonic())))
                if cv2.waitKey(delay) & 0xFF in (ord("q"), ord("Q")):
                    return True
        finally:
            capture.release()
            cv2.destroyAllWindows()
