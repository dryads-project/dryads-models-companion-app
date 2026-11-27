"""Writing annotated video that browsers can play."""

from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray


class H264Writer:
    """Writes BGR frames to an H.264 / yuv420p mp4.

    H.264 in mp4 is the one combination every browser plays. (MPEG-4 Part 2 is
    a valid mp4 that no browser can decode.) The file is opened on the first
    frame, whose size fixes the video size.
    """

    def __init__(self, path: Path, fps: float) -> None:
        self.path = path
        self._fps = max(1, round(fps))
        self._container: Any = None
        self._stream: Any = None
        self._width = 0
        self._height = 0
        self._last_pts = -1

    def add(self, frame_bgr: NDArray[np.uint8], position: int) -> None:
        """Append a frame shown at ``position`` frame-times from the start.

        Positions may skip (frames dropped upstream); timing by position keeps
        playback at real speed. They are forced to be strictly increasing.
        """
        import av

        if self._container is None:
            # faststart puts the index at the front so playback can begin
            # before the whole file has downloaded.
            self._container = av.open(str(self.path), "w", options={"movflags": "faststart"})
            self._stream = self._container.add_stream(
                "libx264", rate=self._fps, options={"preset": "veryfast", "crf": "23"}
            )
            # yuv420p (required for browser playback) needs even dimensions.
            self._width = frame_bgr.shape[1] & ~1
            self._height = frame_bgr.shape[0] & ~1
            self._stream.width = self._width
            self._stream.height = self._height
            self._stream.pix_fmt = "yuv420p"
            self._stream.time_base = Fraction(1, self._fps)
        cropped = np.ascontiguousarray(frame_bgr[: self._height, : self._width])
        frame = av.VideoFrame.from_ndarray(cropped, format="bgr24")
        self._last_pts = max(self._last_pts + 1, position)
        frame.pts = self._last_pts
        for packet in self._stream.encode(frame):
            self._container.mux(packet)

    def close(self) -> bool:
        """Finish the file. False if no frame was ever written (no file exists)."""
        if self._container is None:
            return False
        for packet in self._stream.encode():
            self._container.mux(packet)
        self._container.close()
        self._container = None
        self._stream = None
        return True
