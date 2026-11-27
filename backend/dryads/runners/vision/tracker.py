"""Box tracker used to interpolate detections between full inference passes.

Behind a Protocol so it can be swapped for something heavier (§4.3). The
default is a linear-motion model: boxes matched across updates by class and
IoU, extrapolated by their measured per-frame velocity, dropped after coasting
too long without a fresh measurement.
"""

from dataclasses import dataclass, replace
from typing import Protocol

import numpy as np

from dryads.decoders.nms import iou_one_to_many
from dryads.runners.vision.infer import Detection


class BoxTracker(Protocol):
    def update(self, detections: list[Detection], frames_elapsed: int) -> None:
        """Fresh measurements from an inference pass, frames_elapsed since the last one."""
        ...

    def predict(self) -> list[Detection]:
        """Advance one frame and return interpolated detections."""
        ...


@dataclass
class _Track:
    detection: Detection
    vx: float = 0.0  # px / frame, box centre velocity
    vy: float = 0.0
    coasting: int = 0


class LinearMotionTracker:
    def __init__(self, max_coast: int = 30, min_iou: float = 0.05) -> None:
        self._max_coast = max_coast
        self._min_iou = min_iou
        self._tracks: list[_Track] = []

    def update(self, detections: list[Detection], frames_elapsed: int) -> None:
        frames = max(1, frames_elapsed)
        next_tracks: list[_Track] = []
        unmatched = list(self._tracks)
        for det in detections:
            track = self._match(det, unmatched)
            if track is None:
                next_tracks.append(_Track(detection=det))
                continue
            unmatched.remove(track)
            old = track.detection
            next_tracks.append(
                _Track(
                    detection=det,
                    vx=((det.x1 + det.x2) - (old.x1 + old.x2)) / 2 / frames,
                    vy=((det.y1 + det.y2) - (old.y1 + old.y2)) / 2 / frames,
                )
            )
        self._tracks = next_tracks

    def _match(self, det: Detection, candidates: list[_Track]) -> _Track | None:
        same_class = [t for t in candidates if t.detection.class_id == det.class_id]
        if not same_class:
            return None
        boxes = np.asarray(
            [[t.detection.x1, t.detection.y1, t.detection.x2, t.detection.y2] for t in same_class],
            dtype=np.float32,
        )
        ious = iou_one_to_many(np.asarray([det.x1, det.y1, det.x2, det.y2], np.float32), boxes)
        best = int(np.argmax(ious))
        if float(ious[best]) < self._min_iou:
            return None
        return same_class[best]

    def predict(self) -> list[Detection]:
        survivors: list[_Track] = []
        out: list[Detection] = []
        for track in self._tracks:
            track.coasting += 1
            if track.coasting > self._max_coast:
                continue
            d = track.detection
            moved = replace(
                d,
                x1=d.x1 + track.vx,
                y1=d.y1 + track.vy,
                x2=d.x2 + track.vx,
                y2=d.y2 + track.vy,
            )
            track.detection = moved
            survivors.append(track)
            out.append(moved)
        self._tracks = survivors
        return out
