"""Unit tests for the stream loop's building blocks (no services needed)."""

import threading
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np

from dryads.tasks.stream import ClipRecorder, LatestFrameReader


class FakeContainer:
    """Stands in for an av container: yields ``total`` frames at ``fps``."""

    def __init__(self, total: int, fps: float, fail_with: Exception | None = None) -> None:
        self.total = total
        self.fps = fps
        self.fail_with = fail_with

    def decode(self, _video: Any) -> Iterator[int]:
        for index in range(1, self.total + 1):
            time.sleep(1 / self.fps)
            yield index
        if self.fail_with is not None:
            raise self.fail_with


def drain(reader: LatestFrameReader, work_s: float) -> list[tuple[int, Any]]:
    seen = []
    while True:
        item = reader.next(timeout=0.5)
        if item is None:
            if reader.ended:
                return seen
            continue
        seen.append(item)
        time.sleep(work_s)  # the "inference"


class TestLatestFrameReader:
    def test_slow_consumer_skips_to_the_newest_frame(self) -> None:
        # 100 fps source, consumer manages ~10 per second.
        reader = LatestFrameReader(FakeContainer(total=100, fps=100), video=None)
        started = time.monotonic()
        seen = drain(reader, work_s=0.1)
        elapsed = time.monotonic() - started
        reader.close()

        positions = [position for position, _ in seen]
        assert positions == sorted(set(positions)), "frames must arrive in order, once"
        assert len(positions) < 30, "most frames should have been dropped"
        assert positions[-1] > 90, "the consumer must end up at the head of the stream"
        # Staying live means finishing about when the source does (1 s), not
        # after working through all 100 frames (10 s).
        assert elapsed < 3

    def test_fast_consumer_sees_every_frame(self) -> None:
        reader = LatestFrameReader(FakeContainer(total=20, fps=50), video=None)
        seen = drain(reader, work_s=0)
        reader.close()
        assert [position for position, _ in seen] == list(range(1, 21))

    def test_decode_error_is_reported_after_the_last_frame(self) -> None:
        reader = LatestFrameReader(
            FakeContainer(total=3, fps=100, fail_with=OSError("stream lost")), video=None
        )
        drain(reader, work_s=0)
        reader.close()
        assert isinstance(reader.error, OSError)

    def test_close_stops_the_reader_thread(self) -> None:
        before = threading.active_count()
        reader = LatestFrameReader(FakeContainer(total=10_000, fps=200), video=None)
        assert reader.next(timeout=1) is not None
        reader.close()
        assert threading.active_count() == before


def test_clip_plays_at_real_speed_when_frames_were_skipped(tmp_path: Path) -> None:
    import av

    fps = 25
    recorder = ClipRecorder(tmp_path, fps=fps)
    image = np.zeros((65, 97, 3), dtype=np.uint8)  # odd sizes must be handled
    # Every 5th camera frame over 4 seconds of stream: 20 frames recorded.
    for source_frame_no in range(100, 200, 5):
        recorder.add(image, source_frame_no)
    path = recorder.stop()
    assert path is not None

    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        # Browsers play H.264/yuv420p in mp4 and nothing else we could write here.
        assert stream.codec_context.name == "h264"
        assert stream.codec_context.pix_fmt == "yuv420p"
        assert (stream.width, stream.height) == (96, 64)
        frames = list(container.decode(stream))
        assert len(frames) == 20
        span_s = float((frames[-1].pts - frames[0].pts) * stream.time_base)
    # 95 source frames at 25 fps = 3.8 s, not the 0.76 s of 20 back-to-back frames.
    assert 3.5 < span_s < 4.1
