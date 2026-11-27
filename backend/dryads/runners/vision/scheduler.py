"""Three-state stream scheduler (§4.3). Pure state machine — no IO, fully unit-testable.

- IDLE: inference every ``idle_stride`` frames.
- SUSPECT: any detection at or above ``conf_low`` -> inference every frame.
- CONFIRMED: at least ``confirm_k`` hits in the last ``confirm_m`` inference
  passes -> stay at every frame, record, emit. Decays back to IDLE after
  ``quiet_passes`` consecutive hit-less inference passes.
"""

from collections import deque
from dataclasses import dataclass
from enum import StrEnum


class StreamState(StrEnum):
    IDLE = "IDLE"
    SUSPECT = "SUSPECT"
    CONFIRMED = "CONFIRMED"


@dataclass(frozen=True)
class SchedulerConfig:
    idle_stride: int = 15
    conf_low: float = 0.15
    confirm_k: int = 3
    confirm_m: int = 5
    quiet_passes: int = 10

    def __post_init__(self) -> None:
        if self.idle_stride < 1:
            raise ValueError("idle_stride must be >= 1")
        if not 1 <= self.confirm_k <= self.confirm_m:
            raise ValueError("need 1 <= confirm_k <= confirm_m")
        if self.quiet_passes < 1:
            raise ValueError("quiet_passes must be >= 1")


class StreamScheduler:
    def __init__(self, config: SchedulerConfig | None = None) -> None:
        self.config = config or SchedulerConfig()
        self.state = StreamState.IDLE
        self._window: deque[bool] = deque(maxlen=self.config.confirm_m)
        self._quiet = 0

    def should_infer(self, frame_no: int) -> bool:
        if self.state is StreamState.IDLE:
            return frame_no % self.config.idle_stride == 0
        return True

    def infer_due(self, frames_since_infer: int) -> bool:
        """Like ``should_infer`` but counted from the last inference pass, for
        callers that skip frames to stay live and so never see every frame number."""
        if self.state is StreamState.IDLE:
            return frames_since_infer >= self.config.idle_stride
        return True

    @property
    def recording(self) -> bool:
        return self.state is StreamState.CONFIRMED

    def observe(self, hit: bool) -> StreamState | None:
        """Feed one inference pass result; returns the new state on transition."""
        previous = self.state
        self._window.append(hit)
        self._quiet = 0 if hit else self._quiet + 1

        if self._quiet >= self.config.quiet_passes:
            self.state = StreamState.IDLE
            self._window.clear()
            self._quiet = 0
        elif sum(self._window) >= self.config.confirm_k:
            self.state = StreamState.CONFIRMED
        elif self.state is StreamState.IDLE and hit:
            self.state = StreamState.SUSPECT

        return self.state if self.state is not previous else None
