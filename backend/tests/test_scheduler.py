import pytest

from dryads.runners.vision.scheduler import SchedulerConfig, StreamScheduler, StreamState

CFG = SchedulerConfig(idle_stride=15, confirm_k=3, confirm_m=5, quiet_passes=4)


def test_idle_infers_every_stride() -> None:
    s = StreamScheduler(CFG)
    assert s.should_infer(0) is True
    assert s.should_infer(1) is False
    assert s.should_infer(14) is False
    assert s.should_infer(15) is True


def test_hit_moves_idle_to_suspect_and_every_frame() -> None:
    s = StreamScheduler(CFG)
    assert s.observe(True) is StreamState.SUSPECT
    assert s.should_infer(1) is True
    assert s.should_infer(2) is True


def test_k_of_m_confirms() -> None:
    s = StreamScheduler(CFG)
    s.observe(True)  # -> SUSPECT
    assert s.observe(True) is None  # 2 of 5
    assert s.observe(True) is StreamState.CONFIRMED  # 3 of 5
    assert s.recording is True


def test_confirm_counts_within_window_only() -> None:
    s = StreamScheduler(SchedulerConfig(confirm_k=3, confirm_m=3, quiet_passes=10))
    s.observe(True)
    s.observe(False)
    s.observe(True)
    s.observe(False)
    # never 3 hits within any 3-pass window
    assert s.state is StreamState.SUSPECT


def test_quiet_decay_back_to_idle() -> None:
    s = StreamScheduler(CFG)
    for _ in range(3):
        s.observe(True)
    assert s.state is StreamState.CONFIRMED
    for _ in range(3):
        assert s.observe(False) is None
    assert s.observe(False) is StreamState.IDLE
    assert s.recording is False
    # window cleared: one hit is SUSPECT again, not instant re-confirm
    assert s.observe(True) is StreamState.SUSPECT


def test_config_validation() -> None:
    with pytest.raises(ValueError):
        SchedulerConfig(confirm_k=5, confirm_m=3)
    with pytest.raises(ValueError):
        SchedulerConfig(idle_stride=0)


def test_infer_due_counts_from_the_last_pass() -> None:
    # Used by the live loop, which skips frames and so cannot rely on frame
    # numbers landing exactly on a multiple of the stride.
    s = StreamScheduler(CFG)
    assert s.infer_due(14) is False
    assert s.infer_due(15) is True
    assert s.infer_due(40) is True
    s.observe(True)  # -> SUSPECT: every frame
    assert s.infer_due(1) is True
