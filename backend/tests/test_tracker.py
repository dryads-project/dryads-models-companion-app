from dryads.runners.vision.infer import Detection
from dryads.runners.vision.tracker import LinearMotionTracker


def det(x1: float, y1: float, x2: float, y2: float, class_id: int = 0) -> Detection:
    return Detection(
        class_id=class_id,
        class_name=str(class_id),
        confidence=0.9,
        x1=x1,
        y1=y1,
        x2=x2,
        y2=y2,
    )


def test_linear_motion_extrapolates() -> None:
    tracker = LinearMotionTracker()
    tracker.update([det(100, 100, 140, 140)], frames_elapsed=1)
    # Moved +10 px/frame in x over 2 frames.
    tracker.update([det(120, 100, 160, 140)], frames_elapsed=2)
    predicted = tracker.predict()
    assert len(predicted) == 1
    assert predicted[0].x1 == 130
    assert predicted[0].x2 == 170
    assert predicted[0].y1 == 100
    predicted = tracker.predict()
    assert predicted[0].x1 == 140


def test_class_mismatch_starts_new_track() -> None:
    tracker = LinearMotionTracker()
    tracker.update([det(100, 100, 140, 140, class_id=0)], frames_elapsed=1)
    tracker.update([det(102, 100, 142, 140, class_id=1)], frames_elapsed=1)
    predicted = tracker.predict()
    # New track for class 1, zero velocity.
    assert len(predicted) == 1
    assert predicted[0].class_id == 1
    assert predicted[0].x1 == 102


def test_coasting_limit_drops_stale_tracks() -> None:
    tracker = LinearMotionTracker(max_coast=3)
    tracker.update([det(100, 100, 140, 140)], frames_elapsed=1)
    for _ in range(3):
        assert len(tracker.predict()) == 1
    assert tracker.predict() == []


def test_update_replaces_tracks_with_measurements() -> None:
    tracker = LinearMotionTracker()
    tracker.update([det(100, 100, 140, 140)], frames_elapsed=1)
    tracker.predict()
    tracker.update([], frames_elapsed=1)  # measurement pass saw nothing
    assert tracker.predict() == []
