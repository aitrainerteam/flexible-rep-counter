"""Regression boundaries for the counter's hot path. Run against either revision."""
from __future__ import annotations

from collections import deque
import math
import time

import numpy as np
import pytest

from flexible_rep_counter import session
from flexible_rep_counter.core.math_engine import PeakDetector, _rolling_spread_percentile
from flexible_rep_counter.core.variance_angle_selector import compute_angle_variances_from_buffer
from test_y_fallback import _make_landmarks


def test_spread_matches_independent_float64_percentiles():
    rng = np.random.default_rng(216)
    for n in (0, 1, 2, 3, 11, 12, 89, 90, 91, 128):
        values = rng.uniform(-250, 250, n).tolist()
        for lo, hi in ((0, 100), (5, 95), (20, 80), (50, 50)):
            expected = 0.0
            if n >= 2:
                expected = float(np.percentile(values, hi) - np.percentile(values, lo))
            assert _rolling_spread_percentile(deque(values), lo, hi) == expected


@pytest.mark.parametrize("direction", [0.0, 15.0, math.inf])
def test_range_gate_keeps_inclusive_threshold(direction):
    detector = PeakDetector(
        smoothing_factor=1.0,
        range_min_samples=2,
        range_percentile_low=0.0,
        range_percentile_high=100.0,
        min_range_gate_degrees=15.0,
    )
    detector.update(0.0, timestamp_ms=0)
    value = math.nextafter(15.0, direction)
    last = detector.update(value, timestamp_ms=1)
    assert last["rollingRange"] == value
    assert last["rangeGateOpen"] == (value >= 15.0)


def test_calibration_tracks_same_length_edits_and_owns_its_snapshots():
    detector = PeakDetector()
    detector.update(120.0, timestamp_ms=123)
    detector.peaks[:] = [120.0, 140.0]
    detector.valleys[:] = [30.0, 40.0]
    detector.peak_frame_ids[:] = ["a", "b"]
    detector.valley_frame_ids[:] = ["c", "d"]
    detector.rep_count = 2

    stats = detector._calibration_stats()
    assert stats["avgPeak"] == 130.0
    stats.clear()
    copy = detector._calibration_stats()
    copy["avgPeak"] = -1.0
    assert detector._calibration_stats()["avgPeak"] == 130.0
    detector.peaks[-1] = 148.0
    assert detector._calibration_stats()["avgPeak"] == 134.0
    detector.valleys.pop()
    detector.valleys.append(32.0)
    assert detector._calibration_stats()["avgValley"] == 31.0

    snapshot = detector.get_state()
    snapshot["peakFrameIds"].clear()
    detector.valley_frame_ids[0] = "e"
    assert detector.get_state()["peakFrameIds"] == ["a", "b"]
    assert snapshot["valleyFrameIds"] == ["c", "d"]
    detector.reset_calibration_preserve_reps()
    assert detector.get_rep_count() == 2
    assert detector._calibration_stats()["avgPeak"] is None
    with pytest.raises(ValueError):
        detector.update(110.0, timestamp_ms=122)
    detector.peaks.append(100.0)
    detector.valleys.append(60.0)
    assert detector._calibration_stats()["avgValley"] == 60.0
    detector.reset()
    assert detector._calibration_stats()["avgValley"] is None
    assert detector.update(110.0, timestamp_ms=0)["repCount"] == 0


def test_detector_subclass_keeps_its_own_state_contract():
    class Adapter(PeakDetector):
        def get_state(self):
            return dict(
                calibrationComplete=True, calibratedAvgPeak=44.0,
                calibratedAvgValley=12.0, repCount=17,
            )

    key = next(iter(session.COMMON_ANGLES))
    det = Adapter()
    assert session._is_detector_calibrated(det, None)
    assert not session._is_detector_calibrated(det, {"calibrationComplete": False})
    row = session._collect_joint_records({key: det}, {})[key]
    assert (row["repCount"], row["avgPeak"], row["avgValley"]) == (17, 44.0, 12.0)


def test_variance_debug_snapshot_is_detached_from_live_history():
    values = deque([None, math.nan, *map(float, range(36))])
    key = "LEFT_KNEE"
    data = compute_angle_variances_from_buffer(
        [[]], include_debug=True, angle_histories={key: values}
    )
    values.clear()
    assert data[key]["history"] == list(range(36))
    assert data[key]["windowVariances"]


@pytest.mark.parametrize(
    "copy_pose, use_filter, lock, final", [(False, False, 480, 18), (True, False, 540, 20), (False, True, 540, 20)]
)
def test_reused_pose_buffer_preserves_selection_order(monkeypatch, copy_pose, use_filter, lock, final):
    # A repeated object identity exercises the existing variance-cache signature.
    t = 0.0
    for name in ("monotonic", "time", "perf_counter"):
        monkeypatch.setattr(time, name, lambda: t / 1000)
    counter = session.RepCounterSession(auto_started=False, use_pose_filter=use_filter)
    counter.set_started(wall_time=0.0)
    motion = [24 * math.sin(2 * math.pi * i / 30) for i in range(30)]
    poses = [_make_landmarks() for _ in motion]
    for k, pose in enumerate(poses):
        pose[10]["y"] += motion[k]
        pose[9]["y"] += 0.9 * motion[(k + 3) % 30]
    for i in range(605):
        t = i * 1000 / 30
        pose = poses[max(0, i - 220) // 3 * 3 % 30]
        out = counter.step_landmarks(
            list(pose) if copy_pose else pose, timestamp_ms=t, wall_time_s=t / 1000, frame_id=str(i)
        )
        if i < lock:
            assert out.tracked_joint is None
        if i == lock:
            assert out.tracked_joint == "RIGHT_WRIST_Y" and out.reps == 0
        if lock == 480 and i in (481, 533):
            assert out.reps == out.reps_raw == (14 if i == 481 else 16)
    assert out.reps == out.reps_raw == final
