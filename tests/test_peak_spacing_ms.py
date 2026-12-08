"""FPS-independent time-based peak/valley spacing (min_peak_distance_ms) tests."""
from __future__ import annotations

import math

import pytest

from flexible_rep_counter.core.math_engine import PeakDetector
from flexible_rep_counter.session import RepCounterSession


def _make_detector(*, min_peak_distance_ms: float = 250.0) -> PeakDetector:
    return PeakDetector(
        smoothing_factor=0.70,
        hysteresis=16.0,
        min_peak_distance_ms=min_peak_distance_ms,
        peak_margin_pct=0.50,
        valley_margin_pct=0.50,
        min_range_gate_degrees=15.0,
        range_window_frames=90,
        range_min_samples=4,
        calibration_reps=2,
        calibration_certainty=0.2,
        calibration_force_extra_reps=0,
    )


def _drive_sine(
    det: PeakDetector,
    *,
    fps: float,
    period_s: float,
    cycles: int,
    amp: float = 55.0,
    mid: float = 100.0,
) -> int:
    dt_ms = 1000.0 / fps
    total_frames = int(round(cycles * period_s * fps)) + int(round(fps))
    for i in range(total_frames):
        t_s = i / fps
        val = mid + amp * math.sin(2.0 * math.pi * t_s / period_s)
        det.update(val, timestamp_ms=i * dt_ms)
    return det.rep_count


@pytest.mark.parametrize("period_s", [0.8, 1.0, 1.5, 2.5])
def test_rep_count_is_fps_invariant_across_5_to_30_fps(period_s: float) -> None:
    counts = {
        fps: _drive_sine(_make_detector(min_peak_distance_ms=250.0), fps=fps, period_s=period_s, cycles=5)
        for fps in (5.0, 7.0, 12.0, 15.0, 30.0)
    }
    # All FPS values must count the reps (no 5/7 FPS valley lockout).
    for fps, count in counts.items():
        assert 4 <= count <= 6, f"period={period_s}s fps={fps} gave {count}: {counts}"
    assert max(counts.values()) - min(counts.values()) <= 1, counts


def test_short_glitch_pop_at_30_fps_is_rejected() -> None:
    det = _make_detector(min_peak_distance_ms=250.0)
    det.instrumentation_enabled = True
    # 150 ms glitch spike at 30 FPS (dt=33.3 ms): rises 90->160->90 inside 150 ms.
    dt = 1000.0 / 30.0
    samples = [90.0] * 10 + [115.0, 140.0, 160.0, 130.0, 90.0, 90.0, 115.0, 140.0, 160.0, 130.0, 90.0] + [90.0] * 10
    for i, val in enumerate(samples):
        det.update(val, timestamp_ms=i * dt)
    assert det.rep_count == 0
    events = det.drain_instrumentation_events()
    assert any(e.get("reason") == "min_peak_distance_block" for e in events)


def test_rapid_350ms_twitch_at_30_fps_does_not_count_or_calibrate() -> None:
    det = _make_detector(min_peak_distance_ms=250.0)
    count = _drive_sine(det, fps=30.0, period_s=0.35, cycles=8)
    assert count == 0
    assert det._calibrated is False


def test_isometric_hold_followed_by_single_frame_bounce_does_not_count() -> None:
    det = PeakDetector(
        smoothing_factor=1.0,
        hysteresis=10.0,
        min_peak_distance_ms=250.0,
        min_range_gate_degrees=0.0,
        calibration_reps=2,
        calibration_certainty=0.0,
    )
    # Rise to peak 150 and confirm at t=500 ms.
    det.update(90.0, timestamp_ms=0.0)
    det.update(150.0, timestamp_ms=300.0)
    out_peak = det.update(130.0, timestamp_ms=500.0)
    assert out_peak["peak"] == 150.0
    assert det.rep_count == 0
    # Immediate bounce 66 ms later (< 250 ms) is rejected.
    det.update(100.0, timestamp_ms=533.0)
    out_bounce = det.update(120.0, timestamp_ms=566.0)
    assert out_bounce["valley"] is None
    assert out_bounce["reversalBlockReason"] == "min_peak_distance_block"
    assert det.rep_count == 0


def test_none_occlusion_gap_advances_time_without_locking_next_extremum() -> None:
    det = PeakDetector(
        smoothing_factor=1.0,
        hysteresis=10.0,
        min_peak_distance_ms=250.0,
        min_range_gate_degrees=0.0,
        calibration_reps=2,
        calibration_certainty=0.0,
    )
    det.update(90.0, timestamp_ms=0.0)
    det.update(150.0, timestamp_ms=200.0)
    assert det.update(130.0, timestamp_ms=400.0)["peak"] == 150.0
    # Occlusion gap lasting 400 ms (None frames).
    det.update(None, timestamp_ms=600.0)
    det.update(None, timestamp_ms=800.0)
    # Valley confirmation at t=900 ms (500 ms after peak confirmation) succeeds.
    det.update(90.0, timestamp_ms=850.0)
    out = det.update(110.0, timestamp_ms=900.0)
    assert out["valley"] == 90.0
    assert det.rep_count == 1


def test_constructor_and_update_fail_closed_on_invalid_or_backward_timestamps() -> None:
    for bad in (-1.0, float("nan"), float("inf"), True, "250"):
        with pytest.raises(ValueError):
            PeakDetector(min_peak_distance_ms=bad)  # type: ignore[arg-type]

    det = _make_detector()
    with pytest.raises(TypeError):
        det.update(100.0)  # type: ignore[call-arg]
    for bad_ts in (float("nan"), float("inf"), float("-inf"), False, "100"):
        with pytest.raises(ValueError):
            det.update(100.0, timestamp_ms=bad_ts)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            det.update(None, timestamp_ms=bad_ts)  # type: ignore[arg-type]

    det.update(100.0, timestamp_ms=1000.0)
    # Equal timestamps are allowed.
    det.update(100.0, timestamp_ms=1000.0)
    # Backward timestamps fail closed (including on None).
    with pytest.raises(ValueError, match="non-decreasing"):
        det.update(100.0, timestamp_ms=999.9)
    with pytest.raises(ValueError, match="non-decreasing"):
        det.update(None, timestamp_ms=999.9)


def test_reset_clears_timestamps_while_preserve_reps_keeps_monotonic_cursor() -> None:
    det = PeakDetector(
        smoothing_factor=1.0,
        hysteresis=10.0,
        min_peak_distance_ms=250.0,
        min_range_gate_degrees=0.0,
        calibration_reps=1,
        calibration_certainty=0.0,
    )
    det.update(90.0, timestamp_ms=1000.0)
    det.update(150.0, timestamp_ms=1200.0)
    det.update(130.0, timestamp_ms=1400.0)
    det.update(90.0, timestamp_ms=1700.0)
    det.update(110.0, timestamp_ms=1900.0)
    assert det.rep_count == 1

    det.reset_calibration_preserve_reps()
    assert det.rep_count == 1
    assert det._last_event_timestamp_ms is None
    assert det._last_timestamp_ms == 1900.0
    with pytest.raises(ValueError, match="non-decreasing"):
        det.update(90.0, timestamp_ms=1800.0)

    det.reset()
    assert det.rep_count == 0
    assert det._last_event_timestamp_ms is None
    assert det._last_timestamp_ms is None
    det.update(90.0, timestamp_ms=0.0)


def test_2d_session_step_landmarks_requires_monotonic_timestamp() -> None:
    session = RepCounterSession(auto_started=True, use_pose_filter=False)
    with pytest.raises(TypeError):
        session.step_landmarks(None)  # type: ignore[call-arg]
    with pytest.raises(ValueError, match="timestamp_ms"):
        session.step_landmarks(None, timestamp_ms=float("nan"))
    session.step_landmarks(None, timestamp_ms=500.0)
    with pytest.raises(ValueError, match="non-decreasing"):
        session.step_landmarks(None, timestamp_ms=499.0)
