# COCO 17-keypoint indices (yolo26n-pose)
# 0: Nose, 1: L Eye, 2: R Eye, 3: L Ear, 4: R Ear
# 5: L Shoulder, 6: R Shoulder, 7: L Elbow, 8: R Elbow, 9: L Wrist, 10: R Wrist
# 11: L Hip, 12: R Hip, 13: L Knee, 14: R Knee, 15: L Ankle, 16: R Ankle

from __future__ import annotations

import math
from collections import deque
from typing import Any, Mapping, Optional, Sequence

import numpy as np

MIN_VARIANCE_THRESHOLD = 3.5

# -----------------------------------------------------------------------------
# Geometry
# -----------------------------------------------------------------------------


def _get_xy(p: dict) -> tuple[float, float]:
    return (float(p["x"]), float(p["y"]))


def _xyz_tuple(p: dict | Sequence[float]) -> tuple[float, float, float]:
    if isinstance(p, dict):
        raw = (p.get("x"), p.get("y"), p.get("z"))
    else:
        if len(p) < 3:
            raise ValueError(f"3D point requires 3 coordinates, got {len(p)}")
        raw = (p[0], p[1], p[2])
    try:
        x, y, z = float(raw[0]), float(raw[1]), float(raw[2])
    except (TypeError, ValueError) as exc:
        raise ValueError(f"3D point coordinates must be finite numbers, got {raw!r}") from exc
    if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(z)):
        raise ValueError(f"3D point coordinates must be finite, got {(x, y, z)!r}")
    return x, y, z


def calculate_angle_3d(a: dict | Sequence[float], b: dict | Sequence[float], c: dict | Sequence[float]) -> float:
    """Inner angle at B for A-B-C in 3D, 0-180 degrees. Raises on invalid or degenerate input."""
    ax, ay, az = _xyz_tuple(a)
    bx, by, bz = _xyz_tuple(b)
    cx, cy, cz = _xyz_tuple(c)
    bax, bay, baz = ax - bx, ay - by, az - bz
    bcx, bcy, bcz = cx - bx, cy - by, cz - bz
    mag_ba = math.sqrt(bax * bax + bay * bay + baz * baz)
    mag_bc = math.sqrt(bcx * bcx + bcy * bcy + bcz * bcz)
    if mag_ba < 1e-12 or mag_bc < 1e-12:
        raise ValueError("3D angle requires non-zero BA and BC vectors")
    dot = bax * bcx + bay * bcy + baz * bcz
    cos_angle = max(-1.0, min(1.0, dot / (mag_ba * mag_bc)))
    return math.degrees(math.acos(cos_angle))


_CAMERA_UP = (0.0, -1.0, 0.0)


def _unit(v: tuple[float, float, float]) -> tuple[float, float, float] | None:
    mag = math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
    if mag == 0.0:
        return None
    return (v[0] / mag, v[1] / mag, v[2] / mag)


def _point3(p: dict | Sequence[float] | None) -> tuple[float, float, float] | None:
    if p is None:
        return None
    try:
        return _xyz_tuple(p)
    except ValueError:
        return None


def calculate_vertical_pitch_3d(
    origin: dict | Sequence[float],
    target: dict | Sequence[float],
) -> float | None:
    """Angle from camera-up. 0 is upright, 90 horizontal, 180 inverted.

    NLF camera +Y points toward the feet, so upright is (0, -1, 0).
    """
    a = _point3(origin)
    b = _point3(target)
    if a is None or b is None:
        return None
    direction = _unit((b[0] - a[0], b[1] - a[1], b[2] - a[2]))
    if direction is None:
        return None
    cos_pitch = max(-1.0, min(1.0, direction[0] * _CAMERA_UP[0] + direction[1] * _CAMERA_UP[1] + direction[2] * _CAMERA_UP[2]))
    return math.degrees(math.acos(cos_pitch))


def calculate_signed_torso_pitch_3d(
    origin: dict | Sequence[float],
    tip: dict | Sequence[float],
    joints3d: Mapping[str, Sequence[float]],
) -> float | None:
    """Signed sagittal angle in the torso frame. 0 hangs down, +90 is forward, -90 is back."""
    pelvis = _point3(joints3d.get("Pelvis"))
    neck = _point3(joints3d.get("Neck"))
    left = _point3(joints3d.get("L_Shoulder"))
    right = _point3(joints3d.get("R_Shoulder"))
    start = _point3(origin)
    end = _point3(tip)
    if None in (pelvis, neck, left, right, start, end):
        return None
    assert pelvis and neck and left and right and start and end
    up = _unit((neck[0] - pelvis[0], neck[1] - pelvis[1], neck[2] - pelvis[2]))
    if up is None:
        return None
    raw_right = (right[0] - left[0], right[1] - left[1], right[2] - left[2])
    along = raw_right[0] * up[0] + raw_right[1] * up[1] + raw_right[2] * up[2]
    right_ortho = _unit((raw_right[0] - up[0] * along, raw_right[1] - up[1] * along, raw_right[2] - up[2] * along))
    if right_ortho is None:
        return None
    forward = _unit((
        up[1] * right_ortho[2] - up[2] * right_ortho[1],
        up[2] * right_ortho[0] - up[0] * right_ortho[2],
        up[0] * right_ortho[1] - up[1] * right_ortho[0],
    ))
    if forward is None:
        return None
    limb = (end[0] - start[0], end[1] - start[1], end[2] - start[2])
    down = (-up[0], -up[1], -up[2])
    return math.degrees(math.atan2(
        limb[0] * forward[0] + limb[1] * forward[1] + limb[2] * forward[2],
        limb[0] * down[0] + limb[1] * down[1] + limb[2] * down[2],
    ))


def calculate_angle(a: dict, b: dict, c: dict) -> Optional[float]:
    """Inner angle at B for A-B-C, 0-180 degrees."""
    if not a or not b or not c:
        return None
    ax, ay = _get_xy(a)
    bx, by = _get_xy(b)
    cx, cy = _get_xy(c)
    bax, bay = ax - bx, ay - by
    bcx, bcy = cx - bx, cy - by
    dot = bax * bcx + bay * bcy
    mag_ba = math.hypot(bax, bay)
    mag_bc = math.hypot(bcx, bcy)
    if mag_ba == 0 or mag_bc == 0:
        return None
    cos_angle = max(-1.0, min(1.0, dot / (mag_ba * mag_bc)))
    return math.degrees(math.acos(cos_angle))


def calculate_vertical_angle(a: dict, b: dict) -> Optional[float]:
    """Angle relative to vertical Y-axis; 0 when pointing down, 180 up. Screen Y down."""
    if not a or not b:
        return None
    ax, ay = _get_xy(a)
    bx, by = _get_xy(b)
    dx, dy = bx - ax, by - ay
    angle_rad = math.atan2(dx, dy)
    angle_deg = math.degrees(angle_rad)
    if angle_deg < 0:
        angle_deg += 360
    if angle_deg > 180:
        angle_deg = 360 - angle_deg
    return angle_deg


def calculate_horizontal_angle(a: dict, b: dict) -> Optional[float]:
    """Angle relative to horizontal X-axis; -180 to 180."""
    if not a or not b:
        return None
    ax, ay = _get_xy(a)
    bx, by = _get_xy(b)
    dx, dy = bx - ax, by - ay
    return math.degrees(math.atan2(dy, dx))


def calculate_distance(a: dict, b: dict, scale: float = 1.0) -> Optional[float]:
    if not a or not b:
        return None
    ax, ay = _get_xy(a)
    bx, by = _get_xy(b)
    d = math.hypot(bx - ax, by - ay)
    return d / scale if scale > 0 else d


def calculate_body_scale(landmarks: list) -> float:
    if not landmarks or len(landmarks) < 17:
        return 1.0
    nose = landmarks[0]
    left_shoulder = landmarks[5]
    right_shoulder = landmarks[6]
    left_ankle = landmarks[15]
    right_ankle = landmarks[16]
    if not left_ankle or not right_ankle:
        return 1.0
    top_y: Optional[float] = None
    if nose and isinstance(nose.get("confidence"), (int, float)) and float(nose.get("confidence", 0.0)) > 0.0:
        _, top_y = _get_xy(nose)
    elif left_shoulder and right_shoulder:
        _, ly = _get_xy(left_shoulder)
        _, ry = _get_xy(right_shoulder)
        top_y = (ly + ry) / 2.0
    if top_y is None:
        return 1.0
    _, ly = _get_xy(left_ankle)
    _, ry = _get_xy(right_ankle)
    height = (ly + ry) / 2 - top_y
    return abs(height) or 1.0


def _landmark_if_confident(
    landmarks: list[dict],
    index: int,
    *,
    min_conf: float,
) -> Optional[dict]:
    if index < 0 or index >= len(landmarks):
        return None
    point = landmarks[index]
    conf = float(point.get("confidence", 0.0)) if isinstance(point, dict) else 0.0
    if conf < min_conf:
        return None
    return point


def _mean_y_for_indices(
    landmarks: list[dict],
    indices: list[int],
    *,
    min_conf: float,
) -> Optional[float]:
    if not indices:
        return None
    ys: list[float] = []
    for idx in indices:
        point = _landmark_if_confident(landmarks, int(idx), min_conf=min_conf)
        if point is None:
            return None
        _, y = _get_xy(point)
        ys.append(y)
    return sum(ys) / len(ys) if ys else None


def _mean_x_for_indices(
    landmarks: list[dict],
    indices: list[int],
    *,
    min_conf: float,
) -> Optional[float]:
    if not indices:
        return None
    xs: list[float] = []
    for idx in indices:
        point = _landmark_if_confident(landmarks, int(idx), min_conf=min_conf)
        if point is None:
            return None
        x, _ = _get_xy(point)
        xs.append(x)
    return sum(xs) / len(xs) if xs else None


def _relational_scale_px(
    landmarks: list[dict],
    *,
    scale_kind: str,
    min_conf: float,
) -> Optional[float]:
    kind = scale_kind.strip().lower()
    if kind == "shoulder_width":
        left_x = _mean_x_for_indices(landmarks, [5], min_conf=min_conf)
        right_x = _mean_x_for_indices(landmarks, [6], min_conf=min_conf)
        if left_x is None or right_x is None:
            return None
        return abs(left_x - right_x)
    if kind == "hip_width":
        left_x = _mean_x_for_indices(landmarks, [11], min_conf=min_conf)
        right_x = _mean_x_for_indices(landmarks, [12], min_conf=min_conf)
        if left_x is None or right_x is None:
            return None
        return abs(left_x - right_x)
    if kind == "torso_height":
        shoulder_y = _mean_y_for_indices(landmarks, [5, 6], min_conf=min_conf)
        hip_y = _mean_y_for_indices(landmarks, [11, 12], min_conf=min_conf)
        if shoulder_y is None or hip_y is None:
            return None
        return abs(hip_y - shoulder_y)
    if kind == "leg_length":
        hip_y = _mean_y_for_indices(landmarks, [11, 12], min_conf=min_conf)
        ankle_y = _mean_y_for_indices(landmarks, [15, 16], min_conf=min_conf)
        if hip_y is None or ankle_y is None:
            return None
        return abs(ankle_y - hip_y)
    # Fallback keeps backward compatibility for unknown values.
    return calculate_body_scale(landmarks)


def calculate_scale_px_for_cfg(
    cfg: dict[str, Any],
    landmarks: list[dict],
) -> Optional[float]:
    min_conf = float(cfg.get("min_conf", 0.4) or 0.4)
    scale_cfg = cfg.get("scale") or {}
    scale_kind = (
        str(scale_cfg.get("kind")).strip()
        if isinstance(scale_cfg, dict) and scale_cfg.get("kind")
        else "torso_height"
    )
    scale_px = _relational_scale_px(
        landmarks,
        scale_kind=scale_kind,
        min_conf=min_conf,
    )
    if scale_px is None:
        return None
    return max(abs(float(scale_px)), 1e-6)


def calculate_absolute_y_position(
    cfg: dict[str, Any],
    landmarks: list[dict],
) -> Optional[float]:
    indices = [int(i) for i in (cfg.get("sample_landmarks") or cfg.get("landmarks") or [])]
    if not indices:
        return None
    min_conf = float(cfg.get("min_conf", 0.4) or 0.4)
    return _mean_y_for_indices(landmarks, indices, min_conf=min_conf)


def calculate_from_type(
    calc_type: str,
    target_landmarks: Any,
    landmarks: list[dict],
) -> Optional[float]:
    if not landmarks or target_landmarks is None:
        return None
    cfg: dict[str, Any]
    if isinstance(target_landmarks, dict):
        cfg = target_landmarks
        indices = list(cfg.get("landmarks") or [])
    else:
        indices = list(target_landmarks or [])
        cfg = {"landmarks": indices}

    if calc_type == "absolute_y_position":
        return calculate_absolute_y_position(cfg, landmarks)

    if not indices:
        return None
    points = [landmarks[i] if i < len(landmarks) else None for i in indices]
    if any(p is None for p in points):
        return None
    if calc_type == "angle_3_point" and len(points) >= 3:
        return calculate_angle(points[0], points[1], points[2])
    if calc_type == "angle_vertical_axis" and len(points) >= 2:
        return calculate_vertical_angle(points[0], points[1])
    if calc_type == "angle_horizontal_axis" and len(points) >= 2:
        return calculate_horizontal_angle(points[0], points[1])
    if calc_type == "normalized_distance_2_point" and len(points) >= 2:
        scale = calculate_body_scale(landmarks)
        return calculate_distance(points[0], points[1], scale)
    return None


# -----------------------------------------------------------------------------
# Peak detector
# -----------------------------------------------------------------------------

PEAK_STATE_NEUTRAL = "neutral"
PEAK_STATE_GOING_DOWN = "going_down"
PEAK_STATE_GOING_UP = "going_up"


def _rolling_spread_percentile(
    values: Sequence[float],
    low_pct: float,
    high_pct: float,
) -> float:
    """Spread of smoothed angle in the rolling window (robust to single-frame spikes)."""
    if len(values) < 2:
        return 0.0
    arr = np.asarray(values, dtype=np.float64)
    low, high = np.percentile(arr, [low_pct, high_pct])
    return float(high - low)


def _stddev(values: Sequence[float]) -> float:
    if not values:
        return 0.0
    arr = np.asarray(values, dtype=np.float64)
    return float(np.std(arr))


def _validate_non_negative_ms(name: str, value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number >= 0, got {value!r}")
    out = float(value)
    if not math.isfinite(out) or out < 0.0:
        raise ValueError(f"{name} must be a finite number >= 0, got {value!r}")
    return out


def _validate_timestamp_ms(timestamp_ms: Any) -> float:
    if isinstance(timestamp_ms, bool) or not isinstance(timestamp_ms, (int, float)):
        raise ValueError(f"timestamp_ms must be a finite number, got {timestamp_ms!r}")
    ts = float(timestamp_ms)
    if not math.isfinite(ts):
        raise ValueError(f"timestamp_ms must be a finite number, got {timestamp_ms!r}")
    return ts


class PeakDetector:
    """State machine: NEUTRAL -> GOING_UP/GOING_DOWN; peaks/valleys with hysteresis and time spacing.
    First `calibration_reps` reps record peaks/valleys without margin checks; then averages are locked
    and subsequent peaks/valleys must fall within a percentage of the calibrated ROM from those baselines.
    ``peak_margin_pct`` / ``valley_margin_pct`` express tolerance as a fraction (0–1) of the locked
    ROM (avg_peak − avg_valley).  E.g. ROM = 50° and pct = 0.50 → effective margin = 25°.
    Optional rolling-window range gate: reps are not recorded until recent p95–p5 spread exceeds
    min_range_gate_degrees (avoids false reps from tiny oscillations; window is not monotonic global min/max).
    Optional per-frame delta deadband: if |angle - last_passed| is below the threshold, the previous
    passed value is reused before EMA smoothing (suppresses sub-threshold jitter from entering the smoother).
    ``min_peak_distance_ms`` enforces a minimum elapsed time between consecutive accepted extremum
    confirmations so half-cycle spacing is invariant to frame rate."""

    def __init__(
        self,
        smoothing_factor: float = 0.3,
        hysteresis: float = 3.0,
        min_peak_distance_ms: float = 250.0,
        peak_margin_pct: float = 0.50,
        valley_margin_pct: float = 0.50,
        min_range_gate_degrees: float = 15.0,
        range_window_frames: int = 90,
        range_min_samples: int = 12,
        range_percentile_low: float = 5.0,
        range_percentile_high: float = 95.0,
        delta_deadband_degrees: float = 0.0,
        calibration_reps: int = 3,
        calibration_certainty: float = 0.65,
        calibration_force_extra_reps: int = 2,
        self_calibration_enabled: bool = True,
        min_cycle_span_degrees: float | None = None,
    ):
        self.smoothing_factor = smoothing_factor
        self.hysteresis = hysteresis
        self.min_peak_distance_ms = _validate_non_negative_ms(
            "min_peak_distance_ms", min_peak_distance_ms
        )
        self.peak_margin_pct = max(0.0, min(1.0, float(peak_margin_pct)))
        self.valley_margin_pct = max(0.0, min(1.0, float(valley_margin_pct)))
        self.calibration_reps = max(1, int(calibration_reps))
        self.calibration_certainty = max(0.0, min(1.0, float(calibration_certainty)))
        self.calibration_force_extra_reps = max(0, int(calibration_force_extra_reps))
        self.self_calibration_enabled = bool(self_calibration_enabled)
        if min_cycle_span_degrees is not None:
            span = float(min_cycle_span_degrees)
            if not math.isfinite(span) or span <= 0.0:
                raise ValueError(
                    f"min_cycle_span_degrees must be a positive finite number, got {min_cycle_span_degrees!r}"
                )
            self.min_cycle_span_degrees: float | None = span
        else:
            self.min_cycle_span_degrees = None
        self.min_range_gate_degrees = min_range_gate_degrees
        self.delta_deadband_degrees = max(0.0, float(delta_deadband_degrees))
        self.range_window_frames = max(1, int(range_window_frames))
        self.range_min_samples = max(2, min(int(range_min_samples), self.range_window_frames))
        self.range_percentile_low = float(range_percentile_low)
        self.range_percentile_high = float(range_percentile_high)
        self._value_window: deque[float] = deque(maxlen=self.range_window_frames)
        self._last_rolling_range: float = 0.0
        self._last_range_gate_open: bool = True
        self.state = PEAK_STATE_NEUTRAL
        self.smoothed_value: Optional[float] = None
        self.frame_count = 0
        self.rep_count = 0
        self.neutral_frame_count = 0
        self.peaks: list[float] = []
        self.valleys: list[float] = []
        self._calibration_cache: Optional[
            tuple[list[float], list[float], dict[str, float | None]]
        ] = None
        self.peak_frame_ids: list[Optional[str]] = []
        self.valley_frame_ids: list[Optional[str]] = []
        self.current_peak_value: Optional[float] = None
        self.current_valley_value: Optional[float] = None
        self.current_peak_frame_id: Optional[str] = None
        self.current_valley_frame_id: Optional[str] = None
        self._last_debanded_pass: Optional[float] = None
        # True after calibration_reps reps: locked baselines for strict margin checks
        self._calibrated: bool = False
        self._calibrated_avg_peak: Optional[float] = None
        self._calibrated_avg_valley: Optional[float] = None
        self._last_event_timestamp_ms: Optional[float] = None
        self._last_timestamp_ms: Optional[float] = None
        # Observation-only instrumentation (see drain_instrumentation_events).
        self.instrumentation_enabled: bool = False
        self._instrumentation_events: list[dict[str, Any]] = []

    def _instr_emit(self, event: dict[str, Any]) -> None:
        if not self.instrumentation_enabled:
            return
        label = getattr(self, "debug_label", None)
        if label is not None:
            event = {**event, "detector_label": label}
        self._instrumentation_events.append(event)

    def drain_instrumentation_events(self) -> list[dict[str, Any]]:
        """Return and clear pending instrumentation events for this detector."""
        out = self._instrumentation_events
        self._instrumentation_events = []
        return out

    def _calibration_stats(self) -> dict[str, float | None]:
        # The detector exposes mutable lists; lengths alone miss edits in place.
        # Compare their values to reuse the exact NumPy result between changes.
        cached = self._calibration_cache
        if cached is not None:
            peaks, valleys, stats = cached
            if self.peaks == peaks and self.valleys == valleys:
                return stats.copy()
        stats = self._compute_calibration_stats()
        self._calibration_cache = (list(self.peaks), list(self.valleys), stats)
        return stats.copy()

    def _compute_calibration_stats(self) -> dict[str, float | None]:
        if not self.peaks or not self.valleys:
            return {
                "avgPeak": None,
                "avgValley": None,
                "peakStd": None,
                "valleyStd": None,
                "certainty": 0.0,
                "amplitude": None,
            }
        avg_peak = sum(self.peaks) / len(self.peaks)
        avg_valley = sum(self.valleys) / len(self.valleys)
        amplitude = avg_peak - avg_valley
        if amplitude <= 0:
            return {
                "avgPeak": avg_peak,
                "avgValley": avg_valley,
                "peakStd": None,
                "valleyStd": None,
                "certainty": 0.0,
                "amplitude": amplitude,
            }
        peak_std = _stddev(self.peaks)
        valley_std = _stddev(self.valleys)
        combined_jitter_ratio = (peak_std + valley_std) / max(amplitude, 1e-6)
        # certainty=1 when extrema are very consistent relative to movement amplitude.
        # Denominator 1.0 is more forgiving than 0.5 (small ROM / few samples still usable).
        certainty = max(0.0, min(1.0, 1.0 - (combined_jitter_ratio / 1.0)))
        return {
            "avgPeak": avg_peak,
            "avgValley": avg_valley,
            "peakStd": peak_std,
            "valleyStd": valley_std,
            "certainty": certainty,
            "amplitude": amplitude,
        }

    def _calibrated_rom(self) -> float:
        """Calibrated range of motion (avg_peak − avg_valley), or 0 if not yet calibrated."""
        if self._calibrated_avg_peak is not None and self._calibrated_avg_valley is not None:
            return max(0.0, self._calibrated_avg_peak - self._calibrated_avg_valley)
        return 0.0

    def _cycle_span_allows_rep(self) -> bool:
        """True when the newest peak/valley pair clears ``min_cycle_span_degrees``."""
        if self.min_cycle_span_degrees is None:
            return True
        if not self.peaks or not self.valleys:
            return False
        span = abs(float(self.peaks[-1]) - float(self.valleys[-1]))
        return span >= float(self.min_cycle_span_degrees)

    def _maybe_lock_calibration(self) -> None:
        if not self.self_calibration_enabled:
            return
        if self._calibrated:
            return
        if self.rep_count < self.calibration_reps:
            return
        stats = self._calibration_stats()
        certainty = float(stats.get("certainty") or 0.0)
        force_at = self.calibration_reps + self.calibration_force_extra_reps
        # REP_CALIBRATION_CERTAINTY=0 disables certainty gate (lock on min reps only).
        certainty_ok = self.calibration_certainty <= 0 or certainty >= self.calibration_certainty
        force_ok = self.rep_count >= force_at
        if certainty_ok or force_ok:
            self._calibrated = True
            self._calibrated_avg_peak = float(stats["avgPeak"]) if stats.get("avgPeak") is not None else None
            self._calibrated_avg_valley = float(stats["avgValley"]) if stats.get("avgValley") is not None else None

    def _pass_through_deadband(self, raw_value: float) -> float:
        """Hold previous angle when frame-to-frame change is below threshold; else accept new sample."""
        if self.delta_deadband_degrees <= 0:
            self._last_debanded_pass = raw_value
            return raw_value
        if self._last_debanded_pass is None:
            self._last_debanded_pass = raw_value
            return raw_value
        if abs(raw_value - self._last_debanded_pass) < self.delta_deadband_degrees:
            return self._last_debanded_pass
        self._last_debanded_pass = raw_value
        return raw_value

    def _update_rolling_range(self) -> None:
        if self.smoothed_value is None:
            self._last_rolling_range = 0.0
            self._last_range_gate_open = self.min_range_gate_degrees <= 0
            return
        self._value_window.append(self.smoothed_value)
        spread = _rolling_spread_percentile(
            self._value_window,
            self.range_percentile_low,
            self.range_percentile_high,
        )
        self._last_rolling_range = spread
        if self.min_range_gate_degrees <= 0:
            self._last_range_gate_open = True
        elif len(self._value_window) < self.range_min_samples:
            self._last_range_gate_open = False
        else:
            self._last_range_gate_open = spread >= self.min_range_gate_degrees

    def _range_gate_allows_rep_recording(self) -> bool:
        return self._last_range_gate_open

    def _record_peak_on_reversal(
        self,
        timestamp_ms: float,
    ) -> tuple[Optional[float], bool, Optional[float], Optional[str]]:
        """Append a peak at end of GOING_UP; may increment rep_count.

        Returns (counted_peak, rep_completed, reversal_peak, block_reason). The
        reversal value is exposed even when old calibration margins reject the
        rep, so recalibration can still see strong new motion.
        """
        if (
            self._last_event_timestamp_ms is not None
            and (timestamp_ms - self._last_event_timestamp_ms) < self.min_peak_distance_ms
        ):
            self._instr_emit(
                {
                    "event": "rep_block",
                    "kind": "peak",
                    "reason": "min_peak_distance_block",
                    "timestamp_ms": timestamp_ms,
                    "last_event_timestamp_ms": self._last_event_timestamp_ms,
                    "min_peak_distance_ms": self.min_peak_distance_ms,
                }
            )
            return None, False, None, "min_peak_distance_block"
        if not self._calibrated:
            within_margin = True
        else:
            rom = self._calibrated_rom()
            within_margin = (
                self._calibrated_avg_peak is not None
                and rom > 0
                and self.current_peak_value >= self._calibrated_avg_peak - self.peak_margin_pct * rom
            )
        gate_ok = self._range_gate_allows_rep_recording()
        allow_record_while_gate_closed = (
            self.self_calibration_enabled and (not self._calibrated) and (not gate_ok)
        )
        if not (within_margin and (gate_ok or allow_record_while_gate_closed)):
            if not within_margin:
                reason = "margin_fail"
            else:
                reason = "range_gate_closed"
            self._instr_emit(
                {
                    "event": "rep_block",
                    "kind": "peak",
                    "reason": reason,
                    "within_margin": within_margin,
                    "gate_ok": gate_ok,
                    "allow_record_while_gate_closed": allow_record_while_gate_closed,
                    "calibrated": self._calibrated,
                    "rolling_range": self._last_rolling_range,
                }
            )
            reversal_peak = self.current_peak_value if reason == "margin_fail" and gate_ok else None
            return None, False, reversal_peak, reason
        detected_peak = self.current_peak_value
        self.peaks.append(self.current_peak_value)
        self.peak_frame_ids.append(self.current_peak_frame_id)
        self._last_event_timestamp_ms = timestamp_ms
        new_rep_count = min(len(self.peaks), len(self.valleys))
        rep_completed = False
        span_ok = self._cycle_span_allows_rep() if new_rep_count > self.rep_count else True
        if new_rep_count > self.rep_count and gate_ok and span_ok:
            self.rep_count = new_rep_count
            rep_completed = True
            self._instr_emit(
                {
                    "event": "rep_increment",
                    "kind": "peak",
                    "rep_count": self.rep_count,
                    "peak_value": float(detected_peak) if detected_peak is not None else None,
                    "rolling_range": self._last_rolling_range,
                    "range_gate_open": gate_ok,
                }
            )
        elif new_rep_count > self.rep_count:
            reason = "cycle_span_too_small" if gate_ok and not span_ok else "range_gate_closed"
            self._instr_emit(
                {
                    "event": "rep_block",
                    "kind": "peak",
                    "reason": reason,
                    "rep_count_after_extrema": new_rep_count,
                    "rep_count": self.rep_count,
                }
            )
        else:
            self._instr_emit(
                {
                    "event": "rep_block",
                    "kind": "peak",
                    "reason": "not_rep_would_increment",
                    "rep_count_after_extrema": new_rep_count,
                    "rep_count": self.rep_count,
                }
            )
        self._maybe_lock_calibration()
        return detected_peak, rep_completed, detected_peak, None

    def _record_valley_on_reversal(
        self,
        timestamp_ms: float,
    ) -> tuple[Optional[float], bool, Optional[float], Optional[str]]:
        """Append a valley at end of GOING_DOWN; may increment rep_count.

        Returns (counted_valley, rep_completed, reversal_valley, block_reason).
        """
        if (
            self._last_event_timestamp_ms is not None
            and (timestamp_ms - self._last_event_timestamp_ms) < self.min_peak_distance_ms
        ):
            self._instr_emit(
                {
                    "event": "rep_block",
                    "kind": "valley",
                    "reason": "min_peak_distance_block",
                    "timestamp_ms": timestamp_ms,
                    "last_event_timestamp_ms": self._last_event_timestamp_ms,
                    "min_peak_distance_ms": self.min_peak_distance_ms,
                }
            )
            return None, False, None, "min_peak_distance_block"
        if not self._calibrated:
            within_margin = True
        else:
            rom = self._calibrated_rom()
            within_margin = (
                self._calibrated_avg_valley is not None
                and rom > 0
                and self.current_valley_value <= self._calibrated_avg_valley + self.valley_margin_pct * rom
            )
        gate_ok = self._range_gate_allows_rep_recording()
        allow_record_while_gate_closed = (
            self.self_calibration_enabled and (not self._calibrated) and (not gate_ok)
        )
        if not (within_margin and (gate_ok or allow_record_while_gate_closed)):
            if not within_margin:
                reason = "margin_fail"
            else:
                reason = "range_gate_closed"
            self._instr_emit(
                {
                    "event": "rep_block",
                    "kind": "valley",
                    "reason": reason,
                    "within_margin": within_margin,
                    "gate_ok": gate_ok,
                    "allow_record_while_gate_closed": allow_record_while_gate_closed,
                    "calibrated": self._calibrated,
                    "rolling_range": self._last_rolling_range,
                }
            )
            reversal_valley = self.current_valley_value if reason == "margin_fail" and gate_ok else None
            return None, False, reversal_valley, reason
        detected_valley = self.current_valley_value
        self.valleys.append(self.current_valley_value)
        self.valley_frame_ids.append(self.current_valley_frame_id)
        self._last_event_timestamp_ms = timestamp_ms
        new_rep_count = min(len(self.peaks), len(self.valleys))
        rep_completed = False
        span_ok = self._cycle_span_allows_rep() if new_rep_count > self.rep_count else True
        if new_rep_count > self.rep_count and gate_ok and span_ok:
            self.rep_count = new_rep_count
            rep_completed = True
            self._instr_emit(
                {
                    "event": "rep_increment",
                    "kind": "valley",
                    "rep_count": self.rep_count,
                    "valley_value": float(detected_valley) if detected_valley is not None else None,
                    "rolling_range": self._last_rolling_range,
                    "range_gate_open": gate_ok,
                }
            )
        elif new_rep_count > self.rep_count:
            reason = "cycle_span_too_small" if gate_ok and not span_ok else "range_gate_closed"
            self._instr_emit(
                {
                    "event": "rep_block",
                    "kind": "valley",
                    "reason": reason,
                    "rep_count_after_extrema": new_rep_count,
                    "rep_count": self.rep_count,
                }
            )
        else:
            self._instr_emit(
                {
                    "event": "rep_block",
                    "kind": "valley",
                    "reason": "not_rep_would_increment",
                    "rep_count_after_extrema": new_rep_count,
                    "rep_count": self.rep_count,
                }
            )
        self._maybe_lock_calibration()
        return detected_valley, rep_completed, detected_valley, None

    def update(
        self,
        raw_value: Optional[float],
        *,
        timestamp_ms: float,
        frame_id: Optional[str] = None,
    ) -> dict[str, Any]:
        ts = _validate_timestamp_ms(timestamp_ms)
        if self._last_timestamp_ms is not None and ts < self._last_timestamp_ms:
            raise ValueError(
                f"timestamp_ms must be non-decreasing: got {ts} < {self._last_timestamp_ms}"
            )
        self._last_timestamp_ms = ts
        fid = (frame_id or "").strip() or None
        if raw_value is None:
            self._last_debanded_pass = None
            stats = self._calibration_stats()
            return {
                "repCompleted": False,
                "peak": None,
                "valley": None,
                "rawValue": None,
                "feedValue": None,
                "smoothedValue": self.smoothed_value,
                "state": self.state,
                "repCount": self.rep_count,
                "rollingRange": self._last_rolling_range,
                "rangeGateOpen": self._last_range_gate_open,
                "calibrationComplete": self._calibrated,
                "calibrationTargetReps": self.calibration_reps,
                "calibrationCertainty": float(stats.get("certainty") or 0.0),
                "calibrationCertaintyTarget": self.calibration_certainty,
            }

        feed = self._pass_through_deadband(raw_value)
        prev_state = self.state
        self.frame_count += 1
        if self.smoothed_value is None:
            self.smoothed_value = feed
        else:
            self.smoothed_value = (
                self.smoothing_factor * feed
                + (1 - self.smoothing_factor) * self.smoothed_value
            )
        self._update_rolling_range()

        rep_completed = False
        detected_peak = None
        detected_valley = None
        reversal_peak = None
        reversal_valley = None
        reversal_block_reason = None

        if self.state == PEAK_STATE_NEUTRAL:
            if self.current_peak_value is None or self.current_valley_value is None:
                self.current_peak_value = self.smoothed_value
                self.current_valley_value = self.smoothed_value
                self.current_peak_frame_id = fid
                self.current_valley_frame_id = fid
            self.neutral_frame_count += 1
            if self.neutral_frame_count > 30:
                drift = 0.05
                self.current_peak_value = (1 - drift) * self.current_peak_value + drift * self.smoothed_value
                self.current_valley_value = (1 - drift) * self.current_valley_value + drift * self.smoothed_value
            if self.smoothed_value > self.current_peak_value + self.hysteresis:
                self.state = PEAK_STATE_GOING_UP
                self.current_peak_value = self.smoothed_value
                self.current_peak_frame_id = fid
                self.neutral_frame_count = 0
            elif self.smoothed_value < self.current_valley_value - self.hysteresis:
                self.state = PEAK_STATE_GOING_DOWN
                self.current_valley_value = self.smoothed_value
                self.current_valley_frame_id = fid
                self.neutral_frame_count = 0

        elif self.state == PEAK_STATE_GOING_UP:
            if self.smoothed_value > self.current_peak_value:
                self.current_peak_value = self.smoothed_value
                self.current_peak_frame_id = fid
            elif self.smoothed_value < self.current_peak_value - self.hysteresis:
                dp, rc, rp, block_reason = self._record_peak_on_reversal(ts)
                if dp is not None:
                    detected_peak = dp
                if rp is not None:
                    reversal_peak = rp
                if block_reason is not None:
                    reversal_block_reason = block_reason
                if rc:
                    rep_completed = True
                self.state = PEAK_STATE_GOING_DOWN
                self.current_valley_value = self.smoothed_value
                self.current_valley_frame_id = fid

        elif self.state == PEAK_STATE_GOING_DOWN:
            if self.smoothed_value < self.current_valley_value:
                self.current_valley_value = self.smoothed_value
                self.current_valley_frame_id = fid
            elif self.smoothed_value > self.current_valley_value + self.hysteresis:
                dv, rc, rv, block_reason = self._record_valley_on_reversal(ts)
                if dv is not None:
                    detected_valley = dv
                if rv is not None:
                    reversal_valley = rv
                if block_reason is not None:
                    reversal_block_reason = block_reason
                if rc:
                    rep_completed = True
                self.state = PEAK_STATE_GOING_UP
                self.current_peak_value = self.smoothed_value
                self.current_peak_frame_id = fid

        if prev_state != self.state:
            self._instr_emit(
                {
                    "event": "state_transition",
                    "from_state": prev_state,
                    "to_state": self.state,
                    "frame_count": self.frame_count,
                }
            )

        stats = self._calibration_stats()
        return {
            "repCompleted": rep_completed,
            "peak": detected_peak,
            "valley": detected_valley,
            "reversalPeak": reversal_peak,
            "reversalValley": reversal_valley,
            "reversalBlockReason": reversal_block_reason,
            "rawValue": float(raw_value),
            "feedValue": float(feed),
            "smoothedValue": self.smoothed_value,
            "state": self.state,
            "repCount": self.rep_count,
            "rollingRange": self._last_rolling_range,
            "rangeGateOpen": self._last_range_gate_open,
            "calibrationComplete": self._calibrated,
            "calibrationTargetReps": self.calibration_reps,
            "calibrationCertainty": float(stats.get("certainty") or 0.0),
            "calibrationCertaintyTarget": self.calibration_certainty,
        }

    def get_rep_count(self) -> int:
        return self.rep_count

    def get_peaks(self) -> list[float]:
        return list(self.peaks)

    def get_valleys(self) -> list[float]:
        return list(self.valleys)

    def get_extremes(self) -> dict[str, Optional[float]]:
        return {
            "minPeak": min(self.peaks) if self.peaks else None,
            "maxPeak": max(self.peaks) if self.peaks else None,
            "minValley": min(self.valleys) if self.valleys else None,
            "maxValley": max(self.valleys) if self.valleys else None,
        }

    def reset(self) -> None:
        self.state = PEAK_STATE_NEUTRAL
        self.smoothed_value = None
        self.frame_count = 0
        self.rep_count = 0
        self.neutral_frame_count = 0
        self.peaks.clear()
        self.valleys.clear()
        self._calibration_cache = None
        self.peak_frame_ids.clear()
        self.valley_frame_ids.clear()
        self.current_peak_value = None
        self.current_valley_value = None
        self.current_peak_frame_id = None
        self.current_valley_frame_id = None
        self._value_window.clear()
        self._last_rolling_range = 0.0
        self._last_range_gate_open = self.min_range_gate_degrees <= 0
        self._last_debanded_pass = None
        self._calibrated = False
        self._calibrated_avg_peak = None
        self._calibrated_avg_valley = None
        self._last_event_timestamp_ms = None
        self._last_timestamp_ms = None
        self._instrumentation_events.clear()

    def reset_calibration_preserve_reps(self) -> None:
        self.state = PEAK_STATE_NEUTRAL
        self.smoothed_value = None
        self.neutral_frame_count = 0
        self.peaks.clear()
        self.valleys.clear()
        self._calibration_cache = None
        self.peak_frame_ids.clear()
        self.valley_frame_ids.clear()
        self.current_peak_value = None
        self.current_valley_value = None
        self.current_peak_frame_id = None
        self.current_valley_frame_id = None
        self._value_window.clear()
        self._last_rolling_range = 0.0
        self._last_range_gate_open = self.min_range_gate_degrees <= 0
        self._last_debanded_pass = None
        self._calibrated = False
        self._calibrated_avg_peak = None
        self._calibrated_avg_valley = None
        self._last_event_timestamp_ms = None
        self._instrumentation_events.clear()

    def _locked_calibration(self) -> tuple[bool, Optional[float], Optional[float]]:
        return self._calibrated, self._calibrated_avg_peak, self._calibrated_avg_valley

    def get_state(self) -> dict[str, Any]:
        return {
            "state": self.state,
            "smoothedValue": self.smoothed_value,
            "frameCount": self.frame_count,
            "repCount": self.rep_count,
            "currentPeakValue": self.current_peak_value,
            "currentValleyValue": self.current_valley_value,
            "currentPeakFrameId": self.current_peak_frame_id,
            "currentValleyFrameId": self.current_valley_frame_id,
            "peakFrameIds": list(self.peak_frame_ids),
            "valleyFrameIds": list(self.valley_frame_ids),
            "calibrationComplete": self._calibrated,
            "calibrationTargetReps": self.calibration_reps,
            "calibrationCertainty": float(self._calibration_stats().get("certainty") or 0.0),
            "calibrationCertaintyTarget": self.calibration_certainty,
            "calibratedAvgPeak": self._calibrated_avg_peak,
            "calibratedAvgValley": self._calibrated_avg_valley,
        }


def create_peak_detector(
    smoothing_factor: float = 0.3,
    hysteresis: float = 3.0,
    min_peak_distance_ms: float = 250.0,
    peak_margin_pct: float = 0.50,
    valley_margin_pct: float = 0.50,
    min_range_gate_degrees: float = 15.0,
    range_window_frames: int = 90,
    range_min_samples: int = 12,
    range_percentile_low: float = 5.0,
    range_percentile_high: float = 95.0,
    delta_deadband_degrees: float = 0.0,
    calibration_reps: int = 3,
    calibration_certainty: float = 0.65,
    calibration_force_extra_reps: int = 2,
) -> PeakDetector:
    return PeakDetector(
        smoothing_factor=smoothing_factor,
        hysteresis=hysteresis,
        min_peak_distance_ms=min_peak_distance_ms,
        peak_margin_pct=peak_margin_pct,
        valley_margin_pct=valley_margin_pct,
        min_range_gate_degrees=min_range_gate_degrees,
        range_window_frames=range_window_frames,
        range_min_samples=range_min_samples,
        range_percentile_low=range_percentile_low,
        range_percentile_high=range_percentile_high,
        delta_deadband_degrees=delta_deadband_degrees,
        calibration_reps=calibration_reps,
        calibration_certainty=calibration_certainty,
        calibration_force_extra_reps=calibration_force_extra_reps,
    )


# -----------------------------------------------------------------------------
# Variance and robust stats
# -----------------------------------------------------------------------------


def smooth_angle_series(values: list[float], window: int = 5) -> list[float]:
    """Light moving average on angle samples to suppress single-frame jitter before variance/range stats."""
    if not values:
        return []
    if len(values) < 2 or window <= 1:
        return list(values)
    w = min(window, len(values))
    half = w // 2
    out: list[float] = []
    for i in range(len(values)):
        lo = max(0, i - half)
        hi = min(len(values), lo + w)
        lo = max(0, hi - w)
        chunk = values[lo:hi]
        out.append(sum(chunk) / len(chunk))
    return out


def _variance_from_mean(values: list[float], mean: float) -> float:
    return sum((v - mean) ** 2 for v in values) / len(values)


def calculate_variance(values: list[float]) -> dict[str, float]:
    if not values:
        return {"mean": 0.0, "variance": 0.0, "stdDev": 0.0}
    n = len(values)
    mean = sum(values) / n
    variance = _variance_from_mean(values, mean)
    std_dev = math.sqrt(variance)
    return {"mean": mean, "variance": variance, "stdDev": std_dev}


def compute_robust_variance(values: list[float]) -> dict[str, Any]:
    if not values:
        return {"mean": 0.0, "variance": 0.0, "stdDev": 0.0, "filteredCount": 0, "outlierCount": 0}
    if len(values) < 4:
        out = calculate_variance(values)
        out["filteredCount"] = len(values)
        out["outlierCount"] = 0
        return out
    sorted_vals = sorted(values)
    q1_idx = int(len(sorted_vals) * 0.25)
    q3_idx = int(len(sorted_vals) * 0.75)
    q1, q3 = sorted_vals[q1_idx], sorted_vals[q3_idx]
    iqr = max(q3 - q1, 1e-6)
    lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    filtered = [v for v in values if lo <= v <= hi]
    if len(filtered) < 2:
        out = calculate_variance(values)
        out["filteredCount"] = len(values)
        out["outlierCount"] = 0
        return out
    mean = sum(filtered) / len(filtered)
    variance = sum((v - mean) ** 2 for v in filtered) / len(filtered)
    std_dev = math.sqrt(variance)
    return {
        "mean": mean,
        "variance": variance,
        "stdDev": std_dev,
        "filteredCount": len(filtered),
        "outlierCount": len(values) - len(filtered),
    }


def compute_consistent_variance_score(
    values: list[float],
    min_window_size: int = 12,
) -> dict[str, Any]:
    if not values or len(values) < min_window_size * 2:
        return {"medianWindowVariance": 0.0, "activeWindowCount": 0, "windowVariances": []}
    num_windows = min(4, max(2, len(values) // min_window_size))
    window_size = len(values) // num_windows
    window_variances = []
    for i in range(num_windows):
        start = i * window_size
        end = len(values) if i == num_windows - 1 else start + window_size
        window = values[start:end]
        if len(window) < 5:
            continue
        window_variances.append(_variance_from_mean(window, sum(window) / len(window)))
    if not window_variances:
        return {"medianWindowVariance": 0.0, "activeWindowCount": 0, "windowVariances": []}
    sorted_wv = sorted(window_variances)
    mid = len(sorted_wv) // 2
    median_var = (sorted_wv[mid - 1] + sorted_wv[mid]) / 2 if len(sorted_wv) % 2 == 0 else sorted_wv[mid]
    active_count = sum(1 for v in window_variances if v >= MIN_VARIANCE_THRESHOLD)
    return {
        "medianWindowVariance": median_var,
        "activeWindowCount": active_count,
        "windowVariances": window_variances,
    }


def get_average_confidence_for_landmarks(
    frame_buffer: list[list[dict]],
    landmark_indices: list[int],
) -> float:
    if not frame_buffer or not landmark_indices:
        return 0.0
    total, count = 0.0, 0
    for landmarks in frame_buffer:
        if not landmarks:
            continue
        for idx in landmark_indices:
            if idx >= len(landmarks):
                continue
            p = landmarks[idx]
            if p and isinstance(p.get("confidence"), (int, float)):
                total += float(p["confidence"])
                count += 1
    return total / count if count else 0.0


def get_min_confidence_for_landmarks(
    landmarks: list[dict],
    landmark_indices: list[int],
) -> Optional[float]:
    if not landmarks or not landmark_indices:
        return None
    min_conf = 1.0
    for idx in landmark_indices:
        if idx >= len(landmarks):
            return None
        p = landmarks[idx]
        if not p:
            return None
        c = float(p["confidence"]) if isinstance(p.get("confidence"), (int, float)) else 1.0
        min_conf = min(min_conf, c)
    return min_conf
