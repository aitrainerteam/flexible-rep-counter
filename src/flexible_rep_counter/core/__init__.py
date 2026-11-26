"""Core rep engine: geometry, peak detection, variance selection, pose filters."""

from importlib import import_module

from flexible_rep_counter.core.math_engine import (
    PeakDetector,
    calculate_angle,
    calculate_from_type,
    create_peak_detector,
    replay_angle_series_on_peak_detector,
)
from flexible_rep_counter.core.pose_filters import PoseFilterPipeline

# These modules load FLEXIBLE_REP_COUNTER_CONFIG on import; 3D-only consumers must not need it.
_SETTINGS_BACKED_EXPORTS = {
    "COMMON_ANGLES": "flexible_rep_counter.core.variance_angle_selector",
    "HandoffDecision": "flexible_rep_counter.core.recalibration_confidence",
    "JointMotionState": "flexible_rep_counter.core.recalibration_confidence",
    "JointRecalibrationScore": "flexible_rep_counter.core.recalibration_confidence",
    "get_default_tuning_params": "flexible_rep_counter.core.settings",
}

__all__ = [
    "COMMON_ANGLES",
    "HandoffDecision",
    "JointMotionState",
    "JointRecalibrationScore",
    "PeakDetector",
    "PoseFilterPipeline",
    "calculate_angle",
    "calculate_from_type",
    "create_peak_detector",
    "get_default_tuning_params",
    "replay_angle_series_on_peak_detector",
]


def __getattr__(name: str):
    module = _SETTINGS_BACKED_EXPORTS.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return getattr(import_module(module), name)
