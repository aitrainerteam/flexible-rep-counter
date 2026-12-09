"""Importable rep-counter engine and types."""

__version__ = "3.1.0"

from flexible_rep_counter.angle_session import AngleRepCounterSession
from flexible_rep_counter.anchor_counter import AnchorCycleCounter
from flexible_rep_counter.core.math_engine import (
    calculate_angle_3d,
    calculate_signed_torso_pitch_3d,
    calculate_vertical_pitch_3d,
)
from flexible_rep_counter.core.settings_3d import Angle3dConfig, load_3d_config
from flexible_rep_counter.landmark_utils import (
    keypoints_numpy_to_landmarks,
    scale_landmarks_to_display,
)
from flexible_rep_counter.instrumentation import RepInstrumentationSettings
from flexible_rep_counter.types import AngleSample, AngleStepResult, StepResult

__all__ = [
    "__version__",
    "AngleRepCounterSession",
    "AnchorCycleCounter",
    "AngleSample",
    "AngleStepResult",
    "Angle3dConfig",
    "calculate_angle_3d",
    "calculate_signed_torso_pitch_3d",
    "calculate_vertical_pitch_3d",
    "load_3d_config",
    "RepCounterSession",
    "RepInstrumentationSettings",
    "StepResult",
    "keypoints_numpy_to_landmarks",
    "scale_landmarks_to_display",
]


def __getattr__(name: str):
    # Importing the 2D session loads FLEXIBLE_REP_COUNTER_CONFIG; 3D-only consumers must not need it.
    if name == "RepCounterSession":
        from flexible_rep_counter.session import RepCounterSession

        return RepCounterSession
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
