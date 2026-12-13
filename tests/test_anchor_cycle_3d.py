"""Anchor-cycle and 3D posture signals. No exercise names."""
from __future__ import annotations

import math
from pathlib import Path

import pytest

from flexible_rep_counter import (
    AngleRepCounterSession,
    AngleSample,
    calculate_signed_torso_pitch_3d,
    calculate_vertical_pitch_3d,
)
from flexible_rep_counter.core.settings_3d import load_3d_config
from flexible_rep_counter.anchor_counter import AnchorCycleCounter


def _pitch_frame(neck):
    return {"Pelvis": [0.0, 0.0, 0.0], "Neck": list(neck)}


def _rule():
    return {
        "mode": "anchors",
        "min_dwell_ms": 0,
        "anchors": [
            {
                "id": "upright",
                "label": "Upright",
                "combine": "all",
                "conditions": [{
                    "key": "TORSO_PITCH",
                    "type": "vertical_pitch_3d",
                    "joints": ["Pelvis", "Neck"],
                    "op": "lte",
                    "threshold": 30,
                }],
            },
            {
                "id": "horizontal",
                "label": "Horizontal",
                "combine": "all",
                "conditions": [{
                    "key": "TORSO_PITCH",
                    "type": "vertical_pitch_3d",
                    "joints": ["Pelvis", "Neck"],
                    "op": "gte",
                    "threshold": 60,
                }],
            },
        ],
    }


def test_vertical_and_signed_pitch_match_the_camera_frame():
    assert calculate_vertical_pitch_3d([0, 0, 0], [0, -1, 0]) == pytest.approx(0.0)
    assert calculate_vertical_pitch_3d([0, 0, 0], [0, 0, 1]) == pytest.approx(90.0)
    assert calculate_vertical_pitch_3d([0, 0, 0], [0, 1, 0]) == pytest.approx(180.0)
    torso = {
        "Pelvis": [0, 0, 0],
        "Neck": [0, -1, 0],
        "L_Shoulder": [-1, -0.2, 0],
        "R_Shoulder": [1, -0.2, 0],
    }
    origin = [-1, -0.2, 0]
    assert calculate_signed_torso_pitch_3d(origin, [-1, 0.8, 0], torso) == pytest.approx(0.0, abs=1e-6)
    assert calculate_signed_torso_pitch_3d(origin, [-1, -0.2, 1], torso) == pytest.approx(90.0)
    assert calculate_signed_torso_pitch_3d(origin, [-1, -0.2, -1], torso) == pytest.approx(-90.0)


def _run(frames):
    counter = AnchorCycleCounter(_rule())
    last = None
    for i, neck in enumerate(frames):
        last = counter.update(_pitch_frame(neck), (i + 1) * 100)
    return last


def test_anchor_cycle_is_start_order_independent():
    assert _run([[0, -1, 0], [0, 0, 1], [0, -1, 0]])["rep_count"] == 1
    assert _run([[0, 0, 1], [0, -1, 0], [0, 0, 1]])["rep_count"] == 1


def test_three_anchor_orders_and_skipped_anchor():
    rule = _rule()
    rule["anchors"][1]["conditions"][0] = {
        "key": "TORSO_PITCH",
        "type": "vertical_pitch_3d",
        "joints": ["Pelvis", "Neck"],
        "op": "between",
        "min": 60,
        "max": 120,
    }
    rule["anchors"].append({
        "id": "inverted",
        "combine": "all",
        "conditions": [{
            "key": "TORSO_PITCH",
            "type": "vertical_pitch_3d",
            "joints": ["Pelvis", "Neck"],
            "op": "gte",
            "threshold": 150,
        }],
    })
    poses = {"upright": [0, -1, 0], "horizontal": [0, 0, 1], "inverted": [0, 1, 0]}

    def run(order):
        counter = AnchorCycleCounter(rule, ema_alpha=1.0)
        last = None
        for i, name in enumerate(order):
            last = counter.update(_pitch_frame(poses[name]), (i + 1) * 100)
        return last

    assert run(["upright", "inverted", "horizontal", "upright"])["rep_count"] == 1
    assert run(["horizontal", "upright", "inverted", "horizontal"])["rep_count"] == 1
    skipped = run(["upright", "horizontal", "upright"])
    assert skipped["rep_count"] == 0
    assert skipped["rejected_count"] == 1
    assert skipped["events"][-1]["reason"] == "incomplete_cycle"


def test_overlap_is_ignored_and_dwell_is_wall_clock():
    overlap = _rule()
    overlap["anchors"][0]["conditions"][0]["threshold"] = 100
    overlap["anchors"][1]["conditions"][0]["threshold"] = 20
    ambiguous = AnchorCycleCounter(overlap)
    assert ambiguous.update(_pitch_frame([0, 0, 1]), 100)["events"] == []

    rule = _rule()
    rule["min_dwell_ms"] = 250
    counter = AnchorCycleCounter(rule)
    assert counter.update(_pitch_frame([0, -1, 0]), 200)["events"] == []
    assert counter.update(_pitch_frame([0, -1, 0]), 450)["events"][0]["type"] == "anchor"


def _elbow_condition(side: str, op: str, threshold: float) -> dict:
    prefix = "L" if side == "LEFT" else "R"
    return {
        "key": f"{side}_ELBOW",
        "type": "angle_3_point",
        "joints": [f"{prefix}_Shoulder", f"{prefix}_Elbow", f"{prefix}_Wrist"],
        "op": op,
        "threshold": threshold,
    }


def _or_elbow_rule():
    return {
        "mode": "anchors",
        "min_dwell_ms": 0,
        "anchors": [
            {
                "id": "straight",
                "options": [
                    {"id": "option_a", "combine": "all", "conditions": [_elbow_condition("LEFT", "gte", 150)]},
                    {"id": "option_b", "combine": "all", "conditions": [_elbow_condition("RIGHT", "gte", 150)]},
                ],
            },
            {
                "id": "bent",
                "options": [
                    {"id": "option_a", "combine": "all", "conditions": [_elbow_condition("LEFT", "lte", 110)]},
                    {"id": "option_b", "combine": "all", "conditions": [_elbow_condition("RIGHT", "lte", 110)]},
                ],
            },
        ],
    }


def _one_arm_frame(side: str, bent: bool) -> dict:
    prefix = "L" if side == "LEFT" else "R"
    return {
        f"{prefix}_Shoulder": [0.0, 0.0, 0.0],
        f"{prefix}_Elbow": [1.0, 0.0, 0.0],
        f"{prefix}_Wrist": [1.0, 1.0, 0.0] if bent else [2.0, 0.0, 0.0],
    }


def test_anchor_or_options_count_when_only_one_side_is_visible():
    counter = AnchorCycleCounter(_or_elbow_rule(), ema_alpha=1.0)
    last = None
    for i, bent in enumerate([False, True, False]):
        last = counter.update(_one_arm_frame("RIGHT", bent), (i + 1) * 100)
    assert last["rep_count"] == 1


def test_anchor_or_options_reject_flat_fields_on_the_same_anchor():
    rule = _or_elbow_rule()
    rule["anchors"][0]["combine"] = "all"
    rule["anchors"][0]["conditions"] = [_elbow_condition("LEFT", "gte", 150)]
    with pytest.raises(ValueError, match="belong inside each option"):
        AnchorCycleCounter(rule)


def test_two_anchor_near_miss_is_rejected():
    rule = _rule()
    rule["anchors"][1]["conditions"].append({
        "key": "FULL_BODY_PITCH",
        "type": "vertical_pitch_3d",
        "joints": ["L_Ankle", "R_Ankle", "Neck"],
        "op": "gte",
        "threshold": 70,
    })
    counter = AnchorCycleCounter(rule)
    counter.update(_pitch_frame([0, -1, 0]), 100)
    partial = _pitch_frame([0, 0, 1])
    partial["L_Ankle"] = [0, 1, 0]
    partial["R_Ankle"] = [0.2, 1, 0]
    counter.update(partial, 200)
    back = counter.update(_pitch_frame([0, -1, 0]), 300)
    assert back["rep_count"] == 0
    assert back["rejected_count"] == 1


def _elbow_rule_with_gates():
    gate = {
        "key": "TORSO_PITCH",
        "type": "vertical_pitch_3d",
        "joints": ["Pelvis", "Neck"],
        "op": "gte",
        "threshold": 55,
    }
    elbow = {"key": "LEFT_ELBOW", "type": "angle_3_point", "joints": ["L_Shoulder", "L_Elbow", "L_Wrist"]}
    return {
        "mode": "anchors",
        "min_dwell_ms": 0,
        "anchors": [
            {"id": "straight", "combine": "all", "conditions": [{**elbow, "op": "gte", "threshold": 150}], "posture_gates": [gate]},
            {"id": "bent", "combine": "all", "conditions": [{**elbow, "op": "lte", "threshold": 110}], "posture_gates": [gate]},
        ],
    }


def _elbow_frame(bent, neck):
    return {
        **_pitch_frame(neck),
        "L_Shoulder": [0.0, 0.0, 0.0],
        "L_Elbow": [1.0, 0.0, 0.0],
        "L_Wrist": [1.0, 1.0, 0.0] if bent else [2.0, 0.0, 0.0],
    }


def test_anchor_posture_gates_must_hold_for_a_step_to_match():
    def run(neck):
        counter = AnchorCycleCounter(_elbow_rule_with_gates(), ema_alpha=1.0)
        last = None
        for i, bent in enumerate([False, True, False]):
            last = counter.update(_elbow_frame(bent, neck), (i + 1) * 100)
        return last

    assert run([0, -1, 0])["rep_count"] == 0
    assert run([0, 0, 1])["rep_count"] == 1


def test_anchor_posture_gate_fails_when_its_joints_are_missing():
    counter = AnchorCycleCounter(_elbow_rule_with_gates(), ema_alpha=1.0)
    counter.update(_elbow_frame(False, [0, 0, 1]), 100)
    hidden = _elbow_frame(True, [0, 0, 1])
    del hidden["Neck"]
    counter.update(hidden, 200)
    assert counter.update(_elbow_frame(False, [0, 0, 1]), 300)["rep_count"] == 0


def test_posture_gates_are_torso_pitch_only():
    rule = _elbow_rule_with_gates()
    rule["anchors"][0]["posture_gates"] = [{
        "key": "LEFT_HIP",
        "type": "angle_3_point",
        "joints": ["L_Shoulder", "L_Hip", "L_Knee"],
        "op": "gte",
        "threshold": 150,
    }]
    with pytest.raises(ValueError, match="vertical_pitch_3d"):
        AnchorCycleCounter(rule)


def test_signed_swing_cycle_counts_one_up_and_down():
    torso = {
        "Pelvis": [0.0, 0.0, 0.0],
        "Neck": [0.0, -1.0, 0.0],
        "L_Shoulder": [-1.0, -0.2, 0.0],
        "R_Shoulder": [1.0, -0.2, 0.0],
    }
    rule = {
        "mode": "anchors",
        "min_dwell_ms": 0,
        "anchors": [
            {
                "id": "down",
                "combine": "all",
                "conditions": [{
                    "key": "LEFT_ARM_SWING",
                    "type": "signed_torso_pitch_3d",
                    "joints": ["L_Shoulder", "L_Elbow"],
                    "op": "lte",
                    "threshold": 20,
                }],
            },
            {
                "id": "forward",
                "combine": "all",
                "conditions": [{
                    "key": "LEFT_ARM_SWING",
                    "type": "signed_torso_pitch_3d",
                    "joints": ["L_Shoulder", "L_Elbow"],
                    "op": "gte",
                    "threshold": 60,
                }],
            },
        ],
    }
    elbows = [[-1, 0.8, 0], [-1, -0.2, 1], [-1, 0.8, 0]]
    counter = AnchorCycleCounter(rule)
    last = None
    for i, elbow in enumerate(elbows):
        frame = {**torso, "L_Elbow": elbow}
        last = counter.update(frame, (i + 1) * 100)
    assert last["rep_count"] == 1


@pytest.fixture
def fast_cfg(tmp_path: Path):
    src = Path(__file__).resolve().parents[1] / "configs" / "nlf_3d.toml"
    text = src.read_text(encoding="utf-8")
    text = text.replace("min_sec = 1.6", "min_sec = 0.3")
    text = text.replace("min_frames = 24", "min_frames = 10")
    dest = tmp_path / "nlf_3d.toml"
    dest.write_text(text, encoding="utf-8")
    return load_3d_config(dest)


def test_session_anchor_mode_sets_combined_reps():
    session = AngleRepCounterSession(anchor_rule=_rule())
    frames = [[0, -1, 0], [0, 0, 1], [0, -1, 0]]
    last = None
    for i, neck in enumerate(frames):
        last = session.process_frame({}, timestamp_ms=(i + 1) * 100, joints3d=_pitch_frame(neck))
    assert last is not None
    assert last.reps == 1
    assert session.is_anchor
    assert session._combined_reps == 1
    with pytest.raises(ValueError, match="joints3d"):
        session.process_frame({}, timestamp_ms=10_000)


def test_posture_gate_rejects_upright_motion(fast_cfg):
    gate = [{
        "key": "TORSO_PITCH",
        "type": "vertical_pitch_3d",
        "joints": ["Pelvis", "Neck"],
        "op": "gte",
        "threshold": 55,
    }]
    upright = {"Pelvis": [0.0, 0.0, 0.0], "Neck": [0.0, -1.0, 0.0]}
    horizontal = {"Pelvis": [0.0, 0.0, 0.0], "Neck": [0.0, 0.0, 1.0]}

    def swing(joints):
        session = AngleRepCounterSession(
            fast_cfg,
            pinned_min_rom_deg={"left_knee": 40.0},
            combine="any",
            posture_gates=gate,
        )
        last = None
        for i in range(200):
            angle = 100.0 + 50.0 * math.sin(2 * math.pi * i / 20)
            last = session.process_frame(
                {"left_knee": AngleSample(value=angle, evidence="observed")},
                timestamp_ms=i * (1000 / 30),
                joints3d=joints,
            )
        return last

    assert swing(upright).reps == 0
    assert swing(horizontal).reps >= 2
