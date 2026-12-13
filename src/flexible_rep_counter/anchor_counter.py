"""Order-independent anchor-cycle counter. Anatomy and signal names only."""
from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

from flexible_rep_counter.core.math_engine import (
    calculate_signed_torso_pitch_3d,
    calculate_vertical_pitch_3d,
)

SUPPORTED_ANGULAR_TYPES = ("angle_3_point", "vertical_pitch_3d", "signed_torso_pitch_3d")


def _finite(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def _ema(previous: float | None, raw: float, alpha: float) -> float:
    if previous is None:
        return raw
    return alpha * raw + (1.0 - alpha) * previous


def _midpoint(a: Sequence[float], b: Sequence[float]) -> tuple[float, float, float]:
    return ((float(a[0]) + float(b[0])) / 2.0, (float(a[1]) + float(b[1])) / 2.0, (float(a[2]) + float(b[2])) / 2.0)


def metric_value(metric_type: str, joints: Sequence[str], joints3d: Mapping[str, Sequence[float]]) -> float | None:
    points = []
    for name in joints:
        raw = joints3d.get(name)
        if not isinstance(raw, (list, tuple)) or len(raw) < 3:
            return None
        if not all(_finite(v) for v in raw[:3]):
            return None
        points.append(raw)
    if metric_type == "vertical_pitch_3d":
        if len(points) == 2:
            return calculate_vertical_pitch_3d(points[0], points[1])
        if len(points) >= 3:
            return calculate_vertical_pitch_3d(_midpoint(points[0], points[1]), points[2])
        return None
    if metric_type == "signed_torso_pitch_3d":
        if len(points) < 2:
            return None
        return calculate_signed_torso_pitch_3d(points[0], points[1], joints3d)
    if metric_type == "angle_3_point":
        if len(points) < 3:
            return None
        from flexible_rep_counter.core.math_engine import calculate_angle_3d

        try:
            return calculate_angle_3d(points[0], points[1], points[2])
        except ValueError:
            return None
    raise ValueError(f"unsupported angular metric {metric_type!r}")


def condition_met(condition: Mapping[str, Any], value: float | None) -> bool:
    if value is None or not _finite(value):
        return False
    op = condition.get("op")
    if op == "lte":
        return float(value) <= float(condition["threshold"])
    if op == "gte":
        return float(value) >= float(condition["threshold"])
    if op == "between":
        return float(condition["min"]) <= float(value) <= float(condition["max"])
    raise ValueError(f'condition op must be "lte", "gte", or "between", got {op!r}')


def _validate_condition(condition: Mapping[str, Any], label: str) -> None:
    if not isinstance(condition, Mapping):
        raise ValueError(f"{label} must be an object")
    key = condition.get("key")
    if not isinstance(key, str) or not key:
        raise ValueError(f"{label} needs a non-empty string key")
    metric_type = condition.get("type")
    if metric_type not in SUPPORTED_ANGULAR_TYPES:
        raise ValueError(f"{label} type {metric_type!r} is not a supported angular metric")
    joints = condition.get("joints")
    ok = (
        isinstance(joints, list)
        and all(isinstance(j, str) and j for j in joints)
        and (
            (metric_type == "angle_3_point" and len(joints) == 3)
            or (metric_type == "vertical_pitch_3d" and len(joints) in (2, 3))
            or (metric_type == "signed_torso_pitch_3d" and len(joints) == 2)
        )
    )
    if not ok:
        raise ValueError(f"{label} has invalid joints for {metric_type}")
    op = condition.get("op")
    if op in ("lte", "gte"):
        if not _finite(condition.get("threshold")):
            raise ValueError(f"{label} {op} needs a finite threshold")
        return
    if op == "between":
        lo = condition.get("min")
        hi = condition.get("max")
        if not _finite(lo) or not _finite(hi) or float(lo) >= float(hi):
            raise ValueError(f"{label} between needs finite min < max")
        return
    raise ValueError(f'{label} op {op!r} is not lte, gte, or between')


def anchor_options_of(anchor: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    options = anchor.get("options")
    if options is None:
        return [anchor]
    if not isinstance(options, list):
        raise ValueError(f'anchor {anchor.get("id")!r} options must be an array')
    return options


def _validate_option_list(options: Any, label: str) -> None:
    if not isinstance(options, list) or len(options) < 2:
        raise ValueError(f"{label} options must list at least two OR groups")
    ids: set[str] = set()
    for option in options:
        if not isinstance(option, Mapping):
            raise ValueError(f"every {label} option must be an object")
        option_id = option.get("id")
        if not isinstance(option_id, str) or not option_id:
            raise ValueError(f"every {label} option needs a non-empty id")
        if option_id in ids:
            raise ValueError(f"duplicate {label} option id {option_id!r}")
        ids.add(option_id)
        if "options" in option:
            raise ValueError(f'{label} option {option_id!r} cannot nest options')


def _validate_condition_group(group: Mapping[str, Any], label: str) -> None:
    if group.get("combine") not in ("all", "any"):
        raise ValueError(f'{label} combine must be "all" or "any"')
    conditions = group.get("conditions")
    if not isinstance(conditions, list) or not conditions:
        raise ValueError(f"{label} needs at least one condition")
    keys: set[str] = set()
    for condition in conditions:
        _validate_condition(condition, f"{label} condition")
        key = str(condition["key"])
        if key in keys:
            raise ValueError(f"duplicate condition key {key!r} on {label}")
        keys.add(key)
    validate_posture_gates(group.get("posture_gates"))


def validate_anchor_rule(rep_rule: Mapping[str, Any]) -> None:
    if not isinstance(rep_rule, Mapping) or rep_rule.get("mode") != "anchors":
        raise ValueError('anchor rule mode must be "anchors"')
    dwell = rep_rule.get("min_dwell_ms")
    if not _finite(dwell) or float(dwell) < 0:
        raise ValueError(f"min_dwell_ms must be a non-negative finite number, got {dwell!r}")
    anchors = rep_rule.get("anchors")
    if not isinstance(anchors, list) or len(anchors) < 2:
        raise ValueError("anchor rule needs at least two anchors")
    ids: set[str] = set()
    for anchor in anchors:
        if not isinstance(anchor, Mapping):
            raise ValueError("every anchor must be an object")
        anchor_id = anchor.get("id")
        if not isinstance(anchor_id, str) or not anchor_id:
            raise ValueError("every anchor needs a non-empty id")
        if anchor_id in ids:
            raise ValueError(f"duplicate anchor id {anchor_id!r}")
        ids.add(anchor_id)
        if "options" in anchor:
            if "combine" in anchor or "conditions" in anchor:
                raise ValueError(
                    f'anchor {anchor_id!r} has options, so combine/conditions belong inside each option'
                )
            _validate_option_list(anchor.get("options"), f"anchor {anchor_id!r}")
            for option in anchor["options"]:
                _validate_condition_group(option, f'anchor {anchor_id!r} option {option["id"]!r}')
            continue
        _validate_condition_group(anchor, f"anchor {anchor_id!r}")


def validate_posture_gates(gates: Any) -> None:
    """Body-position gates are vertical_pitch_3d conditions."""
    if gates is None:
        return
    if not isinstance(gates, list):
        raise ValueError("posture_gates must be an array")
    keys: set[str] = set()
    for gate in gates:
        _validate_condition(gate, "posture gate")
        if gate["type"] != "vertical_pitch_3d":
            raise ValueError(f"posture gate type {gate['type']!r} must be vertical_pitch_3d")
        key = str(gate["key"])
        if key in keys:
            raise ValueError(f"duplicate posture gate key {key!r}")
        keys.add(key)


def posture_gates_ok(
    gates: Sequence[Mapping[str, Any]] | None,
    joints3d: Mapping[str, Sequence[float]] | None,
    ema_state: dict[str, float | None],
    ema_alpha: float,
) -> bool:
    if not gates:
        return True
    if joints3d is None:
        return False
    for gate in gates:
        raw = metric_value(str(gate["type"]), list(gate["joints"]), joints3d)
        if raw is None:
            return False
        key = str(gate["key"])
        ema_state[key] = _ema(ema_state.get(key), raw, ema_alpha)
        if not condition_met(gate, ema_state[key]):
            return False
    return True


class AnchorCycleCounter:
    """First confirmed anchor is the start. One rep is a full ring back to that anchor.

    An anchor matches when its conditions combine and every one of its posture gates
    is observed on the current frame with its smoothed value meeting the gate.
    """

    def __init__(self, rep_rule: Mapping[str, Any], *, ema_alpha: float = 0.7) -> None:
        validate_anchor_rule(rep_rule)
        if not _finite(ema_alpha) or not (0.0 < float(ema_alpha) <= 1.0):
            raise ValueError(f"ema_alpha must be in (0, 1], got {ema_alpha!r}")
        self.rep_rule = rep_rule
        self.ema_alpha = float(ema_alpha)
        self.anchors = list(rep_rule["anchors"])
        seen: set[str] = set()
        self.metrics: list[dict[str, Any]] = []
        for anchor in self.anchors:
            for group in anchor_options_of(anchor):
                for condition in [*group["conditions"], *(group.get("posture_gates") or [])]:
                    if condition["key"] in seen:
                        continue
                    seen.add(condition["key"])
                    self.metrics.append({**condition, "smoothed": None, "raw": None})
        self._metric_by_key = {str(m["key"]): m for m in self.metrics}
        self.last_timestamp_ms: float | None = None
        self.rep_count = 0
        self.rejected_count = 0
        self.start_anchor_id: str | None = None
        self.cycle_start_ms: float | None = None
        self.visited: set[str] = set()
        self.dwell_id: str | None = None
        self.dwell_start_ms: float | None = None
        self.last_confirmed: str | None = None
        self.can_confirm = True
        self.peak_other_progress = 0.0

    def _values(self, joints3d: Mapping[str, Sequence[float]]) -> dict[str, float | None]:
        values: dict[str, float | None] = {}
        for metric in self.metrics:
            raw = metric_value(str(metric["type"]), list(metric["joints"]), joints3d)
            metric["raw"] = raw
            if raw is None:
                values[str(metric["key"])] = metric["smoothed"]
                continue
            metric["smoothed"] = _ema(metric["smoothed"], raw, self.ema_alpha)
            values[str(metric["key"])] = metric["smoothed"]
        return values

    def _group_matches(self, group: Mapping[str, Any], values: Mapping[str, float | None]) -> bool:
        flags = [condition_met(c, values.get(str(c["key"]))) for c in group["conditions"]]
        if not (all(flags) if group["combine"] == "all" else any(flags)):
            return False
        return all(
            self._metric_by_key[str(g["key"])]["raw"] is not None and condition_met(g, values.get(str(g["key"])))
            for g in group.get("posture_gates") or []
        )

    def _matches(self, anchor: Mapping[str, Any], values: Mapping[str, float | None]) -> bool:
        return any(self._group_matches(group, values) for group in anchor_options_of(anchor))

    def _anchor_progress(self, anchor: Mapping[str, Any], values: Mapping[str, float | None]) -> float:
        best = 0.0
        for group in anchor_options_of(anchor):
            conditions = group["conditions"]
            met = sum(1.0 for condition in conditions if condition_met(condition, values.get(str(condition["key"]))))
            best = max(best, met / len(conditions))
        return best

    def _confirm(self, anchor_id: str, timestamp_ms: float, events: list[dict[str, Any]]) -> None:
        if self.start_anchor_id is None:
            self.start_anchor_id = anchor_id
            self.cycle_start_ms = timestamp_ms
            self.visited.clear()
            self.peak_other_progress = 0.0
            events.append({"type": "anchor", "anchorId": anchor_id, "startMs": timestamp_ms, "endMs": timestamp_ms})
            return
        if anchor_id != self.start_anchor_id:
            self.visited.add(anchor_id)
            events.append({"type": "anchor", "anchorId": anchor_id, "startMs": self.cycle_start_ms, "endMs": timestamp_ms})
            return
        complete = len(self.visited) == len(self.anchors) - 1
        near_miss = len(self.anchors) == 2 and len(self.visited) == 0 and self.peak_other_progress >= 0.5
        if complete:
            self.rep_count += 1
            events.append({"type": "rep", "anchorId": anchor_id, "startMs": self.cycle_start_ms, "endMs": timestamp_ms})
        elif self.visited or near_miss:
            self.rejected_count += 1
            events.append({
                "type": "rejected",
                "anchorId": anchor_id,
                "reason": "incomplete_cycle",
                "startMs": self.cycle_start_ms,
                "endMs": timestamp_ms,
            })
        self.visited.clear()
        self.peak_other_progress = 0.0
        self.cycle_start_ms = timestamp_ms

    def update(self, joints3d: Mapping[str, Sequence[float]], timestamp_ms: float) -> dict[str, Any]:
        if not _finite(timestamp_ms):
            raise ValueError(f"anchor counter needs a numeric timestamp_ms, got {timestamp_ms!r}")
        t = float(timestamp_ms)
        if self.last_timestamp_ms is not None and t <= self.last_timestamp_ms:
            raise ValueError(
                f"anchor counter frames must have increasing timestamp_ms ({t} after {self.last_timestamp_ms})"
            )
        self.last_timestamp_ms = t
        events: list[dict[str, Any]] = []
        values = self._values(joints3d)
        matched = [anchor for anchor in self.anchors if self._matches(anchor, values)]
        if self.start_anchor_id and not self.visited and len(self.anchors) == 2:
            other = next(anchor for anchor in self.anchors if anchor["id"] != self.start_anchor_id)
            progress = self._anchor_progress(other, values)
            if progress > self.peak_other_progress:
                self.peak_other_progress = progress
        if not matched:
            self.dwell_id = None
            self.can_confirm = True
        elif len(matched) > 1:
            self.dwell_id = None
        else:
            anchor_id = str(matched[0]["id"])
            if not self.can_confirm and anchor_id == self.last_confirmed:
                self.dwell_id = None
            else:
                if self.dwell_id != anchor_id:
                    self.dwell_id = anchor_id
                    self.dwell_start_ms = t
                if t - float(self.dwell_start_ms) >= float(self.rep_rule["min_dwell_ms"]):
                    self._confirm(anchor_id, t, events)
                    self.last_confirmed = anchor_id
                    self.can_confirm = False
                    self.dwell_id = None
        return {
            "events": events,
            "rep_count": self.rep_count,
            "rejected_count": self.rejected_count,
        }

    def anchor_states(self) -> dict[str, Any]:
        return {
            "startAnchorId": self.start_anchor_id,
            "visited": list(self.visited),
            "activeAnchorId": self.dwell_id,
            "metrics": [
                {"key": m["key"], "rawValue": m["raw"], "smoothedValue": m["smoothed"]}
                for m in self.metrics
            ],
        }
