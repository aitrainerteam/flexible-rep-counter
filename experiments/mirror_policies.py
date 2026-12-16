"""Opt-in 3D experiments. Nothing in the installed package imports this module.

Use the automatic selector, detector thresholds, pending windows and display
logic of the checked-out library. Vary only the mirror decision and its credit.
"""
from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass
import math

from flexible_rep_counter import AngleRepCounterSession, AngleSample
from flexible_rep_counter.angle_session import _MIRROR_PENDING_MAX_MS, _SYNC_WINDOW_MS, mirrored_partner
from flexible_rep_counter.core.math_engine import PeakDetector


class FixedSideControl(AngleRepCounterSession):
    """Ablation that stays on the automatically selected side until reset."""

    def _mirror_handoff(self, joint, parsed, timestamp_ms):
        return False


class SyncCreditControl(AngleRepCounterSession):
    """Sensitivity control. A sync decision consumes even older unpaired cycles."""

    def _mirror_handoff(self, joint, parsed, timestamp_ms):
        before = self._pending
        switched = super()._mirror_handoff(joint, parsed, timestamp_ms)
        if (
            before is not None and self._pending is None and not switched
            and self._last_handoff_rule == "prior_synchronized_same_exercise"
        ):
            key = before.candidate
            self._credited_raw[key] = int(self._select_detectors[key].rep_count)
        return switched


@dataclass(frozen=True)
class _Cycle:
    time_ms: float
    ordinal: int
    direction: str


class _Pairs:
    """Causal, one-to-one matching. Keep each raw ordinal until its credit is resolved."""

    def __init__(self, keys, tolerance_ms):
        self.tolerance_ms = tolerance_ms
        self.recent = {key: deque() for key in keys}
        self.matched = {key: {} for key in keys}

    def add(self, key: str, event: _Cycle) -> bool:
        other = mirrored_partner(key)
        if other is None:
            return False
        for queue in (self.recent[key], self.recent[other]):
            while queue and event.time_ms - queue[0].time_ms > self.tolerance_ms:
                queue.popleft()
        # Two limbs in opposite phase can finish on exactly the same frame.
        partner = next((p for p in reversed(self.recent[other]) if p.direction == event.direction), None)
        if partner is None:
            self.recent[key].append(event)
            return False
        self.recent[other].remove(partner)
        self.matched[key][event.ordinal] = partner.ordinal
        self.matched[other][partner.ordinal] = event.ordinal
        return True

    def represented(self, key: str, previous: int, raw: int, other_shown: int) -> set[int]:
        return {i for i, j in self.matched[key].items()
                if previous < i <= raw and j <= other_shown}

    def settle(self, key: str, other: str, raw: int, through: int) -> None:
        # Once shown or consumed, a side's earlier ordinals cannot be paid again.
        # Keep the reverse mapping if the other side's initial credit is still hidden.
        for i, j in list(self.matched[key].items()):
            if i <= raw:
                if j <= through:
                    self.matched[other].pop(j, None)
                del self.matched[key][i]


@dataclass
class _Visibility:
    opened_at: int
    observed_at_open: bool
    opened_ms: float
    start_ms: float | None = None
    last_ms: float | None = None
    frames: int = 0
    low: float = math.inf
    high: float = -math.inf

    def update(self, t: float, observed: bool, value: float | None = None) -> None:
        if not observed or self.last_ms is None or t - self.last_ms > 200:
            self.frames = 0
            self.start_ms = None
            self.low, self.high = math.inf, -math.inf
        if observed:
            if value is not None:
                self.low = min(self.low, value)
                self.high = max(self.high, value)
            if not self.frames:
                self.start_ms = t
            self.frames += 1
        self.last_ms = t

    @property
    def supported(self) -> bool:
        return (
            self.observed_at_open and self.frames >= 3
            and self.last_ms is not None and self.start_ms is not None
            and self.last_ms - self.start_ms >= 200
        )


class MirrorExperiment(AngleRepCounterSession):
    """Automatic mode only. These options never select a joint or alter the detector."""

    def __init__(self, *, pair_cycles: bool, require_visibility: bool, recent_only: bool,
                 tolerance_ms: float = 250.0, config=None):
        if not math.isfinite(tolerance_ms) or tolerance_ms < 0:
            raise ValueError("tolerance_ms must be finite and non-negative")
        self.pair_cycles = pair_cycles
        self.require_visibility = require_visibility
        self.recent_only = recent_only
        self.tolerance_ms = tolerance_ms
        super().__init__(config)

    def _reset_state(self) -> None:
        super()._reset_state()
        self.pairs = _Pairs(self._active_keys, self.tolerance_ms)
        self.window: _Visibility | None = None
        self.diagnostics = Counter()
        self._extrema_seen = dict.fromkeys(self._active_keys, 0)
        self.last_paid_ordinals: tuple[int, ...] = ()

    def process_frame(self, samples, timestamp_ms, *, frame_id=None, joints3d=None):
        result = super().process_frame(samples, timestamp_ms, frame_id=frame_id, joints3d=joints3d)
        # The parent holds the pending clock on a fully missing frame and skips
        # _mirror_handoff. Break observation continuity even for a short gap.
        if self.window is not None and all(s.value is None for s in samples.values()):
            self.window.update(float(timestamp_ms), False)
        return result

    def _note_cycles(self, key: str, detector: PeakDetector, timestamp_ms: float) -> None:
        previous = self._raw_seen[key]
        super()._note_cycles(key, detector, timestamp_ms)
        if not self.pair_cycles:
            return
        if self.tracked_joint and key not in (self.tracked_joint, mirrored_partner(self.tracked_joint)):
            return
        # Closed range gates can accumulate complete extrema before raw jumps.
        # Associate each ordinal at its actual reversal. Only *released* pairs
        # are eligible for a deduction when a side becomes active.
        ordinal = min(len(detector.peaks), len(detector.valleys))
        if detector.rep_count > previous + 1:
            self.diagnostics["raw_batches"] += 1
        if ordinal > self._extrema_seen[key] and self._evidence[key][-1] == "observed":
            self.pairs.add(key, _Cycle(timestamp_ms, ordinal, detector.state))
        self._extrema_seen[key] = ordinal

    def _mirror_handoff(self, joint: str, parsed: dict[str, AngleSample], timestamp_ms: float) -> bool:
        partner = mirrored_partner(joint)
        if partner is None:
            return False
        observed = all(parsed[k].evidence == "observed" and parsed[k].value is not None
                       for k in (joint, partner))
        if self._pending is None:
            if not self._rose_this_frame[partner]:
                return False
            self.window = _Visibility(int(self._select_detectors[partner].rep_count), observed, timestamp_ms)
        if self.window is not None:
            self.window.update(timestamp_ms, observed, parsed[partner].value)
        switched = super()._mirror_handoff(joint, parsed, timestamp_ms)
        if self._pending is None:
            self.window = None
        # _activate_mirror may have declined the switch after checking the evidence.
        return switched and self.tracked_joint != joint

    def _decline(self, raw: int, reason: str) -> None:
        self._last_handoff_kind = "ambiguous"
        self._last_handoff_rule = reason
        self._rearm_raw = raw
        self.diagnostics[reason] += 1

    def _activate_mirror(self, incumbent: str, candidate_key: str, incumbent_shown: int) -> None:
        raw = int(self._select_detectors[candidate_key].rep_count)
        if self.window is None or (self.require_visibility and not self.window.supported):
            self._decline(raw, "insufficient_observation")
            return
        # Missing frames pause the base classifier, but cannot make a stale
        # pulse recent again. Allow one maximum observation interval of slack.
        if (self.recent_only and self.window.last_ms is not None
                and self.window.last_ms - self.window.opened_ms > _MIRROR_PENDING_MAX_MS + 200):
            self._decline(raw, "expired_observation")
            return
        prior = self._credited_raw[candidate_key]
        shown_through = self._credited_raw[incumbent]
        if self._credit_revealed or self._rep_offset is not None:
            shown_through = int(self._select_detectors[incumbent].rep_count)
        duplicate = self.pairs.represented(candidate_key, prior, raw, shown_through)
        if self.recent_only:
            # A suffix maps to consecutive detector ordinals in the JPEG tails.
            # This deliberately discards older unmatched work and can undercount.
            paid = max(prior, self.window.opened_at - 1, max(duplicate, default=0))
            due = tuple(range(paid + 1, raw + 1))
        else:
            # Count matches, not their highest index. An earlier unmatched movement
            # remains due even when a later one has already appeared on the display.
            paid = prior + len(duplicate)
            due = tuple(i for i in range(prior + 1, raw + 1) if i not in duplicate)
        if paid >= raw:
            self._decline(raw, "already_represented")
            return
        # The parent uses this value for the offset and immediately replaces it
        # with the actual raw watermark. Never modify the detector or its frame IDs.
        self._credited_raw[candidate_key] = paid
        super()._activate_mirror(incumbent, candidate_key, incumbent_shown)
        self.pairs.settle(candidate_key, incumbent, raw, shown_through)
        self.last_paid_ordinals = due
        self.diagnostics["paired_at_switch"] += len(duplicate)
        self.diagnostics["unmatched_expired"] += paid - prior - len(duplicate)
        if due != tuple(range(paid + 1, raw + 1)):
            self.diagnostics["noncontiguous_credit"] += 1


class EvidenceSession(MirrorExperiment):
    """Probe two ways the conservative suffix policy can miss movement.

    Prior synchrony may outlive a real change of side. Conversely an invisible
    incumbent is *not* evidence of a stop. Follow the visible partner without
    repaying history only after two distinct observed reversals.
    """

    def _reset_state(self) -> None:
        super()._reset_state()
        self._clear_follow()

    def _clear_follow(self) -> None:
        self._first_pulse_ms: float | None = None
        self._last_visible_ms: float | None = None
        self._follow_ready = False

    def _follow_without_credit(self, joint, partner, parsed, timestamp_ms) -> bool:
        incumbent, candidate = parsed[joint], parsed[partner]
        visible = candidate.evidence == "observed" and candidate.value is not None
        unavailable = incumbent.evidence != "observed" or incumbent.value is None
        if not (visible and unavailable):
            self._clear_follow()
            return False
        if self._last_visible_ms is None or timestamp_ms - self._last_visible_ms > 200:
            self._clear_follow()
        self._last_visible_ms = timestamp_ms
        # Visibility through a long rest is not repeated motion.
        if self._first_pulse_ms is not None and timestamp_ms - self._first_pulse_ms > _SYNC_WINDOW_MS:
            self._first_pulse_ms = None
        if self._rose_this_frame[partner]:
            if self._first_pulse_ms is None:
                self._first_pulse_ms = timestamp_ms
            elif timestamp_ms - self._first_pulse_ms >= 800:
                self._follow_ready = True
        # A predicted incumbent can still increment the display. Let its photos
        # reach the consumer on the original joint before changing viewpoints.
        if not self._follow_ready or self._rose_this_frame[joint]:
            return False
        raw = int(self._select_detectors[partner].rep_count)
        self._credited_raw[partner] = raw
        shown = self._displayed_reps(self._count_detector)
        AngleRepCounterSession._activate_mirror(self, joint, partner, shown)
        self.pairs.settle(partner, joint, raw, self._credited_raw[joint])
        self._last_handoff_kind = "ambiguous"
        self._last_handoff_rule = "follow_observed_partner"
        self.diagnostics["follow_observed_partner"] += 1
        self._clear_follow()
        self.window = None
        self.last_paid_ordinals = ()
        return True

    def _mirror_handoff(self, joint, parsed, timestamp_ms):
        partner = mirrored_partner(joint)
        if partner is None:
            return False
        before = self._pending
        window = self.window
        if super()._mirror_handoff(joint, parsed, timestamp_ms):
            self._clear_follow()
            return True
        if self._follow_without_credit(joint, partner, parsed, timestamp_ms):
            return True

        if (before is not None and self._pending is None and window is not None
                and self._last_handoff_rule == "prior_synchronized_same_exercise"
                and window.supported and not before.incumbent_completed_cycle):
            span = window.high - window.low
            if span >= self.cfg.min_range_deg and before.motion_span_deg < min(18.0, 0.35 * span):
                # Same suffix/duplicate checks as a regular handoff.
                self.window = window
                self._activate_mirror(joint, partner, self._displayed_reps(self._count_detector))
                self.window = None
                if self.tracked_joint != joint:
                    self._last_handoff_kind = "alternate_limb"
                    self._last_handoff_rule = "observed_one_sided_motion"
                    self.diagnostics["observed_one_sided_motion"] += 1
                    return True
        return False

    def process_frame(self, samples, timestamp_ms, *, frame_id=None, joints3d=None):
        result = super().process_frame(samples, timestamp_ms, frame_id=frame_id, joints3d=joints3d)
        if all(sample.value is None for sample in samples.values()):
            self._clear_follow()
        return result


def experimental_session(policy: str, *, config=None, tolerance_ms: float = 250.0):
    """Select explicitly at the experiment call site. There is no environment switch."""
    if policy == "fixed_side":
        return FixedSideControl(config)
    if policy == "sync":
        return SyncCreditControl(config)
    if policy not in ("paired", "visible", "paired_visible", "recent", "evidence"):
        raise ValueError(f"unknown experiment: {policy}")
    cls = EvidenceSession if policy == "evidence" else MirrorExperiment
    return cls(
        config=config,
        pair_cycles=policy != "visible",
        require_visibility=policy != "paired",
        recent_only=policy in ("recent", "evidence"),
        tolerance_ms=tolerance_ms,
    )
