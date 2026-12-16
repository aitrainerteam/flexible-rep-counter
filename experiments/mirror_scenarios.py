"""Reproducible motion schedules for the opt-in mirror experiments.

Run from the library root with src on PYTHONPATH and the usual 3D config:
    python -m experiments.mirror_scenarios --fps 30 15

Each scheduled excursion from rest through its minimum and back has one label.
Bilateral limbs share a label. Successive single-side excursions have separate
labels. Opposite phases are a diagnostic without an assumed counting convention.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
import math

from flexible_rep_counter import AngleRepCounterSession, AngleSample
from flexible_rep_counter.core.scalar_angle_selector import PRODUCT_ANGLE_KEYS
from experiments.mirror_policies import experimental_session

POLICIES = ("default", "fixed_side", "sync", "paired", "visible", "paired_visible", "recent", "evidence")


@dataclass(frozen=True)
class Scenario:
    name: str
    schedule: str
    periods_ms: tuple[int, ...] = (1000,)
    delay_ms: int = 0
    visibility: str = "observed"
    loss: bool = False


SCENARIOS = (
    Scenario("bilateral", "B" * 18),
    Scenario("bilateral_delayed", "B" * 18, delay_ms=133),
    Scenario("bilateral_slow", "B" * 9, (2200,)),
    Scenario("one_side", "L" * 18),
    Scenario("switch", "L" * 8 + "R" * 10),
    Scenario("overlap", "LL" + "B" * 8 + "R" * 8),
    Scenario("late_stop", "L" + "B" * 14 + "RRR"),
    Scenario("repeated_switches", "LLLLRRRRLLLLRRRRLLLL"),
    Scenario("alternating", "LR" * 9),
    Scenario("alternating_slow", "LR" * 5, (2200,)),
    Scenario("both_then_alternate", "B" * 8 + "LR" * 6),
    Scenario("paused", "B" * 8 + "....." + "R" * 6),
    Scenario("intermittent", "LLLL..RRRR..LLLL..RRRR"),
    Scenario("irregular", "LBBBLLLBBBRRRLLL", (1120, 816, 1860, 1440, 910)),
    Scenario("dropped", "LLBBBBBBRRRRLLLL", (1230, 910, 1740), loss=True),
    Scenario("only_incumbent_missing", "L" * 7 + "R" * 9, visibility="unknown"),
    Scenario("only_incumbent_predicted", "L" * 7 + "R" * 9, visibility="predicted"),
    Scenario("sparse_incumbent", "L" * 7 + "R" * 9, visibility="sparse"),
    Scenario("candidate_predicted", "L" * 7 + "R" * 9, visibility="candidate"),
    Scenario("predicted_then_clear", "L" * 7 + "B" * 6 + "R" * 5, visibility="recover"),
    Scenario("temporary_occlusion", "B" * 8 + "R" * 8, visibility="partial"),
    Scenario("no_person", "LLBBBBBBRRRRLL", visibility="gap"),
    Scenario("rest", "." * 15),
    Scenario("still_after_motion", "B" * 9 + "......"),
    Scenario("separated_pulses", "L" * 7 + "RR" + "." * 10 + "R", visibility="unknown"),
    Scenario("predicted_drift", "L" * 7 + "R" * 9, visibility="drift"),
    Scenario("predicted_in_sync", "B" * 18, visibility="predicted"),
    Scenario("opposite_phase", "B" * 18, delay_ms=500),
)


def timeline(case: Scenario):
    t = 0
    for i, kind in enumerate(case.schedule):
        end = t + case.periods_ms[i % len(case.periods_ms)]
        yield kind, t, end
        t = end


def reference(case: Scenario):
    """Independent time labels from the prescribed trajectory before any sampling or loss."""
    return [((a + b) / 2, b) for key, a, b in timeline(case) if key != "."]


def frames(case: Scenario, fps: int, *, mirror=False, joint="knee"):
    segments = list(timeline(case))

    def value(t, side):
        for mode, start, end in segments:
            if start <= t < end and mode in (side, "B"):
                phase = (t - start) / (end - start)
                return 110 + 50 * math.cos(2 * math.pi * phase)
        return 160.0

    for index in range(1 + math.ceil((segments[-1][2] + case.delay_ms + 900) * fps / 1000)):
        ms = index * 1000 / fps
        if case.loss and (index % 17 == 8 or 6800 <= ms < 7260):
            continue
        evidence = case.visibility
        left = AngleSample(value(ms, "L"), "observed")
        right = AngleSample(value(ms - case.delay_ms, "R"), "observed")
        unknown = AngleSample(None, "unknown")
        if ms >= 7000:
            if evidence == "unknown" or (evidence == "sparse" and index % fps != 0):
                left = unknown
            if evidence == "drift":
                # A synthetic tracking error. There is no left excursion in the reference.
                left = AngleSample(110 + 50 * math.cos(2 * math.pi * (ms - 7000) / 800), "predicted")
            if evidence == "predicted":
                left = AngleSample(left.value, "predicted")
            if evidence == "candidate" or (evidence == "recover" and ms < 13000):
                right = AngleSample(right.value, "predicted")
            if evidence == "partial" and 8000 <= ms < 10700:
                left = unknown
        if mirror:
            left, right = right, left
        sample = {k: AngleSample(90.0, "observed") for k in PRODUCT_ANGLE_KEYS}
        sample["left_" + joint] = left
        sample["right_" + joint] = right
        if evidence == "gap" and 7550 <= ms < 8550:
            sample = dict.fromkeys(PRODUCT_ANGLE_KEYS, unknown)
        yield index, ms, sample


def match_events(labels, events):
    """Ordered 1:1 matching. One unit at most per physical cycle, even for jumps."""
    units = [ms for _, ms, delta, _ in events for _ in range(delta)]
    remaining = set(range(len(units)))
    delays = []
    for i, (bottom, standing) in enumerate(labels):
        deadline = labels[i + 1][0] - 250 if i + 1 < len(labels) else math.inf
        picks = [j for j in remaining if bottom - 250 <= units[j] < deadline and units[j] <= standing + 2000]
        if picks:
            j = min(picks, key=lambda j: (abs(units[j] - standing), j))
            remaining.remove(j)
            delays.append(round(units[j] - standing, 4))
    tp = len(delays)
    fp = len(remaining)
    fn = len(labels) - tp
    return dict(tp=tp, fp=fp, fn=fn, latency_ms=delays,
                precision=tp / (tp + fp) if tp + fp else None,
                recall=tp / len(labels) if labels else None,
                f1=2 * tp / (2 * tp + fp + fn) if tp + fp + fn else None)


def simulate(case: Scenario, policy: str, fps: int, *, mirror=False, tolerance_ms=250.0):
    engine = (AngleRepCounterSession() if policy == "default"
              else experimental_session(policy, tolerance_ms=tolerance_ms))
    events, switches = [], []
    digest = hashlib.sha256()
    previous, leader, lock = 0, None, None
    for index, ms, samples in frames(case, fps, mirror=mirror):
        step = engine.process_frame(samples, timestamp_ms=ms, frame_id=str(index))
        if step.reps < previous:
            raise AssertionError("decreasing display")
        if leader != step.tracked_joint:
            if leader is None:
                lock = [index, step.tracked_joint]
            else:
                switches.append([index, step.tracked_joint, step.reps - previous])
            leader = step.tracked_joint
        if step.reps > previous:
            events.append([index, round(ms, 4), step.reps - previous, leader])
        previous = step.reps
        digest.update(repr((index, step.phase, step.reps, leader, step.tracked_joint_changed,
                            step.calibration_complete, engine._rep_offset)).encode())
    labelled = case.name != "opposite_phase"
    labels = reference(case)
    return dict(case=case.name, fps=fps, mirrored=mirror, policy=policy, lock=lock, total=previous,
                expected=len(labels) if labelled else None, switches=switches, events=events,
                jumps=sum(d > 1 for _, _, d, _ in events), first_ms=events[0][1] if events else None,
                score=match_events(labels, events) if labelled else None,
                diagnostics=dict(getattr(engine, "diagnostics", {})), digest=digest.hexdigest())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fps", type=int, nargs="+", default=[30, 15])
    parser.add_argument("--policies", nargs="+", choices=POLICIES, default=list(POLICIES))
    parser.add_argument("--mirror", action="store_true")
    parser.add_argument("--case", dest="cases", nargs="+", choices=[c.name for c in SCENARIOS])
    parser.add_argument("--tolerance-ms", type=float, default=250)
    args = parser.parse_args()
    if any(fps < 1 for fps in args.fps):
        parser.error("fps must be positive")
    for fps in args.fps:
        for case in SCENARIOS:
            if args.cases and case.name not in args.cases:
                continue
            for name in args.policies:
                out = simulate(case, name, fps, mirror=args.mirror, tolerance_ms=args.tolerance_ms)
                print(json.dumps(out, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
