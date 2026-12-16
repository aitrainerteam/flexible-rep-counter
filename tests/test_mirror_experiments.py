"""Offline safety checks for the opt-in policy comparisons (stock 3D config)."""
from __future__ import annotations

import math
from pathlib import Path
import sys
import unittest

from flexible_rep_counter import AngleRepCounterSession, AngleSample
# The experiments intentionally live outside the installed src package.
# The pytest console entry point need not include the checkout in sys.path.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
try:
    from experiments.mirror_policies import _Cycle, _Pairs, _Visibility, experimental_session
    from experiments.mirror_scenarios import POLICIES, SCENARIOS, frames, match_events, simulate
finally:
    sys.path.pop(0)


CASES = {case.name: case for case in SCENARIOS}
LEFT, RIGHT = "left_knee", "right_knee"


def replay(name, policy="evidence", *, fps=15, joint="knee", mirror=False):
    engine = experimental_session(policy)
    for index, ms, samples in frames(CASES[name], fps, mirror=mirror, joint=joint):
        step = engine.process_frame(samples, ms, frame_id=str(index))
        yield engine, step


class PairTests(unittest.TestCase):
    def test_match_is_inclusive_and_one_to_one(self):
        pairs = _Pairs((LEFT, RIGHT), 250)
        self.assertFalse(pairs.add(LEFT, _Cycle(0, 1, "going_up")))
        self.assertTrue(pairs.add(RIGHT, _Cycle(250, 1, "going_up")))
        self.assertFalse(pairs.add(RIGHT, _Cycle(250, 2, "going_up")))
        self.assertEqual(pairs.matched[RIGHT], {1: 1})

    def test_opposite_directions_and_late_cycles_are_distinct(self):
        pairs = _Pairs((LEFT, RIGHT), 250)
        pairs.add(LEFT, _Cycle(0, 1, "going_down"))
        self.assertFalse(pairs.add(RIGHT, _Cycle(0, 1, "going_up")))
        late = math.nextafter(250.0, math.inf)
        self.assertFalse(pairs.add(RIGHT, _Cycle(late, 2, "going_down")))

    def test_only_released_matches_count_and_a_hole_is_not_a_match(self):
        pairs = _Pairs((LEFT, RIGHT), 25)
        for ordinal in range(1, 5):
            t = ordinal * 1000
            pairs.add(LEFT, _Cycle(t, ordinal, "going_up"))
            if ordinal != 3:
                pairs.add(RIGHT, _Cycle(t, min(ordinal, 3), "going_up"))
        self.assertEqual(pairs.represented(LEFT, 0, 4, 2), {1, 2})
        self.assertEqual(pairs.represented(LEFT, 0, 4, 3), {1, 2, 4})
        self.assertEqual(pairs.represented(LEFT, 2, 3, 3), set())
        pairs.settle(LEFT, RIGHT, 4, 2)
        self.assertEqual(pairs.matched[LEFT], {})
        self.assertEqual(pairs.represented(RIGHT, 2, 3, 4), {3})

    def test_native_range_gate_releases_five_ordinals_at_once(self):
        engine = experimental_session("paired")
        for index, ms, samples in frames(CASES["bilateral"], 4):
            value = 100 if index == 0 else (180 if index % 2 else 20)
            samples[LEFT] = samples[RIGHT] = AngleSample(value, "observed")
            engine.process_frame(samples, ms, frame_id=str(index))
            raw = engine._select_detectors[LEFT].rep_count
            if index == 11:
                self.assertEqual(raw, 5)
                break
            self.assertEqual(raw, 0)
        self.assertEqual(engine.pairs.matched[LEFT], {i: i for i in range(1, 6)})
        self.assertEqual(engine.diagnostics["raw_batches"], 2)


class VisibilityTests(unittest.TestCase):
    def test_support_is_consecutive_and_requires_observed_opening(self):
        for observed_at_open in (True, False):
            w = _Visibility(1, observed_at_open, 0)
            for t in (0, 100, 200):
                w.update(t, True, 20 + t / 2)
            self.assertEqual(w.supported, observed_at_open)
            w.update(210, False)
            w.update(230, True, 80)
            self.assertEqual(w.frames, 1)
            self.assertEqual((w.low, w.high), (80, 80))
            w.update(500, True, 90)
            self.assertEqual(w.frames, 1)
            self.assertFalse(w.supported)

    def test_whole_frame_loss_breaks_observation_without_advancing_pending(self):
        a = experimental_session("recent")
        for i, ms, samples in frames(CASES["switch"], 30):
            a.process_frame(samples, ms, frame_id=str(i))
            if a.window and a.window.frames == 3:
                start = a._pending.started_ms
                missing = dict.fromkeys(samples, AngleSample(None, "unknown"))
                a.process_frame(missing, ms + 20)
                self.assertEqual(a.window.frames, 0)
                self.assertAlmostEqual(a._pending.started_ms - start, 20)
                return
        self.fail("no pending observation")

    def test_motion_before_a_six_second_gap_cannot_pay_after_recovery_at_rest(self):
        for policy in ("recent", "evidence"):
            a = experimental_session(policy)
            for i, ms, samples in frames(CASES["switch"], 30):
                step = a.process_frame(samples, ms, frame_id=str(i))
                if a._pending:
                    break
            self.assertIsNotNone(a._pending)
            missing = dict.fromkeys(samples, AngleSample(None, "unknown"))
            for j in range(1, 220):
                current = missing if j <= 180 else samples
                held = a.process_frame(current, ms + j * 1000 / 30, frame_id=str(i + j))
                self.assertEqual(held.reps, step.reps)
                self.assertFalse(held.tracked_joint_changed)
            self.assertEqual(a.diagnostics["expired_observation"], 1)

    def test_unknown_and_predictions_are_not_observed_stops(self):
        for name in ("only_incumbent_missing", "only_incumbent_predicted"):
            self.assertFalse(simulate(CASES[name], "recent", 15)["switches"])
            a = simulate(CASES[name], "evidence", 15)
            self.assertEqual(len(a["switches"]), 1)
            self.assertEqual(a["switches"][0][2], 0)
            self.assertEqual(a["diagnostics"]["follow_observed_partner"], 1)
            self.assertGreater(a["total"], simulate(CASES[name], "fixed_side", 15)["total"])

    def test_perfect_visibility_during_a_long_rest_is_not_continuous_motion(self):
        isolated = simulate(CASES["separated_pulses"], "evidence", 15)
        self.assertFalse(isolated["switches"])

    def test_simultaneous_prediction_keeps_the_increment_on_the_original_side(self):
        got = simulate(CASES["predicted_in_sync"], "evidence", 15)
        self.assertEqual(len(got["switches"]), 1)
        step, side, delta = got["switches"][0]
        self.assertEqual(delta, 0)
        self.assertTrue(any(i == step - 1 and key != side for i, _, _, key in got["events"]))

    def test_predicted_candidate_or_sparse_observations_cannot_prove_switch(self):
        for name in ("candidate_predicted", "sparse_incumbent"):
            self.assertFalse(simulate(CASES[name], "evidence", 15)["switches"])


class PolicyTests(unittest.TestCase):
    def test_opt_in_and_parameters(self):
        self.assertIs(type(AngleRepCounterSession()), AngleRepCounterSession)
        with self.assertRaises(ValueError):
            experimental_session("default")
        for bad in (-1, math.inf, math.nan):
            with self.assertRaises(ValueError):
                experimental_session("paired", tolerance_ms=bad)

    def test_bilateral_and_rest_never_require_a_handoff(self):
        for key in ("bilateral", "rest"):
            original = simulate(CASES[key], "default", 15)
            for policy in POLICIES[1:]:
                got = simulate(CASES[key], policy, 15)
                self.assertEqual(got["digest"], original["digest"])
                self.assertEqual(got["events"], original["events"])
                self.assertFalse(got["switches"])

    def test_late_stop_does_not_repay_a_bilateral_history(self):
        for mirror in (False, True):
            orig = simulate(CASES["late_stop"], "default", 15, mirror=mirror)
            self.assertGreater(orig["total"], orig["expected"])
            for policy in ("paired", "recent", "evidence"):
                got = simulate(CASES["late_stop"], policy, 15, mirror=mirror)
                self.assertEqual(got["lock"], orig["lock"])
                self.assertEqual(got["first_ms"], orig["first_ms"])
                self.assertGreater(got["diagnostics"]["paired_at_switch"], 0)
                self.assertEqual(got["switches"][0][2], 1)
                self.assertLessEqual(got["total"], got["expected"])

    def test_evidence_recovers_observable_alternation(self):
        for name in ("alternating", "both_then_alternate"):
            conservative = simulate(CASES[name], "recent", 15)
            got = simulate(CASES[name], "evidence", 15)
            self.assertGreater(got["score"]["tp"], conservative["score"]["tp"])
            self.assertGreater(got["diagnostics"]["observed_one_sided_motion"], 0)
            self.assertTrue(all(delta <= 1 for _, _, delta in got["switches"]))

    def test_repeat_switches_keep_offsets_and_contiguous_photo_ordinals(self):
        for joint in ("knee", "elbow", "hip", "shoulder"):
            last, tracked, changes = 0, None, 0
            for a, step in replay("repeated_switches", joint=joint):
                self.assertGreaterEqual(step.reps, last)
                if tracked and step.tracked_joint_changed:
                    self.assertNotEqual(tracked, step.tracked_joint)
                    raw = a._select_detectors[step.tracked_joint].rep_count
                    self.assertEqual(a._credited_raw[step.tracked_joint], raw)
                    self.assertEqual(step.reps, raw + a._rep_offset)
                    self.assertEqual(a.last_paid_ordinals, tuple(range(raw - (step.reps - last) + 1, raw + 1)))
                    changes += 1
                last, tracked = step.reps, step.tracked_joint
            self.assertEqual(changes, 4)

    def test_reset_discards_pairs_pulses_and_visibility(self):
        for a, _ in replay("only_incumbent_missing"):
            if a._first_pulse_ms is not None:
                a.reset()
                self.assertIsNone(a._first_pulse_ms)
                self.assertIsNone(a._last_visible_ms)
                self.assertIsNone(a.tracked_joint)
                self.assertIsNone(a.window)
                self.assertFalse(any(a.pairs.matched.values()))
                self.assertFalse(any(a.pairs.recent.values()))
                self.assertFalse(a.last_paid_ordinals)
                self.assertFalse(a.diagnostics)
                return
        self.fail("no isolated pulse")

    def test_labels_never_match_multiple_units_to_one_cycle(self):
        labels = [(500, 1000), (1500, 2000)]
        result = match_events(labels, [[1, 1000, 3, LEFT]])
        self.assertEqual((result["tp"], result["fp"], result["fn"]), (1, 2, 1))
        self.assertIsNone(simulate(CASES["opposite_phase"], "recent", 15)["score"])
