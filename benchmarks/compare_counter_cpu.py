"""Paired CPU and allocation comparison for two local library trees.

Run with the project's development dependencies, including pytest for the fixtures:
    python -B benchmarks/compare_counter_cpu.py --before /path/to/pristine/tree --pairs 10

Inputs use the same 288 ticks per mode on both sides. Timing covers the step only.
Each run gets a fresh interpreter. Memory passes retain no output history.
"""
from __future__ import annotations

import argparse
import dataclasses
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time
import tracemalloc

ROOT = Path(__file__).resolve().parents[1]
CASES = ("2d_ang", "2d_y", "2d_perda", "auto", "any", "all", "anchors")


def encode(obj):
    if dataclasses.is_dataclass(obj):
        return dataclasses.asdict(obj)
    return obj.item()


def measure(name, memory):
    import test_anchor_cycle_3d as anchors
    import test_angle_session_3d as xyz
    import test_rep_counter_replay_parity as pose
    from test_y_fallback import _make_landmarks
    from flexible_rep_counter import AngleRepCounterSession, RepCounterSession

    gc.collect()
    if memory:
        tracemalloc.start()
    ms = 0.0
    time.time = time.monotonic = time.perf_counter = lambda: ms / 1000
    if name.startswith("2d"):
        engine = RepCounterSession(auto_started=False, use_pose_filter=False)
        engine.set_started(wall_time=0.0)
    elif name == "auto":
        engine = AngleRepCounterSession()
    elif name == "anchors":
        engine = AngleRepCounterSession(anchor_rule=anchors._rule())
    else:
        engine = AngleRepCounterSession(
            pinned_min_rom_deg={"left_knee": 40.0, "right_knee": 40.0}, combine=name
        )
    inputs = pose._angles()
    frames = []
    ns = 0
    for i in range(288):
        ms += 1000 / (30 if i < 130 or i > 220 else 10)
        fid = f"f{i:03}"
        if name.startswith("2d"):
            if name == "2d_y":
                shift = 42 * math.cos(i * math.pi / 13)
                points = _make_landmarks(shoulder_y=100 + shift, hip_y=200 + shift)
            else:
                points = pose._frame(inputs[i])
            if name == "2d_perda" and i % 23 in (9, 10, 11):
                points = None
            start = time.process_time_ns()
            step = engine.step_landmarks(points, timestamp_ms=ms, frame_id=fid, wall_time_s=ms / 1000)
        elif name == "anchors":
            joints = anchors._pitch_frame([0, 0, 1] if (i // 8) % 2 else [0, -1, 0])
            start = time.process_time_ns()
            step = engine.process_frame({}, timestamp_ms=ms, joints3d=joints, frame_id=fid)
        else:
            frame = xyz._frame("left_knee", xyz._sine(i))
            if name != "auto":
                frame = {"left_knee": xyz._obs(xyz._sine(i)), "right_knee": xyz._obs(xyz._sine(i - 2))}
            if i % 37 == 5:
                frame["left_knee"] = xyz._pred(xyz._sine(i))
            elif i % 37 == 6:
                frame["left_knee"] = xyz._unknown()
            start = time.process_time_ns()
            step = engine.process_frame(frame, timestamp_ms=ms, frame_id=fid)
        ns += time.process_time_ns() - start
        if not memory:
            frames.append(json.dumps(step, sort_keys=True, default=encode, allow_nan=False, separators=(",", ":")))
    if memory:
        gc.collect()
        retained, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        return dict(retained_bytes=retained, peak_bytes=peak, reps=step.reps)
    digest = hashlib.sha256("\n".join(frames).encode()).hexdigest()
    return dict(ms_per_frame=ns / 288e6, reps=step.reps, sha256=digest)


def worker(memory):
    def offline(event, args):
        if event.startswith("socket.") or event in ("os.system", "subprocess.Popen"):
            raise PermissionError(event)

    sys.addaudithook(offline)
    root = Path.cwd()
    sys.path[:0] = [str(root / "src"), str(ROOT / "tests")]
    os.environ["FLEXIBLE_REP_COUNTER_CONFIG"] = str(root / "configs/yolo_2d.toml")
    os.environ["FLEXIBLE_REP_COUNTER_3D_CONFIG"] = str(root / "configs/nlf_3d.toml")
    import flexible_rep_counter

    if not Path(flexible_rep_counter.__file__).resolve().is_relative_to(root / "src"):
        raise RuntimeError("incorrect library root")
    print(json.dumps({c: measure(c, memory) for c in CASES}))


def paired(trees, pairs, memory):
    data = {k: [] for k in trees}
    for i in range(pairs):
        for key in (reversed(trees) if i % 2 else trees):
            result = subprocess.check_output(
                [sys.executable, "-I", "-B", str(Path(__file__).resolve()), "--worker", "memory" if memory else "cpu"],
                cwd=trees[key],
                env=dict(PATH=os.defpath, PYTHON_DOTENV_DISABLED="1", REP_COUNTER_INSTRUMENTATION="0",
                         OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1"),
                timeout=120,
            )
            data[key].append(json.loads(result))
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--before", type=Path)
    parser.add_argument("--pairs", type=int, default=10)
    parser.add_argument("--memory-pairs", type=int, default=3)
    parser.add_argument("--worker", choices=("cpu", "memory"), help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        return worker(args.worker == "memory")
    if not args.before or args.pairs < 2 or args.pairs % 2 or args.memory_pairs < 1:
        parser.error("supply --before, a positive even pair count and at least one memory pair")
    trees = {"before": args.before.resolve(strict=True), "after": ROOT}
    for file in ("yolo_2d.toml", "nlf_3d.toml"):
        if len({(base / "configs" / file).read_bytes() for base in trees.values()}) != 1:
            parser.error(f"different engine configuration: {file}")
    cpu = paired(trees, args.pairs, False)
    memory = paired(trees, args.memory_pairs, True)
    summary = {}
    for mode in CASES:
        records = [row[mode] for rows in cpu.values() for row in rows]
        if len({r["sha256"] for r in records}) != 1:
            raise ValueError(f"output mismatch for {mode}")
        timings = [[row[mode]["ms_per_frame"] for row in rows] for rows in cpu.values()]
        savings = [100 * (1 - b / a) for a, b in zip(*timings, strict=True)]
        q1, median, q3 = statistics.quantiles(savings, method="inclusive")
        summary[mode] = dict(
            median_ms=list(map(statistics.median, timings)),
            paired_saving_pct=median,
            iqr_pct=q3 - q1,
            wins=sum(x > 0 for x in savings),
            median_peak_bytes=[statistics.median(r[mode]["peak_bytes"] for r in rows) for rows in memory.values()],
        )
    print(json.dumps(dict(summary=summary, cpu=cpu, memory=memory), indent=2))


if __name__ == "__main__":
    main()
