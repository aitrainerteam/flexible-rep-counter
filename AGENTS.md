# Agent guidelines — flexible-rep-counter

## Exercise-agnostic design (required)

This repository counts reps from **motion patterns**, not named exercises.

- **Do not** add exercise-specific joints, flags, tuning, or debug fields (e.g. shrug, curl, squat).
- **Do not** add per-limb or per-joint overrides in `configs/*.toml` (`[rep.joints.*]`, `[angle_selection.joints.*]`).
- **Do** configure by **signal modality** only:
  - `angle_deg` — 3-point angle variance (primary candidates)
  - `vertical_px` — absolute Y displacement fallback candidates (`absolute_y_position`)
- **Do** name `COMMON_ANGLES` keys by **anatomy + signal** (e.g. `LEFT_ELBOW`, `SHOULDER_Y`), never by exercise.
- **Do** keep selection/counting logic generic: variance gates, peak/valley detection, handoff, and fallback apply to any modality.

When fixing bugs (missed reps, late lock, margin_fail, handoff loss), fix the **generic pipeline** — not a single exercise or joint.

## Configuration

Single long-lived branch: `main` (2D + 3D engines). Engine tuning lives in `configs/`; each loader reads only its env var and fails if it is unset or the file is missing. Never add a search path or default config.

| File | Engine | Env var |
|------|--------|---------|
| `configs/yolo_2d.toml` | 2D `RepCounterSession` (YOLO) | `FLEXIBLE_REP_COUNTER_CONFIG` |
| `configs/nlf_3d.toml` | 3D `AngleRepCounterSession` (NLF) | `FLEXIBLE_REP_COUNTER_3D_CONFIG` |

Desktop-client settings (`[app]`, `[vm]`, `[predict]`) live in `app/client.toml`, not in engine configs. Importing the 3D session must not import `core/settings.py` (the 2D loader).

2D sections (`configs/yolo_2d.toml`):

| Section | Purpose |
|---------|---------|
| `[rep]` | Global peak-detector defaults |
| `[rep.vertical_px]` | Overrides for vertical displacement signals only |
| `[angle_selection]` | Global selection gates (angle_deg) |
| `[angle_selection.vertical_px]` | Selection gates for vertical_px candidates |
| `[fallback_y_point]` | Fallback arming thresholds (modality-level) |

## 3D XYZ session

The occlusion pilots use `AngleRepCounterSession` + `configs/nlf_3d.toml` (`[rep]` and `[angle_selection]` only). No `vertical_px` sections. Product labels are `left_elbow` … `right_hip` scalars, not landmark indices.

## Tests

Prefer modality-based assertions (`vertical_px`, `angle_deg`, `detector_label.endswith("_Y")`) over exercise names or a single joint constant.
