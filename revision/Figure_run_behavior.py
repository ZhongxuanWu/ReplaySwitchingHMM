#!/usr/bin/env python3
"""Analyze Pfeiffer 1D/2D running behavior from raw position data."""

from __future__ import annotations

import os
import pickle
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib as mpl

mpl.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from scipy.io import loadmat
from scipy.stats import linregress


SCRIPT_DIR = Path(__file__).resolve().parent
PFEIFFER_1D_ROOT = Path.home() / "Datasets" / "Neural_data" / "Pfeiffer1D"
PFEIFFER_2D_ROOT = Path.home() / "Datasets" / "Neural_data" / "Pfeiffer2D"
OUTPUT_DIR = SCRIPT_DIR / "run_behavior"
ARTIFACT_FILENAME = "running_behavior_dx_by_dt.pkl"
FIGURE_BASENAME = "pfeiffer_running_session"

SPEED_THRESHOLD_CM_S = 5.0
MAX_DELTA_T_S = 0.4
MIN_GAP_S = 0.1
GAP_MULTIPLIER = 3.0
MIN_SEGMENT_LENGTH = 2
EXPECTED_SESSION_COUNTS = {"pfeiffer1d": 9, "pfeiffer2d": 8}
RUNNING_STATE_NAME = "running"
FIGURE_OUTPUT_FORMATS = ("png", "svg")

DATASET_COLORS = {"pfeiffer1d": "#4C78A8", "pfeiffer2d": "#F58518"}
DATASET_LABELS = {"pfeiffer1d": "Pfeiffer 1D", "pfeiffer2d": "Pfeiffer 2D"}
LINE_WIDTH = 2.0
LINE_MARKER_SIZE = 6.0
STD_ALPHA = 0.2
MIN_PLOT_SESSION_SUPPORT = 3


def _load_mat_variable(path: Path, variable_name: str) -> np.ndarray:
    """Load one MATLAB variable, using h5py only for v7.3 files."""
    try:
        loaded = loadmat(path)
    except NotImplementedError:
        loaded = None

    if loaded is not None:
        if variable_name not in loaded:
            raise KeyError(f"{path}: missing MATLAB variable {variable_name!r}")
        return np.asarray(loaded[variable_name])

    import h5py

    with h5py.File(path, "r") as handle:
        if variable_name not in handle:
            raise KeyError(f"{path}: missing MATLAB variable {variable_name!r}")
        values = np.asarray(handle[variable_name])

    if values.ndim == 2 and variable_name == "Position_Data" and values.shape[0] == 4:
        values = values.T
    if values.ndim == 2 and variable_name.endswith("_Times") and values.shape[0] == 2:
        values = values.T
    return values


def _dataset_session_dirs(root: Path, session_glob: str) -> list[Path]:
    return sorted(
        session_dir
        for session_dir in root.glob(f"Rat*/{session_glob}")
        if (session_dir / "Position_Data.mat").exists()
    )


def _session_id(session_dir: Path) -> str:
    return f"{session_dir.parent.name.lower()}_{session_dir.name.lower()}"


def _load_position_data(session_dir: Path) -> np.ndarray:
    position_path = session_dir / "Position_Data.mat"
    position_data = np.asarray(_load_mat_variable(position_path, "Position_Data"), dtype=float)
    if position_data.ndim != 2 or position_data.shape[1] < 3:
        raise ValueError(
            f"{position_path}: expected numeric matrix with at least 3 columns, "
            f"got shape {position_data.shape}"
        )
    return position_data[:, :4] if position_data.shape[1] >= 4 else position_data[:, :3]


def _load_run_times(session_dir: Path) -> np.ndarray | None:
    epochs_path = session_dir / "Epochs.mat"
    if not epochs_path.exists():
        return None

    run_times = np.asarray(_load_mat_variable(epochs_path, "Run_Times"), dtype=float)
    if run_times.size == 0:
        return np.empty((0, 2), dtype=float)
    run_times = run_times.reshape(-1, 2)
    if np.any(~np.isfinite(run_times)):
        raise ValueError(f"{epochs_path}: Run_Times contains non-finite values")
    if np.any(run_times[:, 1] < run_times[:, 0]):
        raise ValueError(f"{epochs_path}: Run_Times contains negative intervals")
    return run_times


def _epoch_mask(time_s: np.ndarray, run_times: np.ndarray | None) -> np.ndarray:
    if run_times is None:
        return np.ones(time_s.shape, dtype=bool)

    mask = np.zeros(time_s.shape, dtype=bool)
    for start_s, stop_s in run_times:
        mask |= (time_s >= float(start_s)) & (time_s <= float(stop_s))
    return mask


def _positive_time_deltas(time_s: np.ndarray) -> np.ndarray:
    deltas = np.diff(time_s)
    return deltas[np.isfinite(deltas) & (deltas > 0.0)]


def _median_native_dt(time_s: np.ndarray) -> float:
    positive_deltas = _positive_time_deltas(time_s)
    if positive_deltas.size == 0:
        raise ValueError("Position timestamps do not contain positive intervals")
    return float(np.median(positive_deltas))


def _estimate_speed_cm_s(time_s: np.ndarray, x_cm: np.ndarray, y_cm: np.ndarray) -> np.ndarray:
    speed = np.full(time_s.shape, np.nan, dtype=float)
    if time_s.size < 2:
        return speed

    forward_dt = time_s[1] - time_s[0]
    if np.isfinite(forward_dt) and forward_dt > 0.0:
        speed[0] = np.hypot(x_cm[1] - x_cm[0], y_cm[1] - y_cm[0]) / forward_dt

    backward_dt = time_s[-1] - time_s[-2]
    if np.isfinite(backward_dt) and backward_dt > 0.0:
        speed[-1] = np.hypot(x_cm[-1] - x_cm[-2], y_cm[-1] - y_cm[-2]) / backward_dt

    if time_s.size > 2:
        dt = time_s[2:] - time_s[:-2]
        dx = x_cm[2:] - x_cm[:-2]
        dy = y_cm[2:] - y_cm[:-2]
        valid = np.isfinite(dt) & np.isfinite(dx) & np.isfinite(dy) & (dt > 0.0)
        center_speed = np.full(dt.shape, np.nan, dtype=float)
        center_speed[valid] = np.hypot(dx[valid], dy[valid]) / dt[valid]
        speed[1:-1] = center_speed

    return speed


def _linearize_1d_position(x_cm: np.ndarray, y_cm: np.ndarray, valid_mask: np.ndarray) -> np.ndarray:
    xy = np.column_stack((x_cm, y_cm)).astype(float, copy=False)
    fit_xy = xy[valid_mask]
    if fit_xy.shape[0] < 2:
        raise ValueError("Cannot fit 1D track axis from fewer than 2 valid position samples")

    centered = fit_xy - np.mean(fit_xy, axis=0)
    _, _, vh = np.linalg.svd(centered, full_matrices=False)
    axis = vh[0]
    if axis[np.argmax(np.abs(axis))] < 0:
        axis = -axis

    projected = (xy - np.mean(fit_xy, axis=0)) @ axis
    projected -= np.nanmin(projected[valid_mask])
    return projected


def _running_segments(mask: np.ndarray, time_s: np.ndarray, gap_s: float) -> list[tuple[int, int]]:
    segments: list[tuple[int, int]] = []
    index = 0
    n_samples = int(mask.size)

    while index < n_samples:
        if not mask[index]:
            index += 1
            continue

        start = index
        index += 1
        while index < n_samples and mask[index]:
            dt = time_s[index] - time_s[index - 1]
            if not (np.isfinite(dt) and 0.0 < dt <= gap_s):
                break
            index += 1

        if index - start >= MIN_SEGMENT_LENGTH:
            segments.append((start, index))

    return segments


def _build_position_segments(
    time_s: np.ndarray,
    position_cm: np.ndarray,
    speed_cm_s: np.ndarray,
    segments: Iterable[tuple[int, int]],
) -> list[dict[str, np.ndarray]]:
    return [
        {
            "time_s": time_s[start:stop].astype(float, copy=True),
            "position_cm": position_cm[start:stop].astype(float, copy=True),
            "speed_cm_s": speed_cm_s[start:stop].astype(float, copy=True),
        }
        for start, stop in segments
    ]


def _dx_for_lag(position_cm: np.ndarray, lag: int, dimension: int) -> np.ndarray:
    delta = position_cm[lag:] - position_cm[:-lag]
    if dimension == 1:
        return np.abs(delta[:, 0])
    return np.hypot(delta[:, 0], delta[:, 1])


def _dt_summary(delta_t_s: np.ndarray) -> dict[str, float | int]:
    if delta_t_s.size == 0:
        return {
            "count": 0,
            "mean_s": np.nan,
            "median_s": np.nan,
            "min_s": np.nan,
            "max_s": np.nan,
        }
    return {
        "count": int(delta_t_s.size),
        "mean_s": float(np.mean(delta_t_s)),
        "median_s": float(np.median(delta_t_s)),
        "min_s": float(np.min(delta_t_s)),
        "max_s": float(np.max(delta_t_s)),
    }


def _collect_delta_x_by_lag(
    position_segments: list[dict[str, np.ndarray]],
    dimension: int,
    max_lag: int,
) -> tuple[dict[int, list[np.ndarray]], dict[int, dict[str, float | int]]]:
    delta_x_by_dt: dict[int, list[np.ndarray]] = {}
    delta_t_summary_by_dt: dict[int, dict[str, float | int]] = {}

    for lag in range(1, max_lag + 1):
        dx_arrays: list[np.ndarray] = []
        dt_arrays: list[np.ndarray] = []

        for segment in position_segments:
            time_s = segment["time_s"]
            position_cm = segment["position_cm"]
            if time_s.size <= lag:
                dx_arrays.append(np.empty(0, dtype=float))
                continue

            delta_t_s = time_s[lag:] - time_s[:-lag]
            dx = _dx_for_lag(position_cm, lag, dimension)
            valid = (
                np.isfinite(delta_t_s)
                & np.isfinite(dx)
                & (delta_t_s > 0.0)
                & (delta_t_s <= MAX_DELTA_T_S)
            )
            dx_valid = dx[valid].astype(float, copy=False)
            dx_arrays.append(dx_valid)
            if np.any(valid):
                dt_arrays.append(delta_t_s[valid].astype(float, copy=False))

        delta_x_by_dt[lag] = dx_arrays
        pooled_delta_t = np.concatenate(dt_arrays) if dt_arrays else np.empty(0, dtype=float)
        delta_t_summary_by_dt[lag] = _dt_summary(pooled_delta_t)

    return delta_x_by_dt, delta_t_summary_by_dt


def _compute_metrics(
    delta_x_by_dt: dict[int, list[np.ndarray]],
    delta_t_summary_by_dt: dict[int, dict[str, float | int]],
) -> dict[str, Any]:
    dt_values: list[int] = []
    delta_t_median_s: list[float] = []
    pair_counts: list[int] = []
    msd_cm2: list[float] = []
    rmsd_cm: list[float] = []

    for lag in sorted(delta_x_by_dt):
        dx_arrays = [np.asarray(dx, dtype=float) for dx in delta_x_by_dt[lag]]
        pooled_dx = np.concatenate(dx_arrays) if dx_arrays else np.empty(0, dtype=float)
        pooled_dx = pooled_dx[np.isfinite(pooled_dx)]
        pair_count = int(pooled_dx.size)

        dt_values.append(int(lag))
        pair_counts.append(pair_count)
        delta_t_median_s.append(float(delta_t_summary_by_dt[lag]["median_s"]))
        if pair_count == 0:
            msd_cm2.append(np.nan)
            rmsd_cm.append(np.nan)
            continue

        msd = float(np.mean(np.square(pooled_dx)))
        msd_cm2.append(msd)
        rmsd_cm.append(float(np.sqrt(msd)))

    dt_arr = np.asarray(dt_values, dtype=np.int64)
    delta_t_arr = np.asarray(delta_t_median_s, dtype=float)
    pair_count_arr = np.asarray(pair_counts, dtype=np.int64)
    msd_arr = np.asarray(msd_cm2, dtype=float)
    rmsd_arr = np.asarray(rmsd_cm, dtype=float)

    fit_mask = (
        np.isfinite(delta_t_arr)
        & np.isfinite(rmsd_arr)
        & (delta_t_arr > 0.0)
        & (rmsd_arr > 0.0)
        & (pair_count_arr > 0)
    )
    if np.sum(fit_mask) < 2:
        slope = np.nan
        intercept = np.nan
        rvalue = np.nan
    else:
        fit = linregress(np.log10(delta_t_arr[fit_mask] * 1000.0), np.log10(rmsd_arr[fit_mask]))
        slope = float(fit.slope)
        intercept = float(fit.intercept)
        rvalue = float(fit.rvalue)

    return {
        "dt_values": dt_arr,
        "delta_t_median_s": delta_t_arr,
        "pair_counts": pair_count_arr,
        "msd_cm2": msd_arr,
        "rmsd_cm": rmsd_arr,
        "loglog_rmsd_slope": slope,
        "loglog_rmsd_intercept": intercept,
        "loglog_rmsd_rvalue": rvalue,
    }


def _build_session_payload(session_dir: Path, dataset_key: str, dimension: int) -> dict[str, Any]:
    position_data = _load_position_data(session_dir)
    time_s = position_data[:, 0].astype(float, copy=False)
    x_cm = position_data[:, 1].astype(float, copy=False)
    y_cm = position_data[:, 2].astype(float, copy=False)

    finite_position_mask = np.isfinite(time_s) & np.isfinite(x_cm) & np.isfinite(y_cm)
    run_times = _load_run_times(session_dir) if dataset_key == "pfeiffer1d" else None
    epoch_mask = _epoch_mask(time_s, run_times)
    speed_cm_s = _estimate_speed_cm_s(time_s, x_cm, y_cm)

    if dimension == 1:
        position_1d = _linearize_1d_position(x_cm, y_cm, finite_position_mask & epoch_mask)
        position_cm = position_1d[:, np.newaxis]
        position_definition = "first PCA axis of raw x/y position, shifted to min 0 cm"
    else:
        position_cm = np.column_stack((x_cm, y_cm)).astype(float, copy=False)
        position_definition = "raw x/y position in cm"

    median_dt_s = _median_native_dt(time_s[finite_position_mask])
    gap_s = max(MIN_GAP_S, GAP_MULTIPLIER * median_dt_s)
    max_lag = max(1, int(np.floor(MAX_DELTA_T_S / median_dt_s)))

    running_mask = (
        finite_position_mask
        & epoch_mask
        & np.all(np.isfinite(position_cm), axis=1)
        & np.isfinite(speed_cm_s)
        & (speed_cm_s > SPEED_THRESHOLD_CM_S)
    )
    segments = _running_segments(running_mask, time_s, gap_s)
    position_segments = _build_position_segments(time_s, position_cm, speed_cm_s, segments)
    delta_x_by_dt, delta_t_summary_by_dt = _collect_delta_x_by_lag(
        position_segments,
        dimension,
        max_lag,
    )
    metrics = _compute_metrics(delta_x_by_dt, delta_t_summary_by_dt)
    trajectory_lengths = np.asarray(
        [segment["time_s"].size for segment in position_segments],
        dtype=np.int64,
    )
    running_segment_sample_count = int(np.sum(trajectory_lengths))

    run_epoch_count = int(run_times.shape[0]) if run_times is not None else 1
    return {
        RUNNING_STATE_NAME: {
            "trajectory_lengths": trajectory_lengths,
            "position_time_segments": position_segments,
            "delta_x_by_dt": delta_x_by_dt,
            "delta_t_summary_by_dt": delta_t_summary_by_dt,
            "metrics": metrics,
        },
        "meta": {
            "session_id": _session_id(session_dir),
            "dataset": dataset_key,
            "dimension": dimension,
            "source_dir": str(session_dir),
            "source_position_file": str(session_dir / "Position_Data.mat"),
            "run_epoch_count": run_epoch_count,
            "position_definition": position_definition,
            "position_sample_count": int(time_s.size),
            "finite_position_sample_count": int(np.sum(finite_position_mask)),
            "running_sample_count": int(np.sum(running_mask)),
            "running_segment_sample_count": running_segment_sample_count,
            "running_segment_count": int(len(position_segments)),
            "median_native_dt_s": median_dt_s,
            "gap_threshold_s": gap_s,
            "max_lag": int(max_lag),
        },
    }


def _build_dataset_payload(dataset_key: str, root: Path, session_glob: str, dimension: int) -> dict[str, Any]:
    session_dirs = _dataset_session_dirs(root, session_glob)
    if len(session_dirs) != EXPECTED_SESSION_COUNTS[dataset_key]:
        raise ValueError(
            f"{dataset_key}: expected {EXPECTED_SESSION_COUNTS[dataset_key]} sessions, "
            f"found {len(session_dirs)} under {root}"
        )

    payload: dict[str, Any] = {}
    for session_dir in session_dirs:
        session_id = _session_id(session_dir)
        payload[session_id] = _build_session_payload(session_dir, dataset_key, dimension)
        state_payload = payload[session_id][RUNNING_STATE_NAME]
        metrics = state_payload["metrics"]
        print(
            f"{session_id}: segments={payload[session_id]['meta']['running_segment_count']} "
            f"samples={payload[session_id]['meta']['running_segment_sample_count']} "
            f"lags={metrics['dt_values'].size} "
            f"slope={metrics['loglog_rmsd_slope']:.3f}"
        )
    return payload


def build_run_behavior_artifact() -> dict[str, Any]:
    payload = {
        "pfeiffer1d": _build_dataset_payload("pfeiffer1d", PFEIFFER_1D_ROOT, "Linear*", 1),
        "pfeiffer2d": _build_dataset_payload("pfeiffer2d", PFEIFFER_2D_ROOT, "Open*", 2),
    }
    return {
        "meta": {
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "source_datasets": {
                "pfeiffer1d": str(PFEIFFER_1D_ROOT),
                "pfeiffer2d": str(PFEIFFER_2D_ROOT),
            },
            "speed_threshold_cm_s": SPEED_THRESHOLD_CM_S,
            "max_delta_t_s": MAX_DELTA_T_S,
            "dt_key_unit": "native_tracking_frame_lag",
            "dx_unit": "cm",
            "msd_unit": "cm^2",
            "rmsd_unit": "cm",
            "position_smoothing": "none",
            "speed_estimator": "raw finite differences on x/y position",
            "filter_definition": (
                "inside awake/run epoch where available, finite raw position, "
                "estimated speed > 5 cm/s"
            ),
            "dx_definition": {
                "pfeiffer1d": "abs(position_1d[t+lag] - position_1d[t])",
                "pfeiffer2d": "sqrt(dx**2 + dy**2)",
            },
        },
        "payload": payload,
    }


def _save_pickle(payload: Any, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("wb") as handle:
        pickle.dump(payload, handle, protocol=pickle.HIGHEST_PROTOCOL)


def _load_pickle(path: Path) -> Any:
    with path.open("rb") as handle:
        return pickle.load(handle)


def _validate_state_payload(dataset_key: str, session_id: str, state_payload: dict[str, Any]) -> None:
    trajectory_lengths = state_payload["trajectory_lengths"]
    if not isinstance(trajectory_lengths, np.ndarray) or trajectory_lengths.ndim != 1:
        raise TypeError(f"{dataset_key}/{session_id}: trajectory_lengths must be a 1D ndarray")
    if trajectory_lengths.size == 0:
        raise ValueError(f"{dataset_key}/{session_id}: no running segments survived filtering")

    metrics = state_payload["metrics"]
    dt_values = metrics["dt_values"]
    if dt_values.ndim != 1 or dt_values.size == 0:
        raise ValueError(f"{dataset_key}/{session_id}: missing dt values")
    if not np.array_equal(dt_values, np.arange(1, dt_values.size + 1, dtype=np.int64)):
        raise ValueError(f"{dataset_key}/{session_id}: dt values are not contiguous native lags")

    slope = float(metrics["loglog_rmsd_slope"])
    if not np.isfinite(slope):
        raise ValueError(f"{dataset_key}/{session_id}: non-finite log-log RMSD slope")
    if np.any(metrics["pair_counts"] <= 0):
        raise ValueError(f"{dataset_key}/{session_id}: at least one lag has no valid pairs")
    if np.any(~np.isfinite(metrics["msd_cm2"])) or np.any(metrics["msd_cm2"] < 0.0):
        raise ValueError(f"{dataset_key}/{session_id}: invalid MSD values")
    if np.any(~np.isfinite(metrics["rmsd_cm"])) or np.any(metrics["rmsd_cm"] < 0.0):
        raise ValueError(f"{dataset_key}/{session_id}: invalid RMSD values")

    expected_segment_count = int(trajectory_lengths.size)
    delta_x_by_dt = state_payload["delta_x_by_dt"]
    delta_t_summary_by_dt = state_payload["delta_t_summary_by_dt"]
    if set(delta_x_by_dt) != set(int(dt) for dt in dt_values):
        raise ValueError(f"{dataset_key}/{session_id}: delta_x_by_dt keys do not match dt_values")
    if set(delta_t_summary_by_dt) != set(int(dt) for dt in dt_values):
        raise ValueError(f"{dataset_key}/{session_id}: delta_t_summary_by_dt keys do not match dt_values")

    for lag in dt_values:
        lag_int = int(lag)
        dx_arrays = delta_x_by_dt[lag_int]
        if len(dx_arrays) != expected_segment_count:
            raise ValueError(
                f"{dataset_key}/{session_id}/lag={lag_int}: expected "
                f"{expected_segment_count} dx arrays, got {len(dx_arrays)}"
            )
        pair_count = 0
        for dx in dx_arrays:
            dx_arr = np.asarray(dx, dtype=float)
            if dx_arr.ndim != 1:
                raise ValueError(f"{dataset_key}/{session_id}/lag={lag_int}: dx array is not 1D")
            if np.any(~np.isfinite(dx_arr)) or np.any(dx_arr < 0.0):
                raise ValueError(f"{dataset_key}/{session_id}/lag={lag_int}: invalid dx values")
            pair_count += int(dx_arr.size)
        if pair_count != int(delta_t_summary_by_dt[lag_int]["count"]):
            raise ValueError(f"{dataset_key}/{session_id}/lag={lag_int}: pair-count mismatch")


def validate_artifact(artifact: dict[str, Any]) -> None:
    if set(artifact) != {"meta", "payload"}:
        raise ValueError(f"Unexpected artifact keys: {sorted(artifact)}")

    payload = artifact["payload"]
    if set(payload) != set(EXPECTED_SESSION_COUNTS):
        raise ValueError(f"Unexpected dataset keys: {sorted(payload)}")

    for dataset_key, expected_count in EXPECTED_SESSION_COUNTS.items():
        dataset_payload = payload[dataset_key]
        if len(dataset_payload) != expected_count:
            raise ValueError(
                f"{dataset_key}: expected {expected_count} sessions, got {len(dataset_payload)}"
            )
        for session_id, session_payload in dataset_payload.items():
            if set(session_payload) != {RUNNING_STATE_NAME, "meta"}:
                raise ValueError(f"{dataset_key}/{session_id}: unexpected session keys")
            _validate_state_payload(dataset_key, session_id, session_payload[RUNNING_STATE_NAME])


def _iter_session_metrics(artifact: dict[str, Any]) -> Iterable[tuple[str, str, dict[str, Any]]]:
    for dataset_key in ("pfeiffer1d", "pfeiffer2d"):
        for session_id, session_payload in artifact["payload"][dataset_key].items():
            yield dataset_key, session_id, session_payload[RUNNING_STATE_NAME]["metrics"]


def _nanmean_axis0(values: np.ndarray) -> np.ndarray:
    valid = np.isfinite(values)
    counts = np.sum(valid, axis=0)
    sums = np.sum(np.where(valid, values, 0.0), axis=0)
    output = np.full(values.shape[1], np.nan, dtype=float)
    np.divide(sums, counts, out=output, where=counts > 0)
    return output


def _nanstd_axis0(values: np.ndarray, mean: np.ndarray) -> np.ndarray:
    valid = np.isfinite(values)
    counts = np.sum(valid, axis=0)
    diffs = np.where(valid, values - mean[np.newaxis, :], 0.0)
    sums = np.sum(np.square(diffs), axis=0)
    output = np.full(values.shape[1], np.nan, dtype=float)
    np.divide(sums, counts, out=output, where=counts > 0)
    return np.sqrt(output)


def _common_plot_dt_grid_ms(artifact: dict[str, Any]) -> np.ndarray:
    native_dt_values: list[float] = []
    max_dt_values: list[float] = []

    for dataset_payload in artifact["payload"].values():
        for session_payload in dataset_payload.values():
            native_dt_ms = float(session_payload["meta"]["median_native_dt_s"]) * 1000.0
            metrics = session_payload[RUNNING_STATE_NAME]["metrics"]
            x_ms = np.asarray(metrics["delta_t_median_s"], dtype=float) * 1000.0
            x_ms = x_ms[np.isfinite(x_ms) & (x_ms > 0.0)]
            if not np.isfinite(native_dt_ms) or native_dt_ms <= 0.0 or x_ms.size == 0:
                continue
            native_dt_values.append(native_dt_ms)
            max_dt_values.append(float(np.max(x_ms)))

    if not native_dt_values or not max_dt_values:
        raise ValueError("Cannot build common Δt grid: no finite session Δt values")

    grid_step_ms = float(np.min(native_dt_values))
    max_common_dt_ms = float(np.min(max_dt_values))
    grid_size = int(np.floor(max_common_dt_ms / grid_step_ms))
    if grid_size < 2:
        raise ValueError(
            f"Common Δt grid is too short: step={grid_step_ms}, max={max_common_dt_ms}"
        )
    return grid_step_ms * np.arange(1, grid_size + 1, dtype=float)


def _dataset_curve_summary(artifact: dict[str, Any], dataset_key: str) -> dict[str, np.ndarray]:
    plot_dt_grid_ms = _common_plot_dt_grid_ms(artifact)
    x_rows: list[np.ndarray] = []
    msd_rows: list[np.ndarray] = []
    rmsd_rows: list[np.ndarray] = []

    for _dataset_key, _session_id, metrics in _iter_session_metrics(artifact):
        if _dataset_key != dataset_key:
            continue
        x_ms = np.asarray(metrics["delta_t_median_s"], dtype=float) * 1000.0
        msd_cm2 = np.asarray(metrics["msd_cm2"], dtype=float)
        rmsd_cm = np.asarray(metrics["rmsd_cm"], dtype=float)
        valid = (
            np.isfinite(x_ms)
            & (x_ms > 0.0)
            & np.isfinite(msd_cm2)
            & np.isfinite(rmsd_cm)
            & (rmsd_cm > 0.0)
        )
        if np.sum(valid) < 2:
            continue

        x_valid = x_ms[valid]
        sort_order = np.argsort(x_valid)
        x_valid = x_valid[sort_order]
        msd_valid = msd_cm2[valid][sort_order]
        rmsd_valid = rmsd_cm[valid][sort_order]

        in_range = (plot_dt_grid_ms >= x_valid[0]) & (plot_dt_grid_ms <= x_valid[-1])
        msd_interp = np.full(plot_dt_grid_ms.shape, np.nan, dtype=float)
        rmsd_interp = np.full(plot_dt_grid_ms.shape, np.nan, dtype=float)
        msd_interp[in_range] = np.interp(plot_dt_grid_ms[in_range], x_valid, msd_valid)
        rmsd_interp[in_range] = np.interp(plot_dt_grid_ms[in_range], x_valid, rmsd_valid)

        x_rows.append(plot_dt_grid_ms.copy())
        msd_rows.append(msd_interp)
        rmsd_rows.append(rmsd_interp)

    x = np.vstack(x_rows)
    msd = np.vstack(msd_rows)
    log_rmsd = np.log10(np.vstack(rmsd_rows))
    session_support_counts = np.sum(np.isfinite(msd), axis=0).astype(np.int64, copy=False)
    x_mean = _nanmean_axis0(x)
    msd_mean = _nanmean_axis0(msd)
    log_rmsd_mean = _nanmean_axis0(log_rmsd)

    return {
        "x_ms_mean": x_mean,
        "msd_mean": msd_mean,
        "msd_std": _nanstd_axis0(msd, msd_mean),
        "session_support_counts": session_support_counts,
        "log_x_mean": np.log10(x_mean),
        "log_rmsd_mean": log_rmsd_mean,
        "log_rmsd_std": _nanstd_axis0(log_rmsd, log_rmsd_mean),
    }


def _plot_run_behavior(artifact: dict[str, Any], output_base: Path) -> list[Path]:
    fig, axes = plt.subplots(1, 3, figsize=(21, 6), constrained_layout=True)

    for dataset_key in ("pfeiffer1d", "pfeiffer2d"):
        color = DATASET_COLORS[dataset_key]
        summary = _dataset_curve_summary(artifact, dataset_key)

        valid_msd = (
            np.isfinite(summary["x_ms_mean"])
            & np.isfinite(summary["msd_mean"])
            & np.isfinite(summary["msd_std"])
            & (summary["session_support_counts"] >= MIN_PLOT_SESSION_SUPPORT)
        )
        x_ms = summary["x_ms_mean"][valid_msd]
        msd_mean = summary["msd_mean"][valid_msd]
        msd_std = summary["msd_std"][valid_msd]

        axes[0].plot(
            x_ms,
            msd_mean,
            linestyle="-",
            marker="o",
            linewidth=LINE_WIDTH,
            markersize=LINE_MARKER_SIZE,
            color=color,
            label=DATASET_LABELS[dataset_key],
        )
        axes[0].fill_between(
            x_ms,
            msd_mean - msd_std,
            msd_mean + msd_std,
            color=color,
            alpha=STD_ALPHA,
        )

        valid_log = (
            np.isfinite(summary["log_x_mean"])
            & np.isfinite(summary["log_rmsd_mean"])
            & np.isfinite(summary["log_rmsd_std"])
            & (summary["session_support_counts"] >= MIN_PLOT_SESSION_SUPPORT)
        )
        log_x = summary["log_x_mean"][valid_log]
        log_rmsd_mean = summary["log_rmsd_mean"][valid_log]
        log_rmsd_std = summary["log_rmsd_std"][valid_log]

        axes[1].plot(
            log_x,
            log_rmsd_mean,
            linestyle="-",
            marker="o",
            linewidth=LINE_WIDTH,
            markersize=LINE_MARKER_SIZE,
            color=color,
        )
        axes[1].fill_between(
            log_x,
            log_rmsd_mean - log_rmsd_std,
            log_rmsd_mean + log_rmsd_std,
            color=color,
            alpha=STD_ALPHA,
        )

    slopes_by_dataset: dict[str, list[float]] = {"pfeiffer1d": [], "pfeiffer2d": []}
    for dataset_key, _session_id, metrics in _iter_session_metrics(artifact):
        slopes_by_dataset[dataset_key].append(float(metrics["loglog_rmsd_slope"]))

    rng = np.random.default_rng(20260425)
    for x_index, dataset_key in enumerate(("pfeiffer1d", "pfeiffer2d")):
        slopes = np.asarray(slopes_by_dataset[dataset_key], dtype=float)
        jitter = rng.normal(0.0, 0.025, size=slopes.size)
        axes[2].scatter(
            np.full(slopes.size, x_index, dtype=float) + jitter,
            slopes,
            s=180,
            color=DATASET_COLORS[dataset_key],
            edgecolors="w",
            linewidths=1.5,
            alpha=1.0,
            label=DATASET_LABELS[dataset_key],
        )
        axes[2].hlines(
            float(np.mean(slopes)),
            x_index - 0.22,
            x_index + 0.22,
            colors=DATASET_COLORS[dataset_key],
            linestyles="--",
            linewidth=LINE_WIDTH,
        )

    axes[0].set_xlabel(r"$\Delta t$ (ms)")
    axes[0].set_ylabel(r"MSD (cm$^2$)")
    axes[0].legend(loc="best")

    axes[1].set_xlabel(r"$\log_{10}(\Delta t\ \mathrm{ms})$")
    axes[1].set_ylabel(r"$\log_{10}(\mathrm{RMSD}\ \mathrm{cm})$")

    axes[2].set_xlim(-0.5, 1.5)
    axes[2].set_ylim(0.2, 1.2)
    axes[2].set_xticks([0, 1])
    axes[2].set_xticklabels([DATASET_LABELS["pfeiffer1d"], DATASET_LABELS["pfeiffer2d"]])
    axes[2].set_ylabel("Log-log RMSD slope")

    for axis in axes:
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)
        axis.set_box_aspect(1)

    output_base.parent.mkdir(parents=True, exist_ok=True)
    saved_paths: list[Path] = []
    for suffix in FIGURE_OUTPUT_FORMATS:
        output_path = output_base.with_suffix(f".{suffix}")
        save_kwargs: dict[str, Any] = {"bbox_inches": "tight"}
        if suffix == "png":
            save_kwargs["dpi"] = 300
        fig.savefig(output_path, **save_kwargs)
        saved_paths.append(output_path)
    plt.close(fig)
    return saved_paths


def _print_artifact_summary(artifact: dict[str, Any], artifact_path: Path, figure_paths: list[Path]) -> None:
    print(f"Saved running behavior artifact to {artifact_path}")
    for dataset_key in ("pfeiffer1d", "pfeiffer2d"):
        slopes: list[float] = []
        running_segment_samples = 0
        running_segments = 0
        for session_payload in artifact["payload"][dataset_key].values():
            slopes.append(float(session_payload[RUNNING_STATE_NAME]["metrics"]["loglog_rmsd_slope"]))
            running_segment_samples += int(session_payload["meta"]["running_segment_sample_count"])
            running_segments += int(session_payload["meta"]["running_segment_count"])
        print(
            f"{dataset_key}: sessions={len(slopes)} segments={running_segments} "
            f"samples={running_segment_samples} mean_slope={np.mean(slopes):.3f}"
        )
    print("Saved figures: " + ", ".join(str(path) for path in figure_paths))


def main() -> None:
    artifact = build_run_behavior_artifact()
    validate_artifact(artifact)

    artifact_path = OUTPUT_DIR / ARTIFACT_FILENAME
    _save_pickle(artifact, artifact_path)
    saved_artifact = _load_pickle(artifact_path)
    validate_artifact(saved_artifact)

    figure_paths = _plot_run_behavior(saved_artifact, OUTPUT_DIR / FIGURE_BASENAME)
    _print_artifact_summary(saved_artifact, artifact_path, figure_paths)


if __name__ == "__main__":
    main()
