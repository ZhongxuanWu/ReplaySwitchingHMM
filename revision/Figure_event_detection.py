#!/usr/bin/env python3
"""Compare LFP ripple detection against MUA population bursts."""

from __future__ import annotations

import csv
import os
import pickle
import sys
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.stats import zscore

import Figure_dynamics_class as dynamics_class
import Figure_replay_speed as replay_speed_figure
from Process_agg_artifacts import SESSION_CONFIG, STATE_ORDER


DATASET_ROOT = Path.home() / "Datasets" / "Neural_data" / "Pfeiffer1D"
OUTPUT_DIRNAME = "event_detection"
COMPARISON_DIRNAME = "mua_vs_lfp"
POSTPROCESSED_COMPARISON_DIRNAME = "mua_vs_postprocessed"
SUBSET_DYNAMICS_OUTPUT_SUBPATH = Path(OUTPUT_DIRNAME) / "dynamics_class"
SUBSET_REPLAY_SPEED_OUTPUT_SUBPATH = Path(OUTPUT_DIRNAME) / "replay_speed"
SUMMARY_FILENAME = "event_detection_summary.csv"
COMPARISON_FILENAME = "event_detection_comparison_by_session.pkl"
FIGURE_STEM = "event_detection_consistency"
IOU_FIGURE_STEM = "event_detection_iou_distribution"
AGGREGATE_ARTIFACT_FILENAME = "hybrid_drift_diffusion_by_brain_state.pkl"
DD_SUBSET_ARTIFACT_FILENAME = "hybrid_drift_diffusion_dd_ripples_by_brain_state.pkl"
MUA_MATCHED_SUBSET_ARTIFACT_FILENAME = "hybrid_drift_diffusion_mua_matched_ripples_by_brain_state.pkl"
MUA_MATCHED_DD_SUBSET_ARTIFACT_FILENAME = (
    "hybrid_drift_diffusion_mua_matched_dd_ripples_by_brain_state.pkl"
)

KERNEL_WID = 0.0125
ZSCORE_THRE = 3.0
DURATION_LOW_MS = 50.0
DURATION_HIGH_MS = 2000.0
SPEED_THRE = 5.0
REPLAY_TIME_WINDOW = 0.01
REPLAY_TIME_WINDOW_MOV = 0.01
POSTPROCESS_TIME_LEN_THRE_S = 0.05
POSTPROCESS_FIRE_THRE = 2.0
POSTPROCESS_TRIM_ZERO_FLANKS = False
POSTPROCESS_TRIM_LOW_FIRING_FLANKS = True

MATCH_COLORS = {
    "matched": "#7F7F7F",
    "lfp_only": "#4C78A8",
    "mua_only": "#F58518",
}
SESSION_POINT_COLOR = "#4C78A8"
SUMMARY_METRIC_FIELDS = [
    "lfp_count",
    "mua_count",
    "matched_count",
    "lfp_only_count",
    "mua_only_count",
    "event_union_count",
    "match_fraction_lfp",
    "match_fraction_mua",
    "event_overlap_fraction",
    "bin_intersection",
    "bin_union",
    "bin_jaccard",
]


def _session_dataset_dir(session_id: str) -> Path:
    rat_name, track_name = session_id.split("_")
    return DATASET_ROOT / rat_name.replace("rat", "Rat") / track_name.capitalize()


def _as_epoch_sequences(values: np.ndarray) -> list[np.ndarray]:
    if isinstance(values, np.ndarray) and values.dtype == object:
        return [np.asarray(epoch, dtype=float) for epoch in values.tolist()]
    return [np.asarray(values, dtype=float)]


def _load_processed_payload(processed_path: Path) -> dict[str, Any]:
    with np.load(processed_path, allow_pickle=True) as loaded:
        payload = {
            "spike_raster_replay": loaded["spike_raster_replay"].astype(float, copy=False),
            "time_bin_size_replay": float(loaded["time_bin_size_replay"]),
            "time_bin_edges_replay": loaded["time_bin_edges_replay"].astype(float, copy=False),
            "time_bin_centers_replay": loaded["time_bin_centers_replay"].astype(float, copy=False),
            "time_bin_edges": loaded["time_bin_edges"],
            "time_bin_centers": loaded["time_bin_centers"],
            "speed_intp": loaded["speed_intp"],
        }
    return payload


def _build_combined_replay_raster(
    spike_raster_replay: np.ndarray,
    time_bin_size_replay: float,
    time_bin_edges_replay: np.ndarray,
    time_bin_centers_replay: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    ratio = int(round(REPLAY_TIME_WINDOW / time_bin_size_replay))
    ratio_mov = int(round(REPLAY_TIME_WINDOW_MOV / time_bin_size_replay))
    if not np.isclose(ratio * time_bin_size_replay, REPLAY_TIME_WINDOW):
        raise ValueError(
            f"Replay time window {REPLAY_TIME_WINDOW} is not divisible by time bin {time_bin_size_replay}"
        )
    if not np.isclose(ratio_mov * time_bin_size_replay, REPLAY_TIME_WINDOW_MOV):
        raise ValueError(
            f"Replay advance {REPLAY_TIME_WINDOW_MOV} is not divisible by time bin {time_bin_size_replay}"
        )
    if ratio != ratio_mov:
        raise ValueError("This analysis expects non-overlapping 10 ms replay bins")

    n_rows = 1 + int((spike_raster_replay.shape[0] - ratio) / ratio_mov)
    spike_raster_combine = np.zeros((n_rows, spike_raster_replay.shape[1]), dtype=float)
    time_bin_centers_combine = np.zeros(n_rows, dtype=float)
    time_bin_edges_combine = np.zeros(n_rows + 1, dtype=float)

    for row in range(n_rows):
        start = ratio_mov * row
        stop = start + ratio
        spike_raster_combine[row] = np.sum(spike_raster_replay[start:stop], axis=0)
        time_bin_centers_combine[row] = np.mean(time_bin_centers_replay[start:stop])
        time_bin_edges_combine[row] = time_bin_edges_replay[start]

    time_bin_edges_combine[-1] = time_bin_edges_replay[ratio_mov * (n_rows - 1) + ratio]
    return spike_raster_combine, time_bin_centers_combine, time_bin_edges_combine


def _load_run_epochs(
    time_bin_edges: np.ndarray,
    time_bin_centers: np.ndarray,
    speed_intp: np.ndarray,
) -> tuple[list[tuple[float, float]], list[np.ndarray], list[np.ndarray]]:
    edge_epochs = _as_epoch_sequences(time_bin_edges)
    center_epochs = _as_epoch_sequences(time_bin_centers)
    speed_epochs = _as_epoch_sequences(speed_intp)

    if not (len(edge_epochs) == len(center_epochs) == len(speed_epochs)):
        raise ValueError("Run epoch arrays have inconsistent lengths")

    run_times = [(float(edges[0]), float(edges[-1])) for edges in edge_epochs]
    return run_times, center_epochs, speed_epochs


def _find_segments(mask: np.ndarray) -> list[tuple[int, int]]:
    mask = np.asarray(mask, dtype=bool)
    if mask.ndim != 1:
        raise ValueError(f"Expected a 1D boolean mask, got shape {mask.shape}")
    if mask.size == 0:
        return []

    starts = np.flatnonzero(mask & ~np.r_[False, mask[:-1]])
    ends = np.flatnonzero(mask & ~np.r_[mask[1:], False])
    return list(zip(starts.tolist(), ends.tolist()))


def _extend_threshold_to_mean(zscore_data: np.ndarray, threshold: float) -> list[tuple[int, int]]:
    above_mean_segments = _find_segments(zscore_data >= 0.0)
    above_threshold_segments = _find_segments(zscore_data >= threshold)

    extended_segments: list[tuple[int, int]] = []
    seen: set[tuple[int, int]] = set()
    for start_thr, end_thr in above_threshold_segments:
        for start_mean, end_mean in above_mean_segments:
            if start_mean <= start_thr and end_thr <= end_mean:
                mean_segment = (start_mean, end_mean)
                if mean_segment not in seen:
                    seen.add(mean_segment)
                    extended_segments.append(mean_segment)
                break
    return extended_segments


def _evaluate_event_retention(
    start_time: float,
    end_time: float,
    event_timepoints: np.ndarray,
    run_times: list[tuple[float, float]],
    run_centers: list[np.ndarray],
    speed_epochs: list[np.ndarray],
    apply_speed_threshold: bool,
) -> tuple[bool, float]:
    if len(run_times) == 1:
        run_start, run_end = run_times[0]
        outside = (end_time < run_start) or (start_time > run_end)
        if outside:
            return True, float("nan")

        centers = run_centers[0]
        speed = speed_epochs[0]
        mean_speed = float(np.mean(np.interp(event_timepoints, centers, speed)))
        if apply_speed_threshold and mean_speed >= SPEED_THRE:
            return False, mean_speed
        return True, mean_speed

    outside_all = all((end_time < run_start) or (start_time > run_end) for run_start, run_end in run_times)
    if outside_all:
        return True, float("nan")

    for (run_start, run_end), centers, speed in zip(run_times, run_centers, speed_epochs):
        if start_time >= run_start and end_time <= run_end:
            mean_speed = float(np.mean(np.interp(event_timepoints, centers, speed)))
            if apply_speed_threshold and mean_speed >= SPEED_THRE:
                return False, mean_speed
            return True, mean_speed

    return False, float("nan")


def _build_event_payload(
    start_ids: list[int],
    end_ids: list[int],
    start_times: list[float],
    end_times: list[float],
    spike_raster_combine: np.ndarray,
    mean_speeds: list[float],
    duration_ms: list[float],
) -> dict[str, np.ndarray]:
    ripples = [
        spike_raster_combine[start_id : end_id + 1].copy()
        for start_id, end_id in zip(start_ids, end_ids)
    ]
    return {
        "start_ids": np.asarray(start_ids, dtype=np.int64),
        "end_ids": np.asarray(end_ids, dtype=np.int64),
        "start_times": np.asarray(start_times, dtype=float),
        "end_times": np.asarray(end_times, dtype=float),
        "mean_speeds": np.asarray(mean_speeds, dtype=float),
        "duration_ms": np.asarray(duration_ms, dtype=float),
        "ripples": np.asarray(ripples, dtype=object),
    }


def _load_lfp_events(
    ripples_path: Path,
    combined_time_centers: np.ndarray,
    run_times: list[tuple[float, float]],
    run_centers: list[np.ndarray],
    speed_epochs: list[np.ndarray],
) -> dict[str, np.ndarray]:
    with np.load(ripples_path, allow_pickle=True) as loaded:
        lfp_time_centers = loaded["time_bin_centers_replay"].astype(float, copy=False)
        if lfp_time_centers.shape != combined_time_centers.shape or not np.allclose(
            lfp_time_centers, combined_time_centers
        ):
            raise ValueError(f"{ripples_path}: replay time centers do not match the recomputed 10 ms grid")

        start_ids = loaded["start_ids"].astype(np.int64, copy=False)
        end_ids = loaded["end_ids"].astype(np.int64, copy=False)
        start_times = loaded["start_times"].astype(float, copy=False)
        end_times = loaded["end_times"].astype(float, copy=False)
        ripples = loaded["ripples"]

    mean_speeds: list[float] = []
    duration_ms = ((end_times - start_times) * 1000.0).tolist()

    for start_id, end_id, start_time, end_time in zip(start_ids, end_ids, start_times, end_times):
        event_timepoints = combined_time_centers[start_id : end_id + 1]
        keep_event, mean_speed = _evaluate_event_retention(
            float(start_time),
            float(end_time),
            event_timepoints,
            run_times,
            run_centers,
            speed_epochs,
            apply_speed_threshold=False,
        )
        if not keep_event:
            raise ValueError(
                f"{ripples_path}: existing LFP event ({start_time:.3f}, {end_time:.3f}) "
                "does not satisfy the expected whole-session retention rule"
            )
        mean_speeds.append(mean_speed)

    return {
        "start_ids": start_ids,
        "end_ids": end_ids,
        "start_times": start_times,
        "end_times": end_times,
        "mean_speeds": np.asarray(mean_speeds, dtype=float),
        "duration_ms": np.asarray(duration_ms, dtype=float),
        "ripples": ripples,
    }


def _postprocess_ripple_bounds(ripple: np.ndarray) -> tuple[int, int] | None:
    if POSTPROCESS_TRIM_ZERO_FLANKS and POSTPROCESS_TRIM_LOW_FIRING_FLANKS:
        raise ValueError("Post-processing cannot trim zero flanks and low-firing flanks at the same time")

    spike_sum = np.sum(ripple, axis=1)
    if POSTPROCESS_TRIM_ZERO_FLANKS:
        non_zero = spike_sum > 0
        if np.sum(non_zero) == 0:
            return None
        start_offset = int(np.argmax(non_zero))
        end_offset = int(len(non_zero) - 1 - np.argmax(non_zero[::-1]))
        if REPLAY_TIME_WINDOW * (end_offset + 1 - start_offset) < POSTPROCESS_TIME_LEN_THRE_S:
            return None
        return start_offset, end_offset

    if POSTPROCESS_TRIM_LOW_FIRING_FLANKS:
        high_fire = (spike_sum / (ripple.shape[1] * REPLAY_TIME_WINDOW)) > POSTPROCESS_FIRE_THRE
        if np.sum(high_fire) < 5:
            return None
        start_offset = int(np.argmax(high_fire))
        end_offset = int(len(high_fire) - 1 - np.argmax(high_fire[::-1]))
        if REPLAY_TIME_WINDOW * (end_offset + 1 - start_offset) < POSTPROCESS_TIME_LEN_THRE_S:
            return None
        return start_offset, end_offset

    if REPLAY_TIME_WINDOW * ripple.shape[0] < POSTPROCESS_TIME_LEN_THRE_S:
        return None
    return 0, ripple.shape[0] - 1


def _regenerate_postprocessed_lfp_events(
    ripples_path: Path,
    combined_time_centers: np.ndarray,
    combined_time_edges: np.ndarray,
) -> dict[str, np.ndarray]:
    with np.load(ripples_path, allow_pickle=True) as loaded:
        lfp_time_centers = loaded["time_bin_centers_replay"].astype(float, copy=False)
        if lfp_time_centers.shape != combined_time_centers.shape or not np.allclose(
            lfp_time_centers, combined_time_centers
        ):
            raise ValueError(f"{ripples_path}: replay time centers do not match the recomputed 10 ms grid")

        raw_start_ids = loaded["start_ids"].astype(np.int64, copy=False)
        raw_end_ids = loaded["end_ids"].astype(np.int64, copy=False)
        raw_ripples = loaded["ripples"]

    raw_ripple_indices: list[int] = []
    start_ids: list[int] = []
    end_ids: list[int] = []
    start_times: list[float] = []
    end_times: list[float] = []
    duration_ms: list[float] = []
    ripples: list[np.ndarray] = []

    for raw_index, (raw_start_id, raw_end_id, raw_ripple) in enumerate(
        zip(raw_start_ids, raw_end_ids, raw_ripples)
    ):
        trimmed_bounds = _postprocess_ripple_bounds(raw_ripple)
        if trimmed_bounds is None:
            continue

        start_offset, end_offset = trimmed_bounds
        time_ids = np.arange(raw_start_id, raw_end_id + 1, dtype=np.int64)
        if len(time_ids) != raw_ripple.shape[0]:
            raise ValueError(
                f"{ripples_path}: raw ripple {raw_index} has {raw_ripple.shape[0]} rows "
                f"but spans {len(time_ids)} replay bins"
            )

        cropped_time_ids = time_ids[start_offset : end_offset + 1]
        cropped_start_id = int(cropped_time_ids[0])
        cropped_end_id = int(cropped_time_ids[-1])
        cropped_start_time = float(combined_time_edges[cropped_start_id])
        cropped_end_time = float(combined_time_edges[cropped_end_id + 1])
        cropped_duration_ms = (cropped_end_time - cropped_start_time) * 1000.0

        raw_ripple_indices.append(raw_index)
        start_ids.append(cropped_start_id)
        end_ids.append(cropped_end_id)
        start_times.append(cropped_start_time)
        end_times.append(cropped_end_time)
        duration_ms.append(cropped_duration_ms)
        ripples.append(raw_ripple[start_offset : end_offset + 1].copy())

    return {
        "raw_ripple_indices": np.asarray(raw_ripple_indices, dtype=np.int64),
        "start_ids": np.asarray(start_ids, dtype=np.int64),
        "end_ids": np.asarray(end_ids, dtype=np.int64),
        "start_times": np.asarray(start_times, dtype=float),
        "end_times": np.asarray(end_times, dtype=float),
        "duration_ms": np.asarray(duration_ms, dtype=float),
        "ripples": np.asarray(ripples, dtype=object),
    }


def _load_aggregate_postprocessed_spike_trains(
    session_id: str,
    aggregate_artifact_path: Path,
) -> list[np.ndarray]:
    aggregate_payload = _load_pickle(aggregate_artifact_path)
    if session_id not in aggregate_payload:
        raise KeyError(f"{aggregate_artifact_path}: missing session {session_id}")

    session_payload = aggregate_payload[session_id]
    state_spike_trains: dict[str, list[np.ndarray]] = {}
    state_offsets: dict[str, int] = {}
    for state in STATE_ORDER:
        if state not in session_payload:
            raise KeyError(f"{aggregate_artifact_path}: {session_id} is missing state {state}")
        state_spike_trains[state] = session_payload[state]["spike_trains"]
        state_offsets[state] = 0

    if session_id not in SESSION_CONFIG:
        raise KeyError(f"Missing session range configuration for {session_id}")

    ordered_ranges: list[tuple[int, int, str]] = []
    for state in STATE_ORDER:
        for start, end in SESSION_CONFIG[session_id]["ranges"][state]:
            ordered_ranges.append((start, end, state))
    ordered_ranges.sort(key=lambda item: (item[0], item[1], item[2]))

    flattened_spike_trains: list[np.ndarray] = []
    for start, end, state in ordered_ranges:
        interval_len = end - start
        offset = state_offsets[state]
        state_slice = state_spike_trains[state][offset : offset + interval_len]
        if len(state_slice) != interval_len:
            raise ValueError(
                f"{aggregate_artifact_path}: {session_id} {state} range {(start, end)} "
                f"expected {interval_len} spike trains, got {len(state_slice)}"
            )
        flattened_spike_trains.extend(state_slice)
        state_offsets[state] += interval_len

    for state in STATE_ORDER:
        if state_offsets[state] != len(state_spike_trains[state]):
            raise ValueError(
                f"{aggregate_artifact_path}: {session_id} {state} consumed {state_offsets[state]} "
                f"of {len(state_spike_trains[state])} spike trains"
            )
    return flattened_spike_trains


def _verify_postprocessed_regeneration(
    session_id: str,
    regenerated_payload: dict[str, np.ndarray],
    aggregate_spike_trains: list[np.ndarray],
    aggregate_artifact_path: Path,
) -> dict[str, Any]:
    regenerated_ripples = regenerated_payload["ripples"]
    if len(regenerated_ripples) != len(aggregate_spike_trains):
        raise ValueError(
            f"{session_id}: regenerated post-processed count {len(regenerated_ripples)} "
            f"does not match aggregate count {len(aggregate_spike_trains)} "
            f"in {aggregate_artifact_path}"
        )

    raw_ripple_indices = regenerated_payload["raw_ripple_indices"]
    for mismatch_index, (regenerated_ripple, aggregate_ripple) in enumerate(
        zip(regenerated_ripples, aggregate_spike_trains)
    ):
        if np.array_equal(regenerated_ripple, aggregate_ripple):
            continue
        raw_index = (
            f", raw ripple index {int(raw_ripple_indices[mismatch_index])}"
            if mismatch_index < len(raw_ripple_indices)
            else ""
        )
        raise ValueError(
            f"{session_id}: aggregate mismatch at index {mismatch_index}{raw_index}; "
            f"regenerated shape {np.shape(regenerated_ripple)}, "
            f"aggregate shape {np.shape(aggregate_ripple)}"
        )

    return {
        "aggregate_artifact_path": str(aggregate_artifact_path),
        "verified": True,
        "regenerated_count": int(len(regenerated_ripples)),
        "aggregate_count": int(len(aggregate_spike_trains)),
    }


def _detect_mua_events(
    spike_raster_combine: np.ndarray,
    combined_time_centers: np.ndarray,
    combined_time_edges: np.ndarray,
    run_times: list[tuple[float, float]],
    run_centers: list[np.ndarray],
    speed_epochs: list[np.ndarray],
) -> dict[str, np.ndarray]:
    mua_signal = np.sum(spike_raster_combine, axis=1).astype(float, copy=False)
    sigma_bins = KERNEL_WID / REPLAY_TIME_WINDOW
    mua_smoothed = gaussian_filter1d(mua_signal, sigma_bins, truncate=8, mode="constant")
    mua_zscore = zscore(mua_smoothed, nan_policy="omit")
    candidate_segments = _extend_threshold_to_mean(mua_zscore, ZSCORE_THRE)

    start_ids: list[int] = []
    end_ids: list[int] = []
    start_times: list[float] = []
    end_times: list[float] = []
    mean_speeds: list[float] = []
    duration_ms: list[float] = []

    for start_id, end_id in candidate_segments:
        start_time = float(combined_time_edges[start_id])
        end_time = float(combined_time_edges[end_id + 1])
        duration = (end_time - start_time) * 1000.0
        if not (DURATION_LOW_MS < duration < DURATION_HIGH_MS):
            continue

        event_timepoints = combined_time_centers[start_id : end_id + 1]
        keep_event, mean_speed = _evaluate_event_retention(
            start_time,
            end_time,
            event_timepoints,
            run_times,
            run_centers,
            speed_epochs,
            apply_speed_threshold=True,
        )
        if not keep_event:
            continue

        start_ids.append(start_id)
        end_ids.append(end_id)
        start_times.append(start_time)
        end_times.append(end_time)
        mean_speeds.append(mean_speed)
        duration_ms.append(duration)

    payload = _build_event_payload(
        start_ids=start_ids,
        end_ids=end_ids,
        start_times=start_times,
        end_times=end_times,
        spike_raster_combine=spike_raster_combine,
        mean_speeds=mean_speeds,
        duration_ms=duration_ms,
    )
    payload["mua_signal"] = mua_signal
    payload["mua_smoothed"] = mua_smoothed
    payload["mua_zscore"] = mua_zscore
    payload["time_bin_centers_replay"] = combined_time_centers
    payload["time_bin_edges_replay"] = combined_time_edges
    return payload


def _save_mua_artifact(output_path: Path, payload: dict[str, np.ndarray]) -> None:
    np.savez_compressed(
        output_path,
        time_bin_centers_replay=payload["time_bin_centers_replay"],
        time_bin_edges_replay=payload["time_bin_edges_replay"],
        start_ids=payload["start_ids"],
        end_ids=payload["end_ids"],
        start_times=payload["start_times"],
        end_times=payload["end_times"],
        mean_speeds=payload["mean_speeds"],
        duration_ms=payload["duration_ms"],
        ripples=payload["ripples"],
        mua_signal=payload["mua_signal"],
        mua_smoothed=payload["mua_smoothed"],
        mua_zscore=payload["mua_zscore"],
    )


def _load_mua_artifact(mua_path: Path) -> dict[str, np.ndarray]:
    with np.load(mua_path, allow_pickle=True) as loaded:
        return {
            "time_bin_centers_replay": loaded["time_bin_centers_replay"].astype(float, copy=False),
            "time_bin_edges_replay": loaded["time_bin_edges_replay"].astype(float, copy=False),
            "start_ids": loaded["start_ids"].astype(np.int64, copy=False),
            "end_ids": loaded["end_ids"].astype(np.int64, copy=False),
            "start_times": loaded["start_times"].astype(float, copy=False),
            "end_times": loaded["end_times"].astype(float, copy=False),
            "mean_speeds": loaded["mean_speeds"].astype(float, copy=False),
            "duration_ms": loaded["duration_ms"].astype(float, copy=False),
            "ripples": loaded["ripples"],
            "mua_signal": loaded["mua_signal"].astype(float, copy=False),
            "mua_smoothed": loaded["mua_smoothed"].astype(float, copy=False),
            "mua_zscore": loaded["mua_zscore"].astype(float, copy=False),
        }


def _build_event_mask(start_ids: np.ndarray, end_ids: np.ndarray, n_time_bins: int) -> np.ndarray:
    mask = np.zeros(n_time_bins, dtype=bool)
    for start_id, end_id in zip(start_ids, end_ids):
        mask[start_id : end_id + 1] = True
    return mask


def _enumerate_overlaps(
    left_start: np.ndarray,
    left_end: np.ndarray,
    right_start: np.ndarray,
    right_end: np.ndarray,
) -> list[tuple[int, int, int, float]]:
    overlaps: list[tuple[int, int, int, float]] = []
    left_index = 0
    right_index = 0
    while left_index < len(left_start) and right_index < len(right_start):
        overlap_start = max(left_start[left_index], right_start[right_index])
        overlap_end = min(left_end[left_index], right_end[right_index])
        if overlap_start <= overlap_end:
            overlap_bins = overlap_end - overlap_start + 1
            union_bins = max(left_end[left_index], right_end[right_index]) - min(
                left_start[left_index], right_start[right_index]
            ) + 1
            overlaps.append(
                (
                    left_index,
                    right_index,
                    int(overlap_bins),
                    float(overlap_bins / union_bins),
                )
            )

        if left_end[left_index] < right_end[right_index]:
            left_index += 1
        elif right_end[right_index] < left_end[left_index]:
            right_index += 1
        else:
            left_index += 1
            right_index += 1
    return overlaps


def _greedy_match(
    candidate_overlaps: list[tuple[int, int, int, float]],
    n_left: int,
    n_right: int,
) -> dict[str, np.ndarray]:
    if not candidate_overlaps:
        return {
            "matched_pairs": np.empty((0, 2), dtype=np.int64),
            "overlap_bins": np.empty(0, dtype=np.int64),
            "iou_bins": np.empty(0, dtype=float),
            "left_only_indices": np.arange(n_left, dtype=np.int64),
            "right_only_indices": np.arange(n_right, dtype=np.int64),
        }

    candidate_overlaps.sort(key=lambda item: (-item[2], -item[3], item[0], item[1]))
    used_left: set[int] = set()
    used_right: set[int] = set()
    matched_pairs: list[tuple[int, int]] = []
    overlap_bins: list[int] = []
    iou_bins: list[float] = []

    for left_index, right_index, overlap_count, overlap_iou in candidate_overlaps:
        if left_index in used_left or right_index in used_right:
            continue
        used_left.add(left_index)
        used_right.add(right_index)
        matched_pairs.append((left_index, right_index))
        overlap_bins.append(overlap_count)
        iou_bins.append(overlap_iou)

    if not matched_pairs:
        return {
            "matched_pairs": np.empty((0, 2), dtype=np.int64),
            "overlap_bins": np.empty(0, dtype=np.int64),
            "iou_bins": np.empty(0, dtype=float),
            "left_only_indices": np.arange(n_left, dtype=np.int64),
            "right_only_indices": np.arange(n_right, dtype=np.int64),
        }

    matched_pairs_array = np.asarray(matched_pairs, dtype=np.int64)
    order = np.argsort(matched_pairs_array[:, 0], kind="stable")
    matched_pairs_array = matched_pairs_array[order]
    overlap_bins_array = np.asarray(overlap_bins, dtype=np.int64)[order]
    iou_bins_array = np.asarray(iou_bins, dtype=float)[order]

    left_only = np.setdiff1d(np.arange(n_left, dtype=np.int64), matched_pairs_array[:, 0], assume_unique=False)
    right_only = np.setdiff1d(np.arange(n_right, dtype=np.int64), matched_pairs_array[:, 1], assume_unique=False)
    return {
        "matched_pairs": matched_pairs_array,
        "overlap_bins": overlap_bins_array,
        "iou_bins": iou_bins_array,
        "left_only_indices": left_only,
        "right_only_indices": right_only,
    }


def _jaccard_from_masks(left_mask: np.ndarray, right_mask: np.ndarray) -> tuple[int, int, float]:
    intersection = int(np.count_nonzero(left_mask & right_mask))
    union = int(np.count_nonzero(left_mask | right_mask))
    score = float(intersection / union) if union > 0 else float("nan")
    return intersection, union, score


def _comparison_metrics(
    lfp_count: int,
    mua_count: int,
    matched_count: int,
    bin_intersection: int,
    bin_union: int,
) -> dict[str, float | int]:
    lfp_only_count = lfp_count - matched_count
    mua_only_count = mua_count - matched_count
    event_union_count = matched_count + lfp_only_count + mua_only_count
    return {
        "lfp_count": int(lfp_count),
        "mua_count": int(mua_count),
        "matched_count": int(matched_count),
        "lfp_only_count": int(lfp_only_count),
        "mua_only_count": int(mua_only_count),
        "event_union_count": int(event_union_count),
        "match_fraction_lfp": float(matched_count / lfp_count) if lfp_count else float("nan"),
        "match_fraction_mua": float(matched_count / mua_count) if mua_count else float("nan"),
        "event_overlap_fraction": float(matched_count / event_union_count) if event_union_count else float("nan"),
        "bin_intersection": int(bin_intersection),
        "bin_union": int(bin_union),
        "bin_jaccard": float(bin_intersection / bin_union) if bin_union else float("nan"),
    }


def _compare_event_sets(
    lfp_payload: dict[str, np.ndarray],
    mua_payload: dict[str, np.ndarray],
    n_time_bins: int,
) -> dict[str, Any]:
    lfp_mask = _build_event_mask(lfp_payload["start_ids"], lfp_payload["end_ids"], n_time_bins)
    mua_mask = _build_event_mask(mua_payload["start_ids"], mua_payload["end_ids"], n_time_bins)

    candidate_overlaps = _enumerate_overlaps(
        lfp_payload["start_ids"],
        lfp_payload["end_ids"],
        mua_payload["start_ids"],
        mua_payload["end_ids"],
    )
    matching = _greedy_match(
        candidate_overlaps,
        len(lfp_payload["start_ids"]),
        len(mua_payload["start_ids"]),
    )
    bin_intersection, bin_union, bin_jaccard = _jaccard_from_masks(lfp_mask, mua_mask)
    metrics = _comparison_metrics(
        lfp_count=len(lfp_payload["start_ids"]),
        mua_count=len(mua_payload["start_ids"]),
        matched_count=len(matching["matched_pairs"]),
        bin_intersection=bin_intersection,
        bin_union=bin_union,
    )
    metrics["bin_jaccard"] = bin_jaccard

    return {
        **metrics,
        "matched_pairs": matching["matched_pairs"],
        "overlap_bins": matching["overlap_bins"],
        "iou_bins": matching["iou_bins"],
        "lfp_only_indices": matching["left_only_indices"],
        "mua_only_indices": matching["right_only_indices"],
    }


def _save_pickle(path: Path, payload: Any) -> None:
    with path.open("wb") as handle:
        pickle.dump(payload, handle, protocol=pickle.HIGHEST_PROTOCOL)


def _load_pickle(path: Path) -> Any:
    with path.open("rb") as handle:
        return pickle.load(handle)


def _build_session_state_ranges(
    session_id: str,
    aggregate_payload: dict[str, Any],
) -> dict[str, list[tuple[int, int, int, int]]]:
    if session_id not in SESSION_CONFIG:
        raise KeyError(f"Missing session range configuration for {session_id}")
    if session_id not in aggregate_payload:
        raise KeyError(f"Aggregate artifact is missing session {session_id}")

    session_payload = aggregate_payload[session_id]
    state_ranges: dict[str, list[tuple[int, int, int, int]]] = {state: [] for state in STATE_ORDER}
    for state in STATE_ORDER:
        if state not in session_payload:
            raise KeyError(f"Aggregate artifact is missing {session_id}/{state}")
        if "spike_trains" not in session_payload[state]:
            raise KeyError(f"Aggregate artifact is missing {session_id}/{state}/spike_trains")

        local_start = 0
        for global_start, global_end in SESSION_CONFIG[session_id]["ranges"][state]:
            local_end = local_start + (global_end - global_start)
            state_ranges[state].append((global_start, global_end, local_start, local_end))
            local_start = local_end

        n_spike_trains = len(session_payload[state]["spike_trains"])
        if local_start != n_spike_trains:
            raise ValueError(
                f"{session_id}/{state}: range coverage {local_start} does not match "
                f"spike train count {n_spike_trains}"
            )

    return state_ranges


def _map_global_indices_to_state_local_indices(
    session_id: str,
    global_indices: np.ndarray,
    aggregate_payload: dict[str, Any],
) -> dict[str, np.ndarray]:
    matched_global_indices = np.asarray(global_indices, dtype=np.int64)
    if matched_global_indices.ndim != 1:
        raise ValueError(f"{session_id}: expected 1D global indices, got shape {matched_global_indices.shape}")

    state_ranges = _build_session_state_ranges(session_id, aggregate_payload)
    ordered_ranges: list[tuple[int, int, str, int, int]] = []
    for state in STATE_ORDER:
        for global_start, global_end, local_start, local_end in state_ranges[state]:
            ordered_ranges.append((global_start, global_end, state, local_start, local_end))
    ordered_ranges.sort(key=lambda item: (item[0], item[1], item[2]))

    state_local_indices: dict[str, list[int]] = {state: [] for state in STATE_ORDER}
    range_index = 0
    for global_index in matched_global_indices.tolist():
        while range_index < len(ordered_ranges) and global_index >= ordered_ranges[range_index][1]:
            range_index += 1
        if range_index >= len(ordered_ranges):
            raise ValueError(f"{session_id}: global index {global_index} is outside configured ranges")

        global_start, global_end, state, local_start, _ = ordered_ranges[range_index]
        if not (global_start <= global_index < global_end):
            raise ValueError(f"{session_id}: global index {global_index} is outside configured ranges")
        state_local_indices[state].append(local_start + (global_index - global_start))

    return {
        state: np.asarray(indices, dtype=np.int64)
        for state, indices in state_local_indices.items()
    }


def _reconstruct_session_global_indices(
    session_id: str,
    state_local_indices: dict[str, np.ndarray],
    aggregate_payload: dict[str, Any],
) -> np.ndarray:
    state_ranges = _build_session_state_ranges(session_id, aggregate_payload)
    global_indices: list[int] = []

    for state in STATE_ORDER:
        if state not in state_local_indices:
            raise KeyError(f"{session_id}: missing {state} indices")
        local_indices = np.asarray(state_local_indices[state], dtype=np.int64)
        if local_indices.ndim != 1:
            raise ValueError(f"{session_id}/{state}: expected 1D local indices, got shape {local_indices.shape}")

        range_index = 0
        for local_index in local_indices.tolist():
            state_range_list = state_ranges[state]
            while range_index < len(state_range_list) and local_index >= state_range_list[range_index][3]:
                range_index += 1
            if range_index >= len(state_range_list):
                raise ValueError(f"{session_id}/{state}: local index {local_index} is out of bounds")

            global_start, _, local_start, local_end = state_range_list[range_index]
            if not (local_start <= local_index < local_end):
                raise ValueError(f"{session_id}/{state}: local index {local_index} is out of bounds")
            global_indices.append(global_start + (local_index - local_start))

    return np.asarray(sorted(global_indices), dtype=np.int64)


def _validate_subset_index_payload(
    subset_payload: dict[str, dict[str, np.ndarray]],
    aggregate_payload: dict[str, Any],
    label: str,
) -> None:
    expected_sessions = set(SESSION_CONFIG)
    payload_sessions = set(subset_payload)
    if payload_sessions != expected_sessions:
        missing = sorted(expected_sessions - payload_sessions)
        extra = sorted(payload_sessions - expected_sessions)
        raise ValueError(f"{label}: session mismatch missing={missing} extra={extra}")

    for session_id in SESSION_CONFIG:
        session_payload = subset_payload[session_id]
        payload_states = set(session_payload)
        expected_states = set(STATE_ORDER)
        if payload_states != expected_states:
            missing = sorted(expected_states - payload_states)
            extra = sorted(payload_states - expected_states)
            raise ValueError(f"{label}: {session_id} state mismatch missing={missing} extra={extra}")

        if session_id not in aggregate_payload:
            raise KeyError(f"{label}: aggregate artifact is missing session {session_id}")
        aggregate_session = aggregate_payload[session_id]

        for state in STATE_ORDER:
            if state not in aggregate_session:
                raise KeyError(f"{label}: aggregate artifact is missing {session_id}/{state}")
            if "spike_trains" not in aggregate_session[state]:
                raise KeyError(f"{label}: aggregate artifact is missing {session_id}/{state}/spike_trains")

            indices = session_payload[state]
            if not isinstance(indices, np.ndarray):
                raise TypeError(
                    f"{label}: {session_id}/{state} expected ndarray, got {type(indices).__name__}"
                )
            if indices.ndim != 1:
                raise ValueError(f"{label}: {session_id}/{state} expected 1D array, got {indices.shape}")
            if indices.dtype != np.int64:
                raise TypeError(
                    f"{label}: {session_id}/{state} expected int64 array, got {indices.dtype}"
                )
            if indices.size > 1 and np.any(indices[1:] <= indices[:-1]):
                raise ValueError(f"{label}: {session_id}/{state} indices must be sorted and unique")

            n_spike_trains = len(aggregate_session[state]["spike_trains"])
            if indices.size > 0 and (indices[0] < 0 or indices[-1] >= n_spike_trains):
                raise ValueError(
                    f"{label}: {session_id}/{state} index bounds [{indices[0]}, {indices[-1]}] "
                    f"outside [0, {n_spike_trains})"
                )


def _validate_subset_dynamics_source_payload(
    aggregate_payload: dict[str, Any],
    label: str,
) -> None:
    for session_id in SESSION_CONFIG:
        if session_id not in aggregate_payload:
            raise KeyError(f"{label}: missing session {session_id}")
        session_payload = aggregate_payload[session_id]

        for state in STATE_ORDER:
            if state not in session_payload:
                raise KeyError(f"{label}: missing {session_id}/{state}")

            state_payload = session_payload[state]
            if "spike_trains" not in state_payload:
                raise KeyError(f"{label}: missing {session_id}/{state}/spike_trains")
            if "acausal_posteriors" not in state_payload:
                raise KeyError(f"{label}: missing {session_id}/{state}/acausal_posteriors")

            acausal_posteriors = state_payload["acausal_posteriors"]
            if not isinstance(acausal_posteriors, list):
                raise TypeError(
                    f"{label}: {session_id}/{state} acausal_posteriors must be a list, "
                    f"got {type(acausal_posteriors).__name__}"
                )

            n_spike_trains = len(state_payload["spike_trains"])
            n_posteriors = len(acausal_posteriors)
            if n_spike_trains != n_posteriors:
                raise ValueError(
                    f"{label}: {session_id}/{state} length mismatch "
                    f"spike_trains={n_spike_trains} "
                    f"acausal_posteriors={n_posteriors}"
                )


def _validate_subset_replay_speed_source_payload(
    aggregate_payload: dict[str, Any],
    label: str,
) -> None:
    for session_id in SESSION_CONFIG:
        if session_id not in aggregate_payload:
            raise KeyError(f"{label}: missing session {session_id}")
        session_payload = aggregate_payload[session_id]

        for state in STATE_ORDER:
            if state not in session_payload:
                raise KeyError(f"{label}: missing {session_id}/{state}")

            state_payload = session_payload[state]
            if "spike_trains" not in state_payload:
                raise KeyError(f"{label}: missing {session_id}/{state}/spike_trains")
            if "optim_results" not in state_payload:
                raise KeyError(f"{label}: missing {session_id}/{state}/optim_results")

            optim_results = state_payload["optim_results"]
            if not isinstance(optim_results, np.ndarray):
                raise TypeError(
                    f"{label}: {session_id}/{state} optim_results must be an ndarray, "
                    f"got {type(optim_results).__name__}"
                )
            if optim_results.ndim != 2 or optim_results.shape[1] < 3:
                raise ValueError(
                    f"{label}: {session_id}/{state} expected optim_results with at least 3 columns, "
                    f"got shape {optim_results.shape}"
                )

            n_spike_trains = len(state_payload["spike_trains"])
            if optim_results.shape[0] != n_spike_trains:
                raise ValueError(
                    f"{label}: {session_id}/{state} length mismatch "
                    f"spike_trains={n_spike_trains} optim_results={optim_results.shape[0]}"
                )


def _collect_subset_state_dynamics_from_posteriors(
    aggregate_payload: dict[str, Any],
    subset_payload: dict[str, dict[str, np.ndarray]],
    state_name: str,
) -> tuple[list[set[str]], list[np.ndarray]]:
    combos: list[set[str]] = []
    dynamic_categories: list[np.ndarray] = []
    for session_id in SESSION_CONFIG:
        if session_id not in aggregate_payload:
            raise KeyError(f"Aggregate artifact is missing session {session_id}")
        if session_id not in subset_payload:
            raise KeyError(f"Subset artifact is missing session {session_id}")

        session_payload = aggregate_payload[session_id]
        subset_session_payload = subset_payload[session_id]
        if state_name not in session_payload:
            raise KeyError(f"Aggregate artifact is missing {session_id}/{state_name}")
        if state_name not in subset_session_payload:
            raise KeyError(f"Subset artifact is missing {session_id}/{state_name}")

        state_payload = session_payload[state_name]
        if "acausal_posteriors" not in state_payload:
            raise KeyError(f"Aggregate artifact is missing {session_id}/{state_name}/acausal_posteriors")

        acausal_posteriors = state_payload["acausal_posteriors"]
        if not isinstance(acausal_posteriors, list):
            raise TypeError(
                f"{session_id}/{state_name}: acausal_posteriors must be a list, "
                f"got {type(acausal_posteriors).__name__}"
            )

        local_indices = subset_session_payload[state_name]
        state_combos, state_dynamic_categories = dynamics_class._classify_acausal_posteriors(
            acausal_posteriors,
            session_id,
            state_name,
            local_indices,
        )
        combos.extend(state_combos)
        dynamic_categories.extend(state_dynamic_categories)
    return combos, dynamic_categories


def _count_state_local_indices(session_payload: dict[str, np.ndarray]) -> tuple[dict[str, int], int]:
    state_counts = {state: int(len(session_payload[state])) for state in STATE_ORDER}
    return state_counts, int(sum(state_counts.values()))


def _load_session_inputs(session_id: str) -> dict[str, Any]:
    dataset_dir = _session_dataset_dir(session_id)
    processed_path = dataset_dir / "processed" / "processed_data.npz"
    ripples_path = dataset_dir / "processed" / "10msBin_10msAdvance" / "ripples.npz"
    if not processed_path.exists():
        raise FileNotFoundError(f"Missing processed data for {session_id}: {processed_path}")
    if not ripples_path.exists():
        raise FileNotFoundError(f"Missing current LFP ripple artifact for {session_id}: {ripples_path}")

    processed = _load_processed_payload(processed_path)
    spike_raster_combine, combined_time_centers, combined_time_edges = _build_combined_replay_raster(
        processed["spike_raster_replay"],
        processed["time_bin_size_replay"],
        processed["time_bin_edges_replay"],
        processed["time_bin_centers_replay"],
    )
    run_times, run_centers, speed_epochs = _load_run_epochs(
        processed["time_bin_edges"],
        processed["time_bin_centers"],
        processed["speed_intp"],
    )

    return {
        "dataset_dir": dataset_dir,
        "ripples_path": ripples_path,
        "spike_raster_combine": spike_raster_combine,
        "combined_time_centers": combined_time_centers,
        "combined_time_edges": combined_time_edges,
        "run_times": run_times,
        "run_centers": run_centers,
        "speed_epochs": speed_epochs,
    }


def _detect_and_save_mua_session(session_id: str, mua_output_dir: Path) -> dict[str, Any]:
    session_inputs = _load_session_inputs(session_id)
    mua_payload = _detect_mua_events(
        spike_raster_combine=session_inputs["spike_raster_combine"],
        combined_time_centers=session_inputs["combined_time_centers"],
        combined_time_edges=session_inputs["combined_time_edges"],
        run_times=session_inputs["run_times"],
        run_centers=session_inputs["run_centers"],
        speed_epochs=session_inputs["speed_epochs"],
    )
    mua_output_path = mua_output_dir / f"{session_id}_mua_events.npz"
    _save_mua_artifact(mua_output_path, mua_payload)

    return {
        "dataset_dir": str(session_inputs["dataset_dir"]),
        "mua_path": str(mua_output_path),
        "mua_count": int(len(mua_payload["start_ids"])),
    }


def _compare_session(session_id: str, mua_output_dir: Path) -> dict[str, Any]:
    session_inputs = _load_session_inputs(session_id)
    mua_output_path = mua_output_dir / f"{session_id}_mua_events.npz"
    if not mua_output_path.exists():
        raise FileNotFoundError(f"Missing MUA event artifact for {session_id}: {mua_output_path}")

    lfp_payload = _load_lfp_events(
        ripples_path=session_inputs["ripples_path"],
        combined_time_centers=session_inputs["combined_time_centers"],
        run_times=session_inputs["run_times"],
        run_centers=session_inputs["run_centers"],
        speed_epochs=session_inputs["speed_epochs"],
    )
    mua_payload = _load_mua_artifact(mua_output_path)
    if (
        mua_payload["time_bin_centers_replay"].shape != session_inputs["combined_time_centers"].shape
        or not np.allclose(mua_payload["time_bin_centers_replay"], session_inputs["combined_time_centers"])
    ):
        raise ValueError(f"{mua_output_path}: replay time centers do not match the recomputed 10 ms grid")
    if (
        mua_payload["time_bin_edges_replay"].shape != session_inputs["combined_time_edges"].shape
        or not np.allclose(mua_payload["time_bin_edges_replay"], session_inputs["combined_time_edges"])
    ):
        raise ValueError(f"{mua_output_path}: replay time edges do not match the recomputed 10 ms grid")

    comparison = _compare_event_sets(lfp_payload, mua_payload, len(session_inputs["combined_time_centers"]))
    return {
        "dataset_dir": str(session_inputs["dataset_dir"]),
        "lfp_path": str(session_inputs["ripples_path"]),
        "mua_path": str(mua_output_path),
        "n_time_bins": int(len(session_inputs["combined_time_centers"])),
        "lfp": {
            "start_ids": lfp_payload["start_ids"],
            "end_ids": lfp_payload["end_ids"],
            "start_times": lfp_payload["start_times"],
            "end_times": lfp_payload["end_times"],
            "duration_ms": lfp_payload["duration_ms"],
            "mean_speeds": lfp_payload["mean_speeds"],
        },
        "mua": {
            "start_ids": mua_payload["start_ids"],
            "end_ids": mua_payload["end_ids"],
            "start_times": mua_payload["start_times"],
            "end_times": mua_payload["end_times"],
            "duration_ms": mua_payload["duration_ms"],
            "mean_speeds": mua_payload["mean_speeds"],
        },
        "comparison": comparison,
    }


def _compare_postprocessed_session(
    session_id: str,
    mua_output_dir: Path,
    aggregate_artifact_path: Path,
) -> dict[str, Any]:
    session_inputs = _load_session_inputs(session_id)
    mua_output_path = mua_output_dir / f"{session_id}_mua_events.npz"
    if not mua_output_path.exists():
        raise FileNotFoundError(f"Missing MUA event artifact for {session_id}: {mua_output_path}")

    postprocessed_payload = _regenerate_postprocessed_lfp_events(
        ripples_path=session_inputs["ripples_path"],
        combined_time_centers=session_inputs["combined_time_centers"],
        combined_time_edges=session_inputs["combined_time_edges"],
    )
    aggregate_spike_trains = _load_aggregate_postprocessed_spike_trains(
        session_id=session_id,
        aggregate_artifact_path=aggregate_artifact_path,
    )
    verification = _verify_postprocessed_regeneration(
        session_id=session_id,
        regenerated_payload=postprocessed_payload,
        aggregate_spike_trains=aggregate_spike_trains,
        aggregate_artifact_path=aggregate_artifact_path,
    )

    mua_payload = _load_mua_artifact(mua_output_path)
    if (
        mua_payload["time_bin_centers_replay"].shape != session_inputs["combined_time_centers"].shape
        or not np.allclose(mua_payload["time_bin_centers_replay"], session_inputs["combined_time_centers"])
    ):
        raise ValueError(f"{mua_output_path}: replay time centers do not match the recomputed 10 ms grid")
    if (
        mua_payload["time_bin_edges_replay"].shape != session_inputs["combined_time_edges"].shape
        or not np.allclose(mua_payload["time_bin_edges_replay"], session_inputs["combined_time_edges"])
    ):
        raise ValueError(f"{mua_output_path}: replay time edges do not match the recomputed 10 ms grid")

    comparison = _compare_event_sets(
        postprocessed_payload,
        mua_payload,
        len(session_inputs["combined_time_centers"]),
    )
    return {
        "dataset_dir": str(session_inputs["dataset_dir"]),
        "raw_lfp_path": str(session_inputs["ripples_path"]),
        "mua_path": str(mua_output_path),
        "n_time_bins": int(len(session_inputs["combined_time_centers"])),
        "postprocessed": {
            "raw_ripple_indices": postprocessed_payload["raw_ripple_indices"],
            "start_ids": postprocessed_payload["start_ids"],
            "end_ids": postprocessed_payload["end_ids"],
            "start_times": postprocessed_payload["start_times"],
            "end_times": postprocessed_payload["end_times"],
            "duration_ms": postprocessed_payload["duration_ms"],
            "ripples": postprocessed_payload["ripples"],
        },
        "mua": {
            "start_ids": mua_payload["start_ids"],
            "end_ids": mua_payload["end_ids"],
            "start_times": mua_payload["start_times"],
            "end_times": mua_payload["end_times"],
            "duration_ms": mua_payload["duration_ms"],
            "mean_speeds": mua_payload["mean_speeds"],
        },
        "comparison": comparison,
        "verification": verification,
    }


def _collect_summary_rows(session_results: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for session_id in SESSION_CONFIG:
        comparison = session_results[session_id]["comparison"]
        rows.append(
            {
                "session_id": session_id,
                **{field: comparison[field] for field in SUMMARY_METRIC_FIELDS},
            }
        )
    return rows


def _save_summary_csv(output_path: Path, rows: list[dict[str, Any]]) -> None:
    with output_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["session_id", *SUMMARY_METRIC_FIELDS])
        writer.writeheader()
        writer.writerows(rows)


def _aggregate_metrics(rows: list[dict[str, Any]]) -> dict[str, float | int]:
    lfp_count = int(sum(int(row["lfp_count"]) for row in rows))
    mua_count = int(sum(int(row["mua_count"]) for row in rows))
    matched_count = int(sum(int(row["matched_count"]) for row in rows))
    bin_intersection = int(sum(int(row["bin_intersection"]) for row in rows))
    bin_union = int(sum(int(row["bin_union"]) for row in rows))
    return _comparison_metrics(
        lfp_count=lfp_count,
        mua_count=mua_count,
        matched_count=matched_count,
        bin_intersection=bin_intersection,
        bin_union=bin_union,
    )


def _plot_count_scatter(
    ax: plt.Axes,
    rows: list[dict[str, Any]],
    left_count_field: str = "lfp_count",
    left_label: str = "LFP",
) -> None:
    lfp_counts = np.asarray([row[left_count_field] for row in rows], dtype=float)
    mua_counts = np.asarray([row["mua_count"] for row in rows], dtype=float)

    diagonal_max = max(float(np.max(lfp_counts, initial=0.0)), float(np.max(mua_counts, initial=0.0))) * 1.05
    diagonal_max = max(diagonal_max, 1.0)

    ax.scatter(lfp_counts, mua_counts, s=180, color=SESSION_POINT_COLOR, alpha=0.9)
    ax.plot([0, diagonal_max], [0, diagonal_max], color="0.3", linestyle="--", linewidth=1.2)
    ax.set_xlim(0, diagonal_max)
    ax.set_ylim(0, diagonal_max)
    ax.set_aspect(1.0 / ax.get_data_ratio(), adjustable='box')
    ax.set_xlabel(f"{left_label} event count")
    ax.set_ylabel("MUA event count")
    ax.set_title("Event Counts by Session")


def _plot_overlap_summary(
    ax: plt.Axes,
    aggregate_metrics: dict[str, float | int],
    left_only_field: str = "lfp_only_count",
    left_only_label: str = "LFP only",
) -> None:
    union_count = int(aggregate_metrics["event_union_count"])
    if union_count == 0:
        matched_frac = 0.0
        lfp_only_frac = 0.0
        mua_only_frac = 0.0
    else:
        matched_frac = float(aggregate_metrics["matched_count"]) / union_count
        lfp_only_frac = float(aggregate_metrics[left_only_field]) / union_count
        mua_only_frac = float(aggregate_metrics["mua_only_count"]) / union_count

    x = np.array([0.0])
    ax.bar(x, [matched_frac], width=0.65, color=MATCH_COLORS["matched"], label="Matched")
    ax.bar(
        x,
        [lfp_only_frac],
        width=0.65,
        bottom=[matched_frac],
        color=MATCH_COLORS["lfp_only"],
        label=left_only_label,
    )
    ax.bar(
        x,
        [mua_only_frac],
        width=0.65,
        bottom=[matched_frac + lfp_only_frac],
        color=MATCH_COLORS["mua_only"],
        label="MUA only",
    )
    ax.set_xlim(-0.75, 0.75)
    ax.set_xticks(x)
    ax.set_xticklabels(["All sessions"])
    ax.set_ylim(0.0, 1.12)
    ax.set_aspect(1.0 / ax.get_data_ratio(), adjustable='box')
    ax.set_ylabel("Fraction of union events")
    bin_jaccard = float(aggregate_metrics["bin_jaccard"])
    jaccard_label = "Bin Jaccard=NA" if np.isnan(bin_jaccard) else f"Bin Jaccard={bin_jaccard:.2f}"
    ax.set_title(jaccard_label)
    ax.legend(
        loc="upper left",
        bbox_to_anchor=(1.02, 1),
        borderaxespad=0
    )


def _make_figure(
    output_dir: Path,
    rows: list[dict[str, Any]],
    aggregate_metrics: dict[str, float | int],
    left_count_field: str = "lfp_count",
    left_label: str = "LFP",
    left_only_field: str = "lfp_only_count",
    left_only_label: str = "LFP only",
) -> None:
    fig, (ax_scatter, ax_overlap) = plt.subplots(1, 2, figsize=(16, 6), constrained_layout=True)
    _plot_count_scatter(
        ax_scatter,
        rows,
        left_count_field=left_count_field,
        left_label=left_label,
    )
    _plot_overlap_summary(
        ax_overlap,
        aggregate_metrics,
        left_only_field=left_only_field,
        left_only_label=left_only_label,
    )

    for ext in ("png", "svg"):
        save_kwargs = {"dpi": 300} if ext == "png" else {}
        fig.savefig(output_dir / f"{FIGURE_STEM}.{ext}", **save_kwargs)
    plt.close(fig)


def _pool_iou_values(session_results: dict[str, Any]) -> np.ndarray:
    pooled_iou = [
        np.asarray(session_results[session_id]["comparison"]["iou_bins"], dtype=float)
        for session_id in SESSION_CONFIG
    ]
    nonempty_iou = [iou_values for iou_values in pooled_iou if iou_values.size > 0]
    if not nonempty_iou:
        return np.empty(0, dtype=float)
    return np.concatenate(nonempty_iou)


def _make_iou_distribution_figure(output_dir: Path, pooled_iou: np.ndarray) -> None:
    fig, ax = plt.subplots(1, 1, figsize=(7, 7), constrained_layout=True)
    bins = np.linspace(0.0, 1.0, 21)

    if pooled_iou.size > 0:
        ax.hist(
            pooled_iou,
            bins=bins,
            color=MATCH_COLORS["matched"],
            edgecolor="white",
            linewidth=0.8,
        )
        median_iou = float(np.median(pooled_iou))
        ax.axvline(
            median_iou,
            color="0.2",
            linestyle="--",
            linewidth=2.5,
            label=f"Median={median_iou:.2f}",
        )
        ax.legend(loc="upper left")
    else:
        ax.text(0.5, 0.5, "No matched pairs", ha="center", va="center", transform=ax.transAxes)

    ax.set_xlim(0.0, 1.0)
    ax.set_xlabel("Matched-pair IoU")
    ax.set_ylabel("Count")
    ax.set_title(f"IoU Distribution (n={pooled_iou.size})")
    ax.set_aspect(1.0 / ax.get_data_ratio(), adjustable='box')

    for ext in ("png", "svg"):
        save_kwargs = {"dpi": 300} if ext == "png" else {}
        fig.savefig(output_dir / f"{IOU_FIGURE_STEM}.{ext}", **save_kwargs)
    plt.close(fig)


script_dir = SCRIPT_DIR
mua_output_dir = script_dir / OUTPUT_DIRNAME
comparison_output_dir = mua_output_dir / COMPARISON_DIRNAME
summary_path = comparison_output_dir / SUMMARY_FILENAME
comparison_path = comparison_output_dir / COMPARISON_FILENAME
postprocessed_comparison_output_dir = mua_output_dir / POSTPROCESSED_COMPARISON_DIRNAME
postprocessed_summary_path = postprocessed_comparison_output_dir / SUMMARY_FILENAME
postprocessed_comparison_path = postprocessed_comparison_output_dir / COMPARISON_FILENAME
subset_dynamics_output_dir = script_dir / SUBSET_DYNAMICS_OUTPUT_SUBPATH
subset_replay_speed_output_dir = script_dir / SUBSET_REPLAY_SPEED_OUTPUT_SUBPATH
aggregate_artifact_path = script_dir / "artifacts" / AGGREGATE_ARTIFACT_FILENAME
dd_subset_artifact_path = script_dir / "artifacts" / DD_SUBSET_ARTIFACT_FILENAME
mua_matched_subset_path = mua_output_dir / MUA_MATCHED_SUBSET_ARTIFACT_FILENAME
mua_matched_dd_subset_path = mua_output_dir / MUA_MATCHED_DD_SUBSET_ARTIFACT_FILENAME


###------Detect MUA events------###
if __name__ == "__main__" and 0:
    mua_output_dir.mkdir(parents=True, exist_ok=True)
    for session_id in SESSION_CONFIG:
        print("processing", session_id)
        session_result = _detect_and_save_mua_session(session_id, mua_output_dir)
        print(
            f"{session_id}: "
            f"MUA={session_result['mua_count']} "
            f"saved={session_result['mua_path']}"
        )


###------Compare MUA against LFP-detected events------###
if __name__ == "__main__" and 0:
    comparison_output_dir.mkdir(parents=True, exist_ok=True)

    session_results: dict[str, Any] = {}
    for session_id in SESSION_CONFIG:
        print("processing", session_id)
        session_results[session_id] = _compare_session(session_id, mua_output_dir)
        metrics = session_results[session_id]["comparison"]
        print(
            f"{session_id}: "
            f"LFP={metrics['lfp_count']} "
            f"MUA={metrics['mua_count']} "
            f"matched={metrics['matched_count']} "
            f"event_overlap={metrics['event_overlap_fraction']:.3f} "
            f"bin_J={metrics['bin_jaccard']:.3f}"
        )

    summary_rows = _collect_summary_rows(session_results)
    _save_summary_csv(summary_path, summary_rows)

    aggregate_metrics = _aggregate_metrics(summary_rows)
    comparison_payload = {
        "meta": {
            "dataset_root": str(DATASET_ROOT),
            "output_dir": str(comparison_output_dir),
            "replay_time_window_s": REPLAY_TIME_WINDOW,
            "mua_signal": "total spike count across cells per 10 ms bin",
            "kernel_wid_s": KERNEL_WID,
            "zscore_threshold": ZSCORE_THRE,
            "duration_low_ms": DURATION_LOW_MS,
            "duration_high_ms": DURATION_HIGH_MS,
            "speed_threshold_cm_s": SPEED_THRE,
        },
        "sessions": session_results,
        "aggregate_metrics": aggregate_metrics,
    }
    _save_pickle(comparison_path, comparison_payload)

    comparison_payload = _load_pickle(comparison_path)
    summary_rows = _collect_summary_rows(comparison_payload["sessions"])
    aggregate_metrics = comparison_payload["aggregate_metrics"]

    _make_figure(comparison_output_dir, summary_rows, aggregate_metrics)

    print(f"Saved summary table to {summary_path}")
    print(f"Saved comparison artifact to {comparison_path}")
    print(f"Saved figure to {comparison_output_dir / (FIGURE_STEM + '.png')}")


###------Compare MUA against post-processed candidate events------###
if __name__ == "__main__" and 0:
    postprocessed_comparison_output_dir.mkdir(parents=True, exist_ok=True)

    session_results: dict[str, Any] = {}
    for session_id in SESSION_CONFIG:
        print("processing", session_id)
        session_results[session_id] = _compare_postprocessed_session(
            session_id=session_id,
            mua_output_dir=mua_output_dir,
            aggregate_artifact_path=aggregate_artifact_path,
        )
        metrics = session_results[session_id]["comparison"]
        verification = session_results[session_id]["verification"]
        print(
            f"{session_id}: "
            f"postprocessed={metrics['lfp_count']} "
            f"MUA={metrics['mua_count']} "
            f"matched={metrics['matched_count']} "
            f"event_overlap={metrics['event_overlap_fraction']:.3f} "
            f"bin_J={metrics['bin_jaccard']:.3f} "
            f"verified={verification['regenerated_count']}"
        )

    summary_rows = _collect_summary_rows(session_results)
    _save_summary_csv(postprocessed_summary_path, summary_rows)

    aggregate_metrics = _aggregate_metrics(summary_rows)
    comparison_payload = {
        "meta": {
            "dataset_root": str(DATASET_ROOT),
            "output_dir": str(postprocessed_comparison_output_dir),
            "replay_time_window_s": REPLAY_TIME_WINDOW,
            "aggregate_artifact_path": str(aggregate_artifact_path),
            "postprocess_time_len_threshold_s": POSTPROCESS_TIME_LEN_THRE_S,
            "postprocess_fire_threshold_hz_per_neuron": POSTPROCESS_FIRE_THRE,
            "postprocess_trim_zero_flanks": POSTPROCESS_TRIM_ZERO_FLANKS,
            "postprocess_trim_low_firing_flanks": POSTPROCESS_TRIM_LOW_FIRING_FLANKS,
            "mua_signal": "total spike count across cells per 10 ms bin",
            "kernel_wid_s": KERNEL_WID,
            "zscore_threshold": ZSCORE_THRE,
            "duration_low_ms": DURATION_LOW_MS,
            "duration_high_ms": DURATION_HIGH_MS,
            "speed_threshold_cm_s": SPEED_THRE,
        },
        "sessions": session_results,
        "aggregate_metrics": aggregate_metrics,
    }
    _save_pickle(postprocessed_comparison_path, comparison_payload)

# Event consistency between MUA and post-processed candidate events
if __name__ == "__main__" and 0:
    comparison_payload = _load_pickle(postprocessed_comparison_path)
    summary_rows = _collect_summary_rows(comparison_payload["sessions"])
    aggregate_metrics = comparison_payload["aggregate_metrics"]

    _make_figure(
        postprocessed_comparison_output_dir,
        summary_rows,
        aggregate_metrics,
        left_label="Post-processed",
        left_only_label="Post-processed only",
    )

    print(f"Saved summary table to {postprocessed_summary_path}")
    print(f"Saved comparison artifact to {postprocessed_comparison_path}")
    print(
        "Saved figure to "
        f"{postprocessed_comparison_output_dir / (FIGURE_STEM + '.png')}"
    )

# Distribution of IoU
if __name__ == "__main__" and 0:
    comparison_payload = _load_pickle(postprocessed_comparison_path)
    pooled_iou = _pool_iou_values(comparison_payload["sessions"])
    _make_iou_distribution_figure(postprocessed_comparison_output_dir, pooled_iou)
    print(
        "Saved IoU distribution figure to "
        f"{postprocessed_comparison_output_dir / (IOU_FIGURE_STEM + '.png')}"
    )


###------Create subset of post-processed candidate events------###
if __name__ == "__main__" and 0:
    comparison_payload = _load_pickle(postprocessed_comparison_path)
    aggregate_payload = _load_pickle(aggregate_artifact_path)
    dd_subset_payload = _load_pickle(dd_subset_artifact_path)
    _validate_subset_index_payload(dd_subset_payload, aggregate_payload, "DD subset artifact")

    mua_matched_subset_payload: dict[str, dict[str, np.ndarray]] = {}
    mua_matched_dd_subset_payload: dict[str, dict[str, np.ndarray]] = {}
    matched_total = 0
    matched_dd_total = 0

    for session_id in SESSION_CONFIG:
        if "sessions" not in comparison_payload:
            raise KeyError(f"{postprocessed_comparison_path}: missing sessions payload")
        if session_id not in comparison_payload["sessions"]:
            raise KeyError(f"{postprocessed_comparison_path}: missing comparison for {session_id}")

        matched_pairs = comparison_payload["sessions"][session_id]["comparison"]["matched_pairs"]
        if matched_pairs.ndim != 2 or matched_pairs.shape[1] != 2:
            raise ValueError(
                f"{postprocessed_comparison_path}: {session_id} matched_pairs has shape {matched_pairs.shape}"
            )
        matched_global_indices = matched_pairs[:, 0].astype(np.int64, copy=False)

        matched_local_indices = _map_global_indices_to_state_local_indices(
            session_id,
            matched_global_indices,
            aggregate_payload,
        )
        reconstructed_matched_global_indices = _reconstruct_session_global_indices(
            session_id,
            matched_local_indices,
            aggregate_payload,
        )
        if not np.array_equal(reconstructed_matched_global_indices, matched_global_indices):
            raise ValueError(f"{session_id}: reconstructed matched globals do not match comparison payload")

        matched_dd_local_indices = {
            state: np.intersect1d(
                matched_local_indices[state],
                dd_subset_payload[session_id][state],
                assume_unique=True,
            )
            for state in STATE_ORDER
        }

        reconstructed_dd_global_indices = _reconstruct_session_global_indices(
            session_id,
            dd_subset_payload[session_id],
            aggregate_payload,
        )
        reconstructed_matched_dd_global_indices = _reconstruct_session_global_indices(
            session_id,
            matched_dd_local_indices,
            aggregate_payload,
        )
        expected_matched_dd_global_indices = np.intersect1d(
            matched_global_indices,
            reconstructed_dd_global_indices,
            assume_unique=True,
        )
        if not np.array_equal(
            reconstructed_matched_dd_global_indices,
            expected_matched_dd_global_indices,
        ):
            raise ValueError(
                f"{session_id}: reconstructed matched+DD globals do not match expected intersection"
            )

        mua_matched_subset_payload[session_id] = matched_local_indices
        mua_matched_dd_subset_payload[session_id] = matched_dd_local_indices

        _, session_matched_total = _count_state_local_indices(matched_local_indices)
        _, session_matched_dd_total = _count_state_local_indices(matched_dd_local_indices)
        matched_total += session_matched_total
        matched_dd_total += session_matched_dd_total

    _validate_subset_index_payload(
        mua_matched_subset_payload,
        aggregate_payload,
        "MUA-matched subset artifact",
    )
    _validate_subset_index_payload(
        mua_matched_dd_subset_payload,
        aggregate_payload,
        "MUA-matched DD subset artifact",
    )

    mua_output_dir.mkdir(parents=True, exist_ok=True)
    _save_pickle(mua_matched_subset_path, mua_matched_subset_payload)
    _save_pickle(mua_matched_dd_subset_path, mua_matched_dd_subset_payload)

    print(f"Saved matched subset indices to {mua_matched_subset_path}")
    print(f"Saved matched+DD subset indices to {mua_matched_dd_subset_path}")

    print("Matched subset counts")
    for session_id in SESSION_CONFIG:
        state_counts, session_total = _count_state_local_indices(mua_matched_subset_payload[session_id])
        print(
            f"{session_id}: "
            f"pre={state_counts['pre']} "
            f"awake={state_counts['awake']} "
            f"post={state_counts['post']} "
            f"total={session_total}"
        )
    print(f"matched total={matched_total}")

    print("Matched+DD subset counts")
    for session_id in SESSION_CONFIG:
        state_counts, session_total = _count_state_local_indices(mua_matched_dd_subset_payload[session_id])
        print(
            f"{session_id}: "
            f"pre={state_counts['pre']} "
            f"awake={state_counts['awake']} "
            f"post={state_counts['post']} "
            f"total={session_total}"
        )
    print(f"matched+DD total={matched_dd_total}")


###------Reproduce analysis in MUA-matched subset------###

# Dynamics classification
if __name__ == "__main__" and 0:
    aggregate_payload = _load_pickle(aggregate_artifact_path)
    if not isinstance(aggregate_payload, dict):
        raise TypeError(
            f"{aggregate_artifact_path}: expected dict, got {type(aggregate_payload).__name__}"
        )

    mua_matched_subset_payload = _load_pickle(mua_matched_subset_path)
    if not isinstance(mua_matched_subset_payload, dict):
        raise TypeError(
            f"{mua_matched_subset_path}: expected dict, got "
            f"{type(mua_matched_subset_payload).__name__}"
        )

    _validate_subset_index_payload(
        mua_matched_subset_payload,
        aggregate_payload,
        "MUA-matched subset artifact",
    )
    _validate_subset_dynamics_source_payload(
        aggregate_payload,
        "Aggregated dynamics artifact",
    )

    subset_dynamics_output_dir.mkdir(parents=True, exist_ok=True)
    for state_name in STATE_ORDER:
        state_output_dir = subset_dynamics_output_dir / state_name
        state_output_dir.mkdir(parents=True, exist_ok=True)

        combos, dynamic_categories = _collect_subset_state_dynamics_from_posteriors(
            aggregate_payload,
            mua_matched_subset_payload,
            state_name,
        )

        dynamics_class._plot_upset(combos, state_output_dir)
        dynamics_class._plot_duration(dynamic_categories, state_output_dir)

        print(
            f"{state_name}: saved {len(combos)} ripples and "
            f"{sum(len(labels) for labels in dynamic_categories)} time bins "
            f"to {state_output_dir}"
        )

# Replay speed
if __name__ == "__main__" and 1:
    aggregate_payload = _load_pickle(aggregate_artifact_path)
    if not isinstance(aggregate_payload, dict):
        raise TypeError(
            f"{aggregate_artifact_path}: expected dict, got {type(aggregate_payload).__name__}"
        )

    mua_matched_dd_subset_payload = _load_pickle(mua_matched_dd_subset_path)
    if not isinstance(mua_matched_dd_subset_payload, dict):
        raise TypeError(
            f"{mua_matched_dd_subset_path}: expected dict, got "
            f"{type(mua_matched_dd_subset_payload).__name__}"
        )

    _validate_subset_index_payload(
        mua_matched_dd_subset_payload,
        aggregate_payload,
        "MUA-matched DD subset artifact",
    )
    _validate_subset_replay_speed_source_payload(
        aggregate_payload,
        "Aggregated replay-speed artifact",
    )
    replay_speed_figure._validate_replay_artifacts(
        aggregate_payload,
        mua_matched_dd_subset_payload,
    )

    subset_replay_speed_output_dir.mkdir(parents=True, exist_ok=True)
    replay_speed_by_state = replay_speed_figure._collect_replay_speed_by_state(
        aggregate_payload,
        mua_matched_dd_subset_payload,
    )
    replay_speed_figure._plot_replay_by_state(
        replay_speed_by_state,
        subset_replay_speed_output_dir,
    )

    for state_name in STATE_ORDER:
        state_replay_speed = replay_speed_by_state[state_name]
        print(
            f"{state_name}: replay n={state_replay_speed.size} "
            f"mean={np.mean(state_replay_speed):.3f} m/s"
        )
    print(f"Saved replay-speed figures to {subset_replay_speed_output_dir}")
