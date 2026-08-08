#!/usr/bin/env python3
"""Detect full-session population-spike (MUA) events independently of LFP.

The output format intentionally matches the per-session MUA artifacts produced
by ``submission-plos/Figure_event_detection.py``.  Despite the legacy
``ripples`` field name, event candidates in this script are derived solely
from the spike raster in ``processed_data.npz``; no LFP ripple artifact is
loaded or required.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.stats import zscore


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_DATASET_ROOT = Path.home() / "Datasets" / "Neural_data" / "Pfeiffer1D"
DEFAULT_OUTPUT_DIR = SCRIPT_DIR /"artifacts" / "events"

SESSION_IDS = (
    "rat1_linear1",
    "rat1_linear2",
    "rat1_linear3",
    "rat1_linear4",
    "rat2_linear1",
    "rat2_linear2",
    "rat3_linear3",
    "rat5_linear3",
    "rat5_linear4",
)

KERNEL_WID = 0.0125
ZSCORE_THRE = 3.0
DURATION_LOW_MS = 50.0
DURATION_HIGH_MS = 2000.0
SPEED_THRE = 5.0
REPLAY_TIME_WINDOW = 0.01
REPLAY_TIME_WINDOW_MOV = 0.01

PROCESSED_KEYS = (
    "spike_raster_replay",
    "time_bin_size_replay",
    "time_bin_edges_replay",
    "time_bin_centers_replay",
    "time_bin_edges",
    "time_bin_centers",
    "speed_intp",
)


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Detect full-session MUA population bursts from processed spike "
            "rasters without using LFP ripple detections."
        )
    )
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=DEFAULT_DATASET_ROOT,
        help=f"Pfeiffer1D dataset root (default: {DEFAULT_DATASET_ROOT})",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Artifact directory (default: {DEFAULT_OUTPUT_DIR})",
    )
    parser.add_argument(
        "--sessions",
        nargs="+",
        choices=SESSION_IDS,
        default=list(SESSION_IDS),
        metavar="SESSION",
        help="Sessions to process (default: all nine sessions)",
    )
    args = parser.parse_args(argv)
    if len(args.sessions) != len(set(args.sessions)):
        parser.error("--sessions must not contain duplicate session IDs")
    return args


def _session_dataset_dir(dataset_root: Path, session_id: str) -> Path:
    try:
        rat_name, track_name = session_id.split("_")
    except ValueError as exc:
        raise ValueError(f"Invalid session ID: {session_id!r}") from exc
    return dataset_root / rat_name.replace("rat", "Rat") / track_name.capitalize()


def _as_epoch_sequences(values: np.ndarray) -> list[np.ndarray]:
    if isinstance(values, np.ndarray) and values.dtype == object:
        return [np.asarray(epoch, dtype=float) for epoch in values.tolist()]
    return [np.asarray(values, dtype=float)]


def _load_processed_payload(processed_path: Path) -> dict[str, Any]:
    if not processed_path.is_file():
        raise FileNotFoundError(f"Missing processed data: {processed_path}")

    with np.load(processed_path, allow_pickle=True) as loaded:
        missing = [key for key in PROCESSED_KEYS if key not in loaded.files]
        if missing:
            raise KeyError(f"{processed_path}: missing required arrays {missing}")
        payload = {
            "spike_raster_replay": loaded["spike_raster_replay"].astype(float, copy=False),
            "time_bin_size_replay": float(loaded["time_bin_size_replay"]),
            "time_bin_edges_replay": loaded["time_bin_edges_replay"].astype(float, copy=False),
            "time_bin_centers_replay": loaded["time_bin_centers_replay"].astype(float, copy=False),
            "time_bin_edges": loaded["time_bin_edges"],
            "time_bin_centers": loaded["time_bin_centers"],
            "speed_intp": loaded["speed_intp"],
        }

    spike_raster = payload["spike_raster_replay"]
    replay_edges = payload["time_bin_edges_replay"]
    replay_centers = payload["time_bin_centers_replay"]
    time_bin_size = payload["time_bin_size_replay"]
    if spike_raster.ndim != 2 or spike_raster.shape[0] == 0 or spike_raster.shape[1] == 0:
        raise ValueError(f"{processed_path}: expected a non-empty 2D replay spike raster")
    if replay_centers.ndim != 1 or replay_centers.shape[0] != spike_raster.shape[0]:
        raise ValueError(f"{processed_path}: replay centers do not align with the spike raster")
    if replay_edges.ndim != 1 or replay_edges.shape[0] != spike_raster.shape[0] + 1:
        raise ValueError(f"{processed_path}: replay edges do not align with the spike raster")
    if not np.isfinite(time_bin_size) or time_bin_size <= 0.0:
        raise ValueError(f"{processed_path}: invalid replay time-bin size {time_bin_size}")
    return payload


def _build_combined_replay_raster(
    spike_raster_replay: np.ndarray,
    time_bin_size_replay: float,
    time_bin_edges_replay: np.ndarray,
    time_bin_centers_replay: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    ratio = int(round(REPLAY_TIME_WINDOW / time_bin_size_replay))
    ratio_mov = int(round(REPLAY_TIME_WINDOW_MOV / time_bin_size_replay))
    if ratio <= 0 or ratio_mov <= 0:
        raise ValueError("Replay aggregation ratios must be positive")
    if not np.isclose(ratio * time_bin_size_replay, REPLAY_TIME_WINDOW):
        raise ValueError(
            f"Replay time window {REPLAY_TIME_WINDOW} is not divisible by "
            f"time bin {time_bin_size_replay}"
        )
    if not np.isclose(ratio_mov * time_bin_size_replay, REPLAY_TIME_WINDOW_MOV):
        raise ValueError(
            f"Replay advance {REPLAY_TIME_WINDOW_MOV} is not divisible by "
            f"time bin {time_bin_size_replay}"
        )
    if ratio != ratio_mov:
        raise ValueError("This analysis expects non-overlapping 10 ms replay bins")
    if spike_raster_replay.shape[0] < ratio:
        raise ValueError("Replay spike raster is shorter than one 10 ms output bin")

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
        raise ValueError("Run epoch arrays have inconsistent epoch counts")
    if not edge_epochs:
        raise ValueError("At least one run epoch is required")

    for epoch_index, (edges, centers, speed) in enumerate(
        zip(edge_epochs, center_epochs, speed_epochs)
    ):
        if edges.ndim != 1 or centers.ndim != 1 or speed.ndim != 1:
            raise ValueError(f"Run epoch {epoch_index} arrays must be one-dimensional")
        if edges.size != centers.size + 1 or speed.size != centers.size or centers.size == 0:
            raise ValueError(f"Run epoch {epoch_index} arrays have inconsistent lengths")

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


def _extend_threshold_to_mean(
    zscore_data: np.ndarray,
    threshold: float,
) -> list[tuple[int, int]]:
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
) -> tuple[bool, float]:
    if len(run_times) == 1:
        run_start, run_end = run_times[0]
        outside = (end_time < run_start) or (start_time > run_end)
        if outside:
            return True, float("nan")

        mean_speed = float(np.mean(np.interp(event_timepoints, run_centers[0], speed_epochs[0])))
        if mean_speed >= SPEED_THRE:
            return False, mean_speed
        return True, mean_speed

    outside_all = all(
        (end_time < run_start) or (start_time > run_end)
        for run_start, run_end in run_times
    )
    if outside_all:
        return True, float("nan")

    for (run_start, run_end), centers, speed in zip(run_times, run_centers, speed_epochs):
        if start_time >= run_start and end_time <= run_end:
            mean_speed = float(np.mean(np.interp(event_timepoints, centers, speed)))
            if mean_speed >= SPEED_THRE:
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


def _validate_event_payload(payload: dict[str, np.ndarray], session_id: str) -> None:
    event_fields = (
        "start_ids",
        "end_ids",
        "start_times",
        "end_times",
        "mean_speeds",
        "duration_ms",
        "ripples",
    )
    event_count = len(payload["start_ids"])
    for field in event_fields:
        if len(payload[field]) != event_count:
            raise ValueError(
                f"{session_id}: {field} has {len(payload[field])} entries, expected {event_count}"
            )

    centers = payload["time_bin_centers_replay"]
    edges = payload["time_bin_edges_replay"]
    for field in ("mua_signal", "mua_smoothed", "mua_zscore"):
        if payload[field].shape != centers.shape:
            raise ValueError(f"{session_id}: {field} does not align with the replay time grid")
    if edges.shape != (centers.size + 1,):
        raise ValueError(f"{session_id}: replay time edges do not align with centers")

    start_ids = payload["start_ids"]
    end_ids = payload["end_ids"]
    if event_count == 0:
        return
    if np.any(start_ids < 0) or np.any(end_ids < start_ids) or np.any(end_ids >= centers.size):
        raise ValueError(f"{session_id}: event indices are out of bounds")
    if not np.array_equal(payload["start_times"], edges[start_ids]):
        raise ValueError(f"{session_id}: event start times do not match their time-bin edges")
    if not np.array_equal(payload["end_times"], edges[end_ids + 1]):
        raise ValueError(f"{session_id}: event end times do not match their time-bin edges")
    expected_duration = (payload["end_times"] - payload["start_times"]) * 1000.0
    if not np.array_equal(payload["duration_ms"], expected_duration):
        raise ValueError(f"{session_id}: event durations are inconsistent with event times")
    if np.any(payload["duration_ms"] <= DURATION_LOW_MS) or np.any(
        payload["duration_ms"] >= DURATION_HIGH_MS
    ):
        raise ValueError(f"{session_id}: an event violates the duration thresholds")

    for event_index, (ripple, start_id, end_id) in enumerate(
        zip(payload["ripples"], start_ids, end_ids)
    ):
        expected_rows = int(end_id - start_id + 1)
        if np.asarray(ripple).ndim != 2 or np.asarray(ripple).shape[0] != expected_rows:
            raise ValueError(
                f"{session_id}: event {event_index} raster does not match its event indices"
            )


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


def _detect_session(dataset_root: Path, session_id: str) -> dict[str, np.ndarray]:
    dataset_dir = _session_dataset_dir(dataset_root, session_id)
    processed_path = dataset_dir / "processed" / "processed_data.npz"
    processed = _load_processed_payload(processed_path)
    spike_raster_combine, combined_time_centers, combined_time_edges = (
        _build_combined_replay_raster(
            processed["spike_raster_replay"],
            processed["time_bin_size_replay"],
            processed["time_bin_edges_replay"],
            processed["time_bin_centers_replay"],
        )
    )
    run_times, run_centers, speed_epochs = _load_run_epochs(
        processed["time_bin_edges"],
        processed["time_bin_centers"],
        processed["speed_intp"],
    )
    payload = _detect_mua_events(
        spike_raster_combine=spike_raster_combine,
        combined_time_centers=combined_time_centers,
        combined_time_edges=combined_time_edges,
        run_times=run_times,
        run_centers=run_centers,
        speed_epochs=speed_epochs,
    )
    _validate_event_payload(payload, session_id)
    return payload


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    dataset_root = args.dataset_root.expanduser()
    output_dir = args.output_dir.expanduser()
    if not dataset_root.is_dir():
        raise FileNotFoundError(f"Dataset root does not exist: {dataset_root}")
    output_dir.mkdir(parents=True, exist_ok=True)

    total_events = 0
    for session_id in args.sessions:
        print(f"Processing {session_id}...")
        payload = _detect_session(dataset_root, session_id)
        output_path = output_dir / f"{session_id}_mua_events.npz"
        _save_mua_artifact(output_path, payload)
        event_count = len(payload["start_ids"])
        total_events += event_count
        print(f"{session_id}: MUA={event_count} saved={output_path}")

    print(f"Detected {total_events} MUA events across {len(args.sessions)} session(s).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
