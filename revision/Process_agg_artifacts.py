#!/usr/bin/env python3
"""Aggregate hybrid-drift-diffusion artifacts by session and brain state."""

from __future__ import annotations

import pickle
import re
from pathlib import Path
from typing import Any

import numpy as np


POSTERIOR_PATTERN = re.compile(r"^acausal_posteriors_(\d+)_(\d+)\.pkl$")
STATE_ORDER = ("pre", "awake", "post")
OUTPUT_FILENAME = "hybrid_drift_diffusion_by_brain_state.pkl"

SESSION_CONFIG: dict[str, dict[str, Any]] = {
    "rat1_linear1": {
        "result_dir": "results0505/rat1_linear1/dynamics_models/hybrid_drift_diffusion",
        "ranges": {
            "pre": [(0, 420)],
            "awake": [(420, 652)],
            "post": [(652, 2504)],
        },
    },
    "rat1_linear2": {
        "result_dir": "results0505/rat1_linear2/dynamics_models/hybrid_drift_diffusion",
        "ranges": {
            "pre": [(0, 776)],
            "awake": [(776, 933)],
            "post": [(933, 2204)],
        },
    },
    "rat1_linear3": {
        "result_dir": "results0505/rat1_linear3/dynamics_models/hybrid_drift_diffusion",
        "ranges": {
            "pre": [(0, 812)],
            "awake": [(812, 870), (1537, 1732), (2682, 2795)],
            "post": [(870, 1537), (1732, 2682), (2795, 3923)],
        },
    },
    "rat1_linear4": {
        "result_dir": "results0505/rat1_linear4/dynamics_models/hybrid_drift_diffusion",
        "ranges": {
            "pre": [(0, 575)],
            "awake": [(575, 652), (1837, 2035), (3600, 3676)],
            "post": [(652, 1837), (2035, 3600), (3676, 5627)],
        },
    },
    "rat2_linear1": {
        "result_dir": "results0505/rat2_linear1/dynamics_models/hybrid_drift_diffusion",
        "ranges": {
            "pre": [(0, 631)],
            "awake": [(631, 672)],
            "post": [(672, 1225)],
        },
    },
    "rat2_linear2": {
        "result_dir": "results0505/rat2_linear2/dynamics_models/hybrid_drift_diffusion",
        "ranges": {
            "pre": [(0, 734)],
            "awake": [(734, 779)],
            "post": [(779, 1792)],
        },
    },
    "rat3_linear3": {
        "result_dir": "results0505/rat3_linear3/dynamics_models/hybrid_drift_diffusion",
        "ranges": {
            "pre": [],
            "awake": [(0, 16), (16, 67), (67, 90)],
            "post": [],
        },
    },
    "rat5_linear3": {
        "result_dir": "results0505/rat5_linear3/dynamics_models/hybrid_drift_diffusion",
        "ranges": {
            "pre": [(0, 1428)],
            "awake": [(1428, 1475)],
            "post": [(1475, 2910)],
        },
    },
    "rat5_linear4": {
        "result_dir": "results0505/rat5_linear4/dynamics_models/hybrid_drift_diffusion",
        "ranges": {
            "pre": [(0, 1373)],
            "awake": [(1373, 1456)],
            "post": [(1456, 2997)],
        },
    },
}


def _load_pickle(path: Path) -> Any:
    with path.open("rb") as handle:
        return pickle.load(handle)


def _validate_ranges(
    session_id: str,
    state_ranges: dict[str, list[tuple[int, int]]],
    total_count: int,
) -> None:
    intervals: list[tuple[int, int, str]] = []
    for state in STATE_ORDER:
        for start, end in state_ranges[state]:
            if not (0 <= start <= end <= total_count):
                raise ValueError(
                    f"{session_id}: invalid {state} range {(start, end)} "
                    f"for total ripple count {total_count}"
                )
            intervals.append((start, end, state))

    intervals.sort(key=lambda item: (item[0], item[1], item[2]))
    covered_until = 0
    for start, end, state in intervals:
        if start != covered_until:
            raise ValueError(
                f"{session_id}: ranges do not cover ripples exactly once; "
                f"expected next start {covered_until}, got {start} in {state}"
            )
        covered_until = end

    if covered_until != total_count:
        raise ValueError(
            f"{session_id}: ranges stop at {covered_until}, expected {total_count}"
        )


def _slice_sequence(
    seq: list[Any] | np.ndarray,
    ranges: list[tuple[int, int]],
) -> list[Any]:
    items: list[Any] = []
    for start, end in ranges:
        if isinstance(seq, np.ndarray):
            items.extend(seq[start:end].tolist())
        else:
            items.extend(seq[start:end])
    return items


def _slice_rows(arr: np.ndarray, ranges: list[tuple[int, int]]) -> np.ndarray:
    if not ranges:
        return np.empty((0, arr.shape[1]), dtype=arr.dtype)
    chunks = [arr[start:end] for start, end in ranges]
    return np.concatenate(chunks, axis=0)


def _load_session_optim(result_dir: Path) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    optim_path = result_dir / "optim_results.npz"
    with np.load(optim_path, allow_pickle=True) as loaded:
        meta = {
            "place_fields": loaded["place_fields"],
            "time_window": float(loaded["time_window"]),
            "position_window": float(loaded["position_window"]),
        }
        spike_trains = loaded["ripple_spike_trains"]
        optim_results = loaded["optim_results"]
    return meta, spike_trains, optim_results


def _load_dynamic_categories(inference_dir: Path, expected_count: int) -> list[np.ndarray]:
    dynamic_path = inference_dir / "dynamic_categories.pkl"
    dynamic_categories = _load_pickle(dynamic_path)
    if not isinstance(dynamic_categories, list):
        raise TypeError(f"{dynamic_path}: expected list, got {type(dynamic_categories).__name__}")
    if len(dynamic_categories) != expected_count:
        raise ValueError(
            f"{dynamic_path}: expected {expected_count} entries, got {len(dynamic_categories)}"
        )
    return dynamic_categories


def _load_combo_dynamics(result_dir: Path, expected_count: int) -> list[set[str]]:
    combo_path = result_dir / "combo_dynamics.pkl"
    combo_dynamics = _load_pickle(combo_path)
    if not isinstance(combo_dynamics, list):
        raise TypeError(f"{combo_path}: expected list, got {type(combo_dynamics).__name__}")
    if len(combo_dynamics) != expected_count:
        raise ValueError(
            f"{combo_path}: expected {expected_count} entries, got {len(combo_dynamics)}"
        )
    return combo_dynamics


def _load_acausal_posteriors(inference_dir: Path, expected_count: int) -> list[np.ndarray]:
    chunk_files: list[tuple[int, int, Path]] = []
    for path in inference_dir.iterdir():
        match = POSTERIOR_PATTERN.match(path.name)
        if match is None:
            continue
        chunk_files.append((int(match.group(1)), int(match.group(2)), path))

    if not chunk_files:
        raise FileNotFoundError(f"{inference_dir}: no acausal posterior chunks found")

    chunk_files.sort(key=lambda item: item[0])
    posteriors: list[np.ndarray] = []
    next_start = 0
    for start, end, path in chunk_files:
        if start != next_start:
            raise ValueError(
                f"{path}: chunk starts at {start}, expected {next_start}"
            )
        chunk = _load_pickle(path)
        if not isinstance(chunk, list):
            raise TypeError(f"{path}: expected list, got {type(chunk).__name__}")
        if len(chunk) != end - start:
            raise ValueError(
                f"{path}: filename span {(start, end)} does not match "
                f"payload length {len(chunk)}"
            )
        posteriors.extend(chunk)
        next_start = end

    if next_start != expected_count:
        raise ValueError(
            f"{inference_dir}: posterior chunks stop at {next_start}, expected {expected_count}"
        )
    if len(posteriors) != expected_count:
        raise ValueError(
            f"{inference_dir}: loaded {len(posteriors)} posteriors, expected {expected_count}"
        )
    return posteriors


def _build_state_payload(
    ranges: list[tuple[int, int]],
    spike_trains: np.ndarray,
    optim_results: np.ndarray,
    dynamic_categories: list[np.ndarray],
    combo_dynamics: list[set[str]],
    acausal_posteriors: list[np.ndarray],
) -> dict[str, Any]:
    return {
        "spike_trains": _slice_sequence(spike_trains, ranges),
        "optim_results": _slice_rows(optim_results, ranges),
        "dynamic_categories": _slice_sequence(dynamic_categories, ranges),
        "combo_dynamics": _slice_sequence(combo_dynamics, ranges),
        "acausal_posteriors": _slice_sequence(acausal_posteriors, ranges),
    }


def _validate_state_payload_lengths(
    session_id: str,
    state_name: str,
    payload: dict[str, Any],
) -> None:
    n_spikes = len(payload["spike_trains"])
    n_optim = int(payload["optim_results"].shape[0])
    n_dynamic = len(payload["dynamic_categories"])
    n_combo = len(payload["combo_dynamics"])
    n_posteriors = len(payload["acausal_posteriors"])
    if len({n_spikes, n_optim, n_dynamic, n_combo, n_posteriors}) != 1:
        raise ValueError(
            f"{session_id}/{state_name}: inconsistent lengths "
            f"spikes={n_spikes}, optim={n_optim}, "
            f"dynamic={n_dynamic}, combo={n_combo}, posteriors={n_posteriors}"
        )


def _aggregate_session(project_root: Path, session_id: str, cfg: dict[str, Any]) -> dict[str, Any]:
    result_dir = project_root / cfg["result_dir"]
    inference_dir = result_dir / "inference"

    meta, spike_trains, optim_results = _load_session_optim(result_dir)
    total_count = len(spike_trains)
    if optim_results.shape[0] != total_count:
        raise ValueError(
            f"{session_id}: optim_results rows {optim_results.shape[0]} "
            f"do not match ripple count {total_count}"
        )

    state_ranges = cfg["ranges"]
    _validate_ranges(session_id, state_ranges, total_count)

    dynamic_categories = _load_dynamic_categories(inference_dir, total_count)
    combo_dynamics = _load_combo_dynamics(result_dir, total_count)
    acausal_posteriors = _load_acausal_posteriors(inference_dir, total_count)

    session_payload: dict[str, Any] = {"meta": meta}
    for state_name in STATE_ORDER:
        payload = _build_state_payload(
            state_ranges[state_name],
            spike_trains,
            optim_results,
            dynamic_categories,
            combo_dynamics,
            acausal_posteriors,
        )
        _validate_state_payload_lengths(session_id, state_name, payload)
        session_payload[state_name] = payload

    return session_payload


def aggregate_all_sessions(project_root: Path) -> dict[str, Any]:
    aggregated: dict[str, Any] = {}
    for session_id, cfg in SESSION_CONFIG.items():
        session_payload = _aggregate_session(project_root, session_id, cfg)
        aggregated[session_id] = session_payload
        state_counts = {
            state: len(session_payload[state]["spike_trains"])
            for state in STATE_ORDER
        }
        print(
            f"{session_id}: pre={state_counts['pre']} "
            f"awake={state_counts['awake']} post={state_counts['post']}"
        )
    return aggregated


def main() -> None:
    script_dir = Path(__file__).resolve().parent
    project_root = script_dir.parent
    output_dir = script_dir / "artifacts"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / OUTPUT_FILENAME

    aggregated = aggregate_all_sessions(project_root)
    with output_path.open("wb") as handle:
        pickle.dump(aggregated, handle, protocol=pickle.HIGHEST_PROTOCOL)

    print(f"Saved aggregated artifacts to {output_path}")


if __name__ == "__main__":
    main()
