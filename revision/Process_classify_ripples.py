#!/usr/bin/env python3
"""Derive ripple subset indices for each session and brain state."""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from Process_agg_artifacts import SESSION_CONFIG, STATE_ORDER


DD_LABEL = "dd"
UNIFORM_LABEL = "fr"
STATIONARY_LABEL = "st"
UNCLASSIFIED_LABEL = "un"
DYNAMIC_LABEL_COUNT = 3
MIN_CONSECUTIVE_BINS = 5
COMBO_MIN_CONSECUTIVE_BINS = 2
CLASSIFICATION_THRESHOLD = 0.7
INPUT_FILENAME = "hybrid_drift_diffusion_by_brain_state.pkl"
DD_OUTPUT_FILENAME = "hybrid_drift_diffusion_dd_ripples_by_brain_state.pkl"
STATIONARY_OUTPUT_FILENAME = "hybrid_drift_diffusion_stationary_ripples_by_brain_state.pkl"
UNIFORM_OUTPUT_FILENAME = "hybrid_drift_diffusion_uniform_ripples_by_brain_state.pkl"
EXPECTED_TOTALS = {
    "dd": {"pre": 462, "awake": 630, "post": 2231},
    "stationary": {"pre": 696, "awake": 390, "post": 2030},
    "uniform": {"pre": 1010, "awake": 14, "post": 1540},
}

SubsetArtifact = dict[str, dict[str, np.ndarray]]


def _load_pickle(path: Path) -> Any:
    with path.open("rb") as handle:
        return pickle.load(handle)


def _save_pickle(path: Path, payload: Any) -> None:
    with path.open("wb") as handle:
        pickle.dump(payload, handle, protocol=pickle.HIGHEST_PROTOCOL)


def _ordered_session_ids(aggregated: dict[str, Any]) -> list[str]:
    configured_session_ids = list(SESSION_CONFIG)
    extra_session_ids = sorted(set(aggregated) - set(configured_session_ids))
    return configured_session_ids + extra_session_ids


def _has_minimum_dd_run(labels: Sequence[Any]) -> bool:
    consecutive_count = 0
    for label in labels:
        if label == DD_LABEL:
            consecutive_count += 1
            if consecutive_count >= MIN_CONSECUTIVE_BINS:
                return True
        else:
            consecutive_count = 0
    return False


def _all_bins_equal(labels: np.ndarray, target_label: str) -> bool:
    return bool(np.all(labels == target_label))


def posterior_to_bin_labels(
    acausal_posterior: np.ndarray,
    session_id: str,
    state_name: str,
    ripple_index: int,
) -> np.ndarray:
    posterior_array = np.asarray(acausal_posterior)
    if posterior_array.ndim < 2:
        raise ValueError(
            f"{session_id}/{state_name}/{ripple_index}: posterior must have at least 2 dimensions, "
            f"got shape {posterior_array.shape}"
        )
    if posterior_array.shape[1] != DYNAMIC_LABEL_COUNT:
        raise ValueError(
            f"{session_id}/{state_name}/{ripple_index}: expected dynamics axis of size "
            f"{DYNAMIC_LABEL_COUNT}, got shape {posterior_array.shape}"
        )

    if posterior_array.ndim == 2:
        dynamics_marginal = posterior_array
    else:
        dynamics_marginal = posterior_array.sum(axis=tuple(range(2, posterior_array.ndim)))

    dynamics_marginal = np.squeeze(dynamics_marginal)
    if dynamics_marginal.ndim == 1:
        if dynamics_marginal.shape[0] != DYNAMIC_LABEL_COUNT:
            raise ValueError(
                f"{session_id}/{state_name}/{ripple_index}: expected squeezed posterior "
                f"shape (*, {DYNAMIC_LABEL_COUNT}), got {dynamics_marginal.shape}"
            )
        dynamics_marginal = dynamics_marginal[np.newaxis, :]

    if dynamics_marginal.ndim != 2 or dynamics_marginal.shape[1] != DYNAMIC_LABEL_COUNT:
        raise ValueError(
            f"{session_id}/{state_name}/{ripple_index}: expected dynamics marginal "
            f"shape (T, {DYNAMIC_LABEL_COUNT}), got {dynamics_marginal.shape}"
        )
    if not np.all(np.isfinite(dynamics_marginal)):
        raise ValueError(
            f"{session_id}/{state_name}/{ripple_index}: posterior contains non-finite values"
        )

    labels = np.full(dynamics_marginal.shape[0], UNCLASSIFIED_LABEL, dtype=object)
    dd_probs = dynamics_marginal[:, 0]
    uniform_probs = dynamics_marginal[:, 1]
    stationary_probs = dynamics_marginal[:, 2]

    labels[dd_probs >= CLASSIFICATION_THRESHOLD] = DD_LABEL
    labels[uniform_probs >= CLASSIFICATION_THRESHOLD] = UNIFORM_LABEL
    labels[stationary_probs >= CLASSIFICATION_THRESHOLD] = STATIONARY_LABEL

    unresolved = labels == UNCLASSIFIED_LABEL
    labels[unresolved & ((stationary_probs + dd_probs) >= CLASSIFICATION_THRESHOLD)] = STATIONARY_LABEL
    return labels


def dynamic_labels_to_combo(
    labels: Sequence[Any],
    min_consecutive_bins: int = COMBO_MIN_CONSECUTIVE_BINS,
) -> set[str]:
    labels_array = np.asarray(labels, dtype=object)
    if labels_array.ndim != 1:
        raise ValueError(f"dynamic labels must be 1D, got shape {labels_array.shape}")
    if min_consecutive_bins < 1:
        raise ValueError(f"min_consecutive_bins must be positive, got {min_consecutive_bins}")

    unknown_labels = set(np.unique(labels_array)).difference(
        {DD_LABEL, UNIFORM_LABEL, STATIONARY_LABEL, UNCLASSIFIED_LABEL}
    )
    if unknown_labels:
        raise KeyError(f"Unknown dynamic labels: {sorted(unknown_labels)}")

    event_set: set[str] = set()
    if labels_array.size == 0:
        return event_set

    start = 0
    for idx in range(1, len(labels_array) + 1):
        if idx == len(labels_array) or labels_array[idx] != labels_array[start]:
            run_label = labels_array[start]
            run_length = idx - start
            if run_length >= min_consecutive_bins:
                event_set.add(str(run_label))
            start = idx
    return event_set


def posterior_to_combo(
    acausal_posterior: np.ndarray,
    session_id: str,
    state_name: str,
    ripple_index: int,
    min_consecutive_bins: int = COMBO_MIN_CONSECUTIVE_BINS,
) -> set[str]:
    labels = posterior_to_bin_labels(
        acausal_posterior,
        session_id,
        state_name,
        ripple_index,
    )
    return dynamic_labels_to_combo(labels, min_consecutive_bins=min_consecutive_bins)


def _classify_state_ripples(
    acausal_posteriors: list[np.ndarray],
    session_id: str,
    state_name: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if not isinstance(acausal_posteriors, list):
        raise TypeError(
            f"{session_id}/{state_name}: acausal_posteriors must be a list, "
            f"got {type(acausal_posteriors).__name__}"
        )

    dd_indices: list[int] = []
    stationary_indices: list[int] = []
    uniform_indices: list[int] = []
    for ripple_index, acausal_posterior in enumerate(acausal_posteriors):
        labels = posterior_to_bin_labels(
            acausal_posterior,
            session_id,
            state_name,
            ripple_index,
        )
        if _has_minimum_dd_run(labels):
            dd_indices.append(ripple_index)
        if _all_bins_equal(labels, STATIONARY_LABEL):
            stationary_indices.append(ripple_index)
        if _all_bins_equal(labels, UNIFORM_LABEL):
            uniform_indices.append(ripple_index)

    return (
        np.asarray(dd_indices, dtype=np.int64),
        np.asarray(stationary_indices, dtype=np.int64),
        np.asarray(uniform_indices, dtype=np.int64),
    )


def build_ripple_subset_artifacts(
    aggregated: dict[str, Any],
) -> tuple[SubsetArtifact, SubsetArtifact, SubsetArtifact]:
    dd_ripples_by_state: SubsetArtifact = {}
    stationary_ripples_by_state: SubsetArtifact = {}
    uniform_ripples_by_state: SubsetArtifact = {}

    for session_id in _ordered_session_ids(aggregated):
        if session_id not in aggregated:
            raise KeyError(f"Missing session in aggregate artifact: {session_id}")

        session_payload = aggregated[session_id]
        if not isinstance(session_payload, dict):
            raise TypeError(
                f"{session_id}: session payload must be a dict, "
                f"got {type(session_payload).__name__}"
            )

        dd_session_output: dict[str, np.ndarray] = {}
        stationary_session_output: dict[str, np.ndarray] = {}
        uniform_session_output: dict[str, np.ndarray] = {}
        for state_name in STATE_ORDER:
            if state_name not in session_payload:
                raise KeyError(f"{session_id}: missing brain state {state_name}")

            state_payload = session_payload[state_name]
            if not isinstance(state_payload, dict):
                raise TypeError(
                    f"{session_id}/{state_name}: state payload must be a dict, "
                    f"got {type(state_payload).__name__}"
                )

            acausal_posteriors = state_payload.get("acausal_posteriors")
            dd_indices, stationary_indices, uniform_indices = _classify_state_ripples(
                acausal_posteriors,
                session_id,
                state_name,
            )
            dd_session_output[state_name] = dd_indices
            stationary_session_output[state_name] = stationary_indices
            uniform_session_output[state_name] = uniform_indices

        dd_ripples_by_state[session_id] = dd_session_output
        stationary_ripples_by_state[session_id] = stationary_session_output
        uniform_ripples_by_state[session_id] = uniform_session_output

    return dd_ripples_by_state, stationary_ripples_by_state, uniform_ripples_by_state


def _validate_classification_source_payload(aggregated: dict[str, Any]) -> None:
    for session_id in _ordered_session_ids(aggregated):
        if session_id not in aggregated:
            raise KeyError(f"Missing session in aggregate artifact: {session_id}")

        session_payload = aggregated[session_id]
        if not isinstance(session_payload, dict):
            raise TypeError(
                f"{session_id}: session payload must be a dict, "
                f"got {type(session_payload).__name__}"
            )

        for state_name in STATE_ORDER:
            if state_name not in session_payload:
                raise KeyError(f"{session_id}: missing brain state {state_name}")

            state_payload = session_payload[state_name]
            if not isinstance(state_payload, dict):
                raise TypeError(
                    f"{session_id}/{state_name}: state payload must be a dict, "
                    f"got {type(state_payload).__name__}"
                )
            if "spike_trains" not in state_payload:
                raise KeyError(f"{session_id}/{state_name}: missing spike_trains")
            if "acausal_posteriors" not in state_payload:
                raise KeyError(f"{session_id}/{state_name}: missing acausal_posteriors")

            spike_trains = state_payload["spike_trains"]
            acausal_posteriors = state_payload["acausal_posteriors"]
            if not isinstance(acausal_posteriors, list):
                raise TypeError(
                    f"{session_id}/{state_name}: acausal_posteriors must be a list, "
                    f"got {type(acausal_posteriors).__name__}"
                )
            if len(spike_trains) != len(acausal_posteriors):
                raise ValueError(
                    f"{session_id}/{state_name}: inconsistent lengths "
                    f"spike_trains={len(spike_trains)} "
                    f"acausal_posteriors={len(acausal_posteriors)}"
                )


def _validate_subset_index_payload(
    subset_payload: SubsetArtifact,
    aggregated: dict[str, Any],
    label: str,
) -> None:
    expected_sessions = set(_ordered_session_ids(aggregated))
    payload_sessions = set(subset_payload)
    if payload_sessions != expected_sessions:
        missing = sorted(expected_sessions - payload_sessions)
        extra = sorted(payload_sessions - expected_sessions)
        raise ValueError(f"{label}: session mismatch missing={missing} extra={extra}")

    for session_id in _ordered_session_ids(aggregated):
        session_output = subset_payload[session_id]
        missing_states = [state_name for state_name in STATE_ORDER if state_name not in session_output]
        extra_states = sorted(set(session_output) - set(STATE_ORDER))
        if missing_states or extra_states:
            raise ValueError(
                f"{label}: {session_id} state mismatch missing={missing_states} extra={extra_states}"
            )

        for state_name in STATE_ORDER:
            indices = session_output[state_name]
            if not isinstance(indices, np.ndarray):
                raise TypeError(
                    f"{label}: {session_id}/{state_name}: output must be a numpy.ndarray, "
                    f"got {type(indices).__name__}"
                )
            if indices.ndim != 1:
                raise ValueError(
                    f"{label}: {session_id}/{state_name}: output must be 1D, got shape {indices.shape}"
                )
            if indices.dtype != np.int64:
                raise TypeError(
                    f"{label}: {session_id}/{state_name}: output dtype must be int64, "
                    f"got {indices.dtype}"
                )
            if indices.size > 1 and np.any(indices[1:] <= indices[:-1]):
                raise ValueError(
                    f"{label}: {session_id}/{state_name}: output indices must be sorted and unique"
                )

            state_count = len(aggregated[session_id][state_name]["acausal_posteriors"])
            if indices.size > 0 and (indices[0] < 0 or indices[-1] >= state_count):
                raise ValueError(
                    f"{label}: {session_id}/{state_name}: output indices out of bounds "
                    f"for state size {state_count}"
                )


def _reconstruct_session_global_indices(
    session_indices: dict[str, np.ndarray],
    state_ranges: dict[str, list[tuple[int, int]]],
) -> np.ndarray:
    total_count = sum(end - start for ranges in state_ranges.values() for start, end in ranges)
    keep_mask = np.zeros(total_count, dtype=bool)

    for state_name in STATE_ORDER:
        local_indices = session_indices[state_name]
        expected_state_count = sum(end - start for start, end in state_ranges[state_name])

        offset = 0
        for start, end in state_ranges[state_name]:
            chunk_size = end - start
            in_chunk = (local_indices >= offset) & (local_indices < offset + chunk_size)
            global_indices = local_indices[in_chunk] - offset + start
            keep_mask[global_indices] = True
            offset += chunk_size

        if offset != expected_state_count:
            raise ValueError(
                f"{state_name}: mapped {offset} local positions, expected {expected_state_count}"
            )

    return np.flatnonzero(keep_mask).astype(np.int64, copy=False)


def _validate_legacy_consistency(
    project_root: Path,
    dd_ripples_by_state: SubsetArtifact,
) -> None:
    for session_id, cfg in SESSION_CONFIG.items():
        if session_id not in dd_ripples_by_state:
            raise KeyError(f"Missing session in DD output: {session_id}")

        reconstructed = _reconstruct_session_global_indices(
            dd_ripples_by_state[session_id],
            cfg["ranges"],
        )
        legacy_path = project_root / cfg["result_dir"] / "dd_ripples.npy"
        legacy_indices = np.load(legacy_path)
        if not np.array_equal(reconstructed, legacy_indices):
            raise ValueError(
                f"{session_id}: reconstructed global DD indices do not match {legacy_path}"
            )


def _validate_artifact_equality(
    expected: SubsetArtifact,
    actual: SubsetArtifact,
    label: str,
) -> None:
    if set(expected) != set(actual):
        missing = sorted(set(expected) - set(actual))
        extra = sorted(set(actual) - set(expected))
        raise ValueError(f"{label}: session mismatch missing={missing} extra={extra}")

    for session_id in expected:
        if set(expected[session_id]) != set(actual[session_id]):
            missing = sorted(set(expected[session_id]) - set(actual[session_id]))
            extra = sorted(set(actual[session_id]) - set(expected[session_id]))
            raise ValueError(
                f"{label}: {session_id} state mismatch missing={missing} extra={extra}"
            )
        for state_name in expected[session_id]:
            if not np.array_equal(expected[session_id][state_name], actual[session_id][state_name]):
                raise ValueError(
                    f"{label}: {session_id}/{state_name} does not match the existing artifact"
                )


def _count_by_state(subset_payload: SubsetArtifact) -> dict[str, int]:
    return {
        state_name: int(sum(subset_payload[session_id][state_name].size for session_id in SESSION_CONFIG))
        for state_name in STATE_ORDER
    }


def _validate_expected_totals(
    subset_payload: SubsetArtifact,
    expected_totals: dict[str, int],
    label: str,
) -> None:
    actual_totals = _count_by_state(subset_payload)
    if actual_totals != expected_totals:
        raise ValueError(f"{label}: expected totals {expected_totals}, got {actual_totals}")


def _print_subset_totals(label: str, subset_payload: SubsetArtifact) -> None:
    totals = _count_by_state(subset_payload)
    total_count = sum(totals.values())
    print(
        f"{label}: pre={totals['pre']} awake={totals['awake']} "
        f"post={totals['post']} total={total_count}"
    )


def main() -> None:
    script_dir = Path(__file__).resolve().parent
    project_root = script_dir.parent
    artifact_dir = script_dir / "artifacts"
    input_path = artifact_dir / INPUT_FILENAME
    dd_output_path = artifact_dir / DD_OUTPUT_FILENAME
    stationary_output_path = artifact_dir / STATIONARY_OUTPUT_FILENAME
    uniform_output_path = artifact_dir / UNIFORM_OUTPUT_FILENAME

    aggregated = _load_pickle(input_path)
    existing_dd_ripples_by_state = _load_pickle(dd_output_path)

    _validate_classification_source_payload(aggregated)
    (
        dd_ripples_by_state,
        stationary_ripples_by_state,
        uniform_ripples_by_state,
    ) = build_ripple_subset_artifacts(aggregated)

    _validate_subset_index_payload(dd_ripples_by_state, aggregated, "dd")
    _validate_subset_index_payload(stationary_ripples_by_state, aggregated, "stationary")
    _validate_subset_index_payload(uniform_ripples_by_state, aggregated, "uniform")
    _validate_legacy_consistency(project_root, dd_ripples_by_state)
    _validate_artifact_equality(existing_dd_ripples_by_state, dd_ripples_by_state, "dd")
    _validate_expected_totals(dd_ripples_by_state, EXPECTED_TOTALS["dd"], "dd")
    _validate_expected_totals(
        stationary_ripples_by_state,
        EXPECTED_TOTALS["stationary"],
        "stationary",
    )
    _validate_expected_totals(uniform_ripples_by_state, EXPECTED_TOTALS["uniform"], "uniform")

    _save_pickle(dd_output_path, dd_ripples_by_state)
    _save_pickle(stationary_output_path, stationary_ripples_by_state)
    _save_pickle(uniform_output_path, uniform_ripples_by_state)

    _print_subset_totals("DD", dd_ripples_by_state)
    _print_subset_totals("Stationary", stationary_ripples_by_state)
    _print_subset_totals("Uniform", uniform_ripples_by_state)
    print(f"Saved ripple subset artifacts to {artifact_dir}")
    print(f"Validated legacy DD ripple indices for {len(SESSION_CONFIG)} sessions")


if __name__ == "__main__":
    main()
