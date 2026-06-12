#!/usr/bin/env python3
"""Print representative ripple events for example-event inspection.

This script reads the aggregated hybrid-drift-diffusion artifact, ranks
candidate SWR events within a few dynamics categories, and prints session-level
event IDs. It intentionally does not write any output artifacts.
"""

from __future__ import annotations

import pickle
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from Process_agg_artifacts import SESSION_CONFIG  # noqa: E402
from Process_classify_ripples import (  # noqa: E402
    DD_LABEL,
    STATIONARY_LABEL,
    UNCLASSIFIED_LABEL,
    UNIFORM_LABEL,
    posterior_to_bin_labels,
)


INPUT_FILENAME = "hybrid_drift_diffusion_by_brain_state.pkl"
MIN_DURATION_BINS = 10
MAX_DURATION_BINS = 30
IDEAL_DURATION_BINS = 20
DEFAULT_BIN_MS = 10.0
MIN_CLASS_OCCUPANCY = 0.5
MIN_DD_ABS_LAMBDA = 100.0
MAX_DD_ABS_LAMBDA = 200.0

DYNAMICS_INDEX = {
    DD_LABEL: 0,
    UNIFORM_LABEL: 1,
    STATIONARY_LABEL: 2,
}

CATEGORY_REQUESTS = {
    "stationary": 10,
    "uniform": 10,
    "no class": 15,
    "drift-diffusion": 10,
}

CATEGORY_LABELS = {
    "stationary": STATIONARY_LABEL,
    "uniform": UNIFORM_LABEL,
    "no class": UNCLASSIFIED_LABEL,
    "drift-diffusion": DD_LABEL,
}

SELECTION_STATE_ORDER = ("awake", "post")


@dataclass(frozen=True)
class EventScore:
    category: str
    session_id: str
    session_ripple_index: int
    state_name: str
    state_local_index: int
    duration_bins: int
    duration_ms: float
    active_neurons: int
    class_occupancy: float
    mean_target_dynamics: float
    mean_max_dynamics: float
    mean_position_peak: float
    fitted_lambda: float
    fitted_sigma: float


def _load_pickle(path: Path) -> Any:
    if not path.exists():
        raise FileNotFoundError(f"Missing required artifact: {path}")
    with path.open("rb") as handle:
        return pickle.load(handle)


def _load_aggregate(path: Path) -> dict[str, Any]:
    payload = _load_pickle(path)
    if not isinstance(payload, dict):
        raise TypeError(f"{path}: expected dict, got {type(payload).__name__}")
    return payload


def _state_expected_count(session_id: str, state_name: str) -> int:
    ranges = SESSION_CONFIG[session_id]["ranges"][state_name]
    return int(sum(end - start for start, end in ranges))


def _state_local_to_session_index(
    session_id: str,
    state_name: str,
    state_local_index: int,
) -> int:
    if state_local_index < 0:
        raise ValueError(
            f"{session_id}/{state_name}: state-local index must be non-negative, "
            f"got {state_local_index}"
        )

    offset = 0
    for start, end in SESSION_CONFIG[session_id]["ranges"][state_name]:
        chunk_size = end - start
        if offset <= state_local_index < offset + chunk_size:
            return int(start + state_local_index - offset)
        offset += chunk_size

    raise IndexError(
        f"{session_id}/{state_name}: state-local index {state_local_index} is outside "
        f"state count {offset}"
    )


def _validate_state_payload(
    session_id: str,
    state_name: str,
    state_payload: dict[str, Any],
) -> None:
    for key in ("spike_trains", "acausal_posteriors", "optim_results"):
        if key not in state_payload:
            raise KeyError(f"{session_id}/{state_name}: missing {key}")

    spike_trains = state_payload["spike_trains"]
    acausal_posteriors = state_payload["acausal_posteriors"]
    optim_results = np.asarray(state_payload["optim_results"])
    if not isinstance(spike_trains, list):
        raise TypeError(
            f"{session_id}/{state_name}: spike_trains must be a list, "
            f"got {type(spike_trains).__name__}"
        )
    if not isinstance(acausal_posteriors, list):
        raise TypeError(
            f"{session_id}/{state_name}: acausal_posteriors must be a list, "
            f"got {type(acausal_posteriors).__name__}"
        )
    if optim_results.ndim != 2 or optim_results.shape[1] < 5:
        raise ValueError(
            f"{session_id}/{state_name}: expected optim_results shape (N, >=5), "
            f"got {optim_results.shape}"
        )

    lengths = {
        "spike_trains": len(spike_trains),
        "acausal_posteriors": len(acausal_posteriors),
        "optim_results": int(optim_results.shape[0]),
    }
    expected_count = _state_expected_count(session_id, state_name)
    if len(set(lengths.values())) != 1 or next(iter(lengths.values())) != expected_count:
        raise ValueError(
            f"{session_id}/{state_name}: inconsistent state lengths {lengths}, "
            f"expected {expected_count}"
        )


def _marginalize_posterior(
    acausal_posterior: Any,
    label: str,
) -> tuple[np.ndarray, np.ndarray]:
    posterior = np.asarray(acausal_posterior, dtype=np.float64)
    if posterior.ndim != 4:
        raise ValueError(
            f"{label}: expected acausal posterior shape (T, 3, position_bins, 1), "
            f"got {posterior.shape}"
        )
    if posterior.shape[1] != 3:
        raise ValueError(f"{label}: expected 3 dynamics states, got {posterior.shape}")
    if posterior.shape[3] != 1:
        raise ValueError(f"{label}: expected final singleton axis, got {posterior.shape}")
    if not np.all(np.isfinite(posterior)):
        raise ValueError(f"{label}: acausal posterior contains non-finite values")

    dynamics_marginal = posterior.sum(axis=(2, 3))
    position_marginal = posterior.sum(axis=1)[:, :, 0]
    if dynamics_marginal.shape != (posterior.shape[0], 3):
        raise ValueError(
            f"{label}: dynamics marginal has unexpected shape {dynamics_marginal.shape}"
        )
    if position_marginal.shape[0] != posterior.shape[0]:
        raise ValueError(
            f"{label}: position marginal has unexpected shape {position_marginal.shape}"
        )
    return dynamics_marginal, position_marginal


def _active_neuron_count(spike_train: Any, label: str) -> int:
    spikes = np.asarray(spike_train)
    if spikes.ndim != 2:
        raise ValueError(f"{label}: expected spike train shape (T, neurons), got {spikes.shape}")
    if not np.all(np.isfinite(spikes)):
        raise ValueError(f"{label}: spike train contains non-finite values")
    return int(np.count_nonzero(np.any(spikes > 0, axis=0)))


def _time_bin_ms(session_payload: dict[str, Any]) -> float:
    meta = session_payload.get("meta", {})
    if isinstance(meta, dict) and "time_window" in meta:
        return float(meta["time_window"]) * 1000.0
    return DEFAULT_BIN_MS


def _event_score(
    category: str,
    session_id: str,
    session_payload: dict[str, Any],
    state_name: str,
    state_payload: dict[str, Any],
    state_local_index: int,
) -> EventScore | None:
    label = f"{session_id}/{state_name}/{state_local_index}"
    dynamics_marginal, position_marginal = _marginalize_posterior(
        state_payload["acausal_posteriors"][state_local_index],
        f"{label}/acausal_posterior",
    )

    duration_bins = int(dynamics_marginal.shape[0])
    if not (MIN_DURATION_BINS <= duration_bins <= MAX_DURATION_BINS):
        return None

    labels = posterior_to_bin_labels(
        dynamics_marginal,
        session_id,
        state_name,
        state_local_index,
    )
    class_label = CATEGORY_LABELS[category]
    class_occupancy = float(np.mean(labels == class_label))
    if class_occupancy < MIN_CLASS_OCCUPANCY:
        return None

    optim_results = np.asarray(state_payload["optim_results"])
    fitted_lambda = float(optim_results[state_local_index, 2])
    if category == "drift-diffusion" and not (
        MIN_DD_ABS_LAMBDA <= abs(fitted_lambda) <= MAX_DD_ABS_LAMBDA
    ):
        return None

    fitted_sigma = float(optim_results[state_local_index, 4])
    active_neurons = _active_neuron_count(
        state_payload["spike_trains"][state_local_index],
        f"{label}/spike_train",
    )
    mean_max_dynamics = float(np.mean(np.max(dynamics_marginal, axis=1)))
    mean_position_peak = float(np.mean(np.max(position_marginal, axis=1)))
    target_index = DYNAMICS_INDEX.get(class_label)
    mean_target_dynamics = (
        float(np.mean(dynamics_marginal[:, target_index]))
        if target_index is not None
        else float("nan")
    )

    return EventScore(
        category=category,
        session_id=session_id,
        session_ripple_index=_state_local_to_session_index(
            session_id,
            state_name,
            state_local_index,
        ),
        state_name=state_name,
        state_local_index=state_local_index,
        duration_bins=duration_bins,
        duration_ms=duration_bins * _time_bin_ms(session_payload),
        active_neurons=active_neurons,
        class_occupancy=class_occupancy,
        mean_target_dynamics=mean_target_dynamics,
        mean_max_dynamics=mean_max_dynamics,
        mean_position_peak=mean_position_peak,
        fitted_lambda=fitted_lambda,
        fitted_sigma=fitted_sigma,
    )


def _iter_candidates(aggregate: dict[str, Any], category: str) -> list[EventScore]:
    candidates: list[EventScore] = []
    for session_id in SESSION_CONFIG:
        if session_id not in aggregate:
            raise KeyError(f"Aggregate artifact is missing session {session_id}")
        session_payload = aggregate[session_id]
        if not isinstance(session_payload, dict):
            raise TypeError(
                f"{session_id}: expected session payload dict, "
                f"got {type(session_payload).__name__}"
            )

        for state_name in SELECTION_STATE_ORDER:
            if state_name not in session_payload:
                raise KeyError(f"{session_id}: missing brain state {state_name}")
            state_payload = session_payload[state_name]
            if not isinstance(state_payload, dict):
                raise TypeError(
                    f"{session_id}/{state_name}: expected state payload dict, "
                    f"got {type(state_payload).__name__}"
                )
            _validate_state_payload(session_id, state_name, state_payload)

            for state_local_index in range(len(state_payload["acausal_posteriors"])):
                score = _event_score(
                    category,
                    session_id,
                    session_payload,
                    state_name,
                    state_payload,
                    state_local_index,
                )
                if score is not None:
                    candidates.append(score)
    return candidates


def _target_rank_key(score: EventScore) -> tuple[float, float, float, int, int, str, int]:
    return (
        -score.class_occupancy,
        -score.mean_target_dynamics,
        -score.mean_position_peak,
        -score.active_neurons,
        abs(score.duration_bins - IDEAL_DURATION_BINS),
        score.session_id,
        score.session_ripple_index,
    )


def _unclassified_rank_key(score: EventScore) -> tuple[float, float, int, int, str, int]:
    return (
        -score.class_occupancy,
        score.mean_max_dynamics,
        -score.active_neurons,
        abs(score.duration_bins - IDEAL_DURATION_BINS),
        score.session_id,
        score.session_ripple_index,
    )


def _rank_candidates(category: str, candidates: list[EventScore]) -> list[EventScore]:
    key: Callable[[EventScore], tuple[Any, ...]]
    if category == "no class":
        key = _unclassified_rank_key
    else:
        key = _target_rank_key
    return sorted(candidates, key=key)


def _format_float(value: float, digits: int = 3) -> str:
    if np.isnan(value):
        return "n/a"
    return f"{value:.{digits}f}"


def _print_target_section(
    category: str,
    selected: list[EventScore],
    available_count: int,
) -> None:
    requested_count = CATEGORY_REQUESTS[category]
    print()
    print(f"{category} ({len(selected)} selected, {available_count} available, {requested_count} requested)")
    if available_count < requested_count:
        print(f"WARNING: requested {requested_count} {category} events, found {available_count}")
    print(
        "rank session_id session_ripple state state_local T duration_ms active "
        "class_occ mean_target_dyn mean_max_dyn mean_pos_peak lambda sigma"
    )
    for rank, score in enumerate(selected, start=1):
        print(
            f"{rank:>4d} {score.session_id:<12s} {score.session_ripple_index:>14d} "
            f"{score.state_name:<5s} {score.state_local_index:>11d} "
            f"{score.duration_bins:>2d} {score.duration_ms:>11.0f} "
            f"{score.active_neurons:>6d} "
            f"{_format_float(score.class_occupancy):>9s} "
            f"{_format_float(score.mean_target_dynamics):>15s} "
            f"{_format_float(score.mean_max_dynamics):>12s} "
            f"{_format_float(score.mean_position_peak):>13s} "
            f"{score.fitted_lambda:>8.3f} {score.fitted_sigma:>8.3f}"
        )


def _print_no_class_section(
    selected: list[EventScore],
    available_count: int,
) -> None:
    category = "no class"
    requested_count = CATEGORY_REQUESTS[category]
    print()
    print(f"{category} ({len(selected)} selected, {available_count} available, {requested_count} requested)")
    if available_count < requested_count:
        print(f"WARNING: requested {requested_count} {category} events, found {available_count}")
    print(
        "rank session_id session_ripple state state_local T duration_ms active "
        "unclass_occ mean_max_dyn mean_pos_peak lambda sigma"
    )
    for rank, score in enumerate(selected, start=1):
        print(
            f"{rank:>4d} {score.session_id:<12s} {score.session_ripple_index:>14d} "
            f"{score.state_name:<5s} {score.state_local_index:>11d} "
            f"{score.duration_bins:>2d} {score.duration_ms:>11.0f} "
            f"{score.active_neurons:>6d} "
            f"{_format_float(score.class_occupancy):>11s} "
            f"{_format_float(score.mean_max_dynamics):>12s} "
            f"{_format_float(score.mean_position_peak):>13s} "
            f"{score.fitted_lambda:>8.3f} {score.fitted_sigma:>8.3f}"
        )


def main() -> None:
    input_path = SCRIPT_DIR / "artifacts" / INPUT_FILENAME
    aggregate = _load_aggregate(input_path)

    print(f"Loaded {input_path}")
    print(f"Selection states: {', '.join(SELECTION_STATE_ORDER)}")
    print(
        f"Duration filter: {MIN_DURATION_BINS}-{MAX_DURATION_BINS} bins "
        f"({MIN_DURATION_BINS * DEFAULT_BIN_MS:.0f}-{MAX_DURATION_BINS * DEFAULT_BIN_MS:.0f} ms)"
    )
    print(
        f"Drift-diffusion lambda filter: {MIN_DD_ABS_LAMBDA:.0f} <= abs(lambda) "
        f"<= {MAX_DD_ABS_LAMBDA:.0f}"
    )

    total_selected = 0
    for category in CATEGORY_REQUESTS:
        ranked = _rank_candidates(category, _iter_candidates(aggregate, category))
        requested_count = CATEGORY_REQUESTS[category]
        selected = ranked[:requested_count]
        total_selected += len(selected)
        if category == "no class":
            _print_no_class_section(selected, len(ranked))
        else:
            _print_target_section(category, selected, len(ranked))

    print()
    print(f"Total selected rows: {total_selected}")


if __name__ == "__main__":
    main()
