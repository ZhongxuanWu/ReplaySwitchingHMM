#!/usr/bin/env python3
"""Decode SWR position posteriors from aggregate spike-train artifacts."""

from __future__ import annotations

import pickle
import sys
from pathlib import Path
from typing import Any, Iterable

import numpy as np


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from Process_agg_artifacts import SESSION_CONFIG, STATE_ORDER  # noqa: E402
from ssm.baseline import bayesian_decoding  # noqa: E402

try:  # noqa: E402
    from tqdm import tqdm
except ImportError:  # pragma: no cover - optional progress bar
    tqdm = None


INPUT_FILENAME = "hybrid_drift_diffusion_by_brain_state.pkl"
OUTPUT_FILENAME = "bayesian_position_posteriors_by_brain_state.pkl"
DECODER_EPSILON = 1e-10


def _load_pickle(path: Path) -> Any:
    with path.open("rb") as handle:
        return pickle.load(handle)


def _save_pickle(path: Path, payload: Any) -> None:
    with path.open("wb") as handle:
        pickle.dump(payload, handle, protocol=pickle.HIGHEST_PROTOCOL)


def _progress(iterable: Iterable[Any], **kwargs: Any) -> Iterable[Any]:
    if tqdm is None:
        return iterable
    return tqdm(iterable, **kwargs)


def _ordered_session_ids(aggregated: dict[str, Any]) -> list[str]:
    configured_session_ids = list(SESSION_CONFIG)
    extra_session_ids = sorted(set(aggregated) - set(configured_session_ids))
    return configured_session_ids + extra_session_ids


def _validate_place_fields(session_id: str, place_fields: np.ndarray) -> None:
    if place_fields.ndim != 2 or place_fields.size == 0:
        raise ValueError(
            f"{session_id}: place_fields must be a non-empty 2D array, "
            f"got shape {place_fields.shape}"
        )
    if not np.all(np.isfinite(place_fields)):
        raise ValueError(f"{session_id}: place_fields contains non-finite values")


def _validate_state_payload(
    session_id: str,
    state_name: str,
    state_payload: dict[str, Any],
    n_neurons: int,
) -> list[np.ndarray]:
    if "spike_trains" not in state_payload:
        raise KeyError(f"{session_id}/{state_name}: missing spike_trains")

    spike_trains = state_payload["spike_trains"]
    if not isinstance(spike_trains, list):
        raise TypeError(
            f"{session_id}/{state_name}: spike_trains must be a list, "
            f"got {type(spike_trains).__name__}"
        )

    validated_spikes: list[np.ndarray] = []
    for ripple_index, spike_train in enumerate(spike_trains):
        spike_array = np.asarray(spike_train)
        if spike_array.ndim != 2:
            raise ValueError(
                f"{session_id}/{state_name}/{ripple_index}: spike train must be 2D, "
                f"got shape {spike_array.shape}"
            )
        if spike_array.shape[1] != n_neurons:
            raise ValueError(
                f"{session_id}/{state_name}/{ripple_index}: spike train neuron count "
                f"{spike_array.shape[1]} does not match place_fields neuron count {n_neurons}"
            )
        if not np.all(np.isfinite(spike_array)):
            raise ValueError(
                f"{session_id}/{state_name}/{ripple_index}: spike train contains "
                "non-finite values"
            )
        validated_spikes.append(spike_array)
    return validated_spikes


def _decode_spike_train(
    spike_train: np.ndarray,
    place_fields: np.ndarray,
    position_window: float,
    time_window: float,
) -> tuple[np.ndarray, np.ndarray]:
    n_position_bins = place_fields.shape[0]
    position_bin_centers = np.arange(n_position_bins)
    posterior, decoded_positions = bayesian_decoding(
        n=spike_train.T,
        f_x=place_fields.T.copy(),
        dx=position_window,
        dt=time_window,
        pos_bin_centers=position_bin_centers,
        epsilon=DECODER_EPSILON,
    )
    return posterior, decoded_positions


def _decode_state(
    spike_trains: list[np.ndarray],
    place_fields: np.ndarray,
    position_window: float,
    time_window: float,
    session_id: str,
    state_name: str,
) -> dict[str, list[np.ndarray]]:
    position_posteriors: list[np.ndarray] = []
    decoded_positions: list[np.ndarray] = []
    iterator = _progress(
        enumerate(spike_trains),
        total=len(spike_trains),
        desc=f"{session_id}/{state_name}",
        leave=False,
    )
    for ripple_index, spike_train in iterator:
        posterior, decoded = _decode_spike_train(
            spike_train=spike_train,
            place_fields=place_fields,
            position_window=position_window,
            time_window=time_window,
        )
        if posterior.shape != (spike_train.shape[0], place_fields.shape[0]):
            raise ValueError(
                f"{session_id}/{state_name}/{ripple_index}: decoded posterior shape "
                f"{posterior.shape} does not match expected "
                f"{(spike_train.shape[0], place_fields.shape[0])}"
            )
        if decoded.shape != (spike_train.shape[0],):
            raise ValueError(
                f"{session_id}/{state_name}/{ripple_index}: decoded position shape "
                f"{decoded.shape} does not match expected {(spike_train.shape[0],)}"
            )
        position_posteriors.append(posterior)
        decoded_positions.append(decoded)

    return {
        "position_posteriors": position_posteriors,
        "decoded_positions": decoded_positions,
    }


def _decode_session(session_id: str, session_payload: dict[str, Any]) -> dict[str, Any]:
    if "meta" not in session_payload:
        raise KeyError(f"{session_id}: missing meta")

    meta = session_payload["meta"]
    place_fields = np.asarray(meta["place_fields"], dtype=float)
    time_window = float(meta["time_window"])
    position_window = float(meta["position_window"])
    _validate_place_fields(session_id, place_fields)

    n_position_bins, n_neurons = place_fields.shape
    decoded_session: dict[str, Any] = {
        "meta": {
            "time_window": time_window,
            "position_window": position_window,
            "position_bin_centers": np.arange(n_position_bins),
            "place_fields": place_fields,
            "decoder": "ssm.baseline.bayesian_decoding",
            "epsilon": DECODER_EPSILON,
        }
    }

    for state_name in STATE_ORDER:
        if state_name not in session_payload:
            raise KeyError(f"{session_id}: missing brain state {state_name}")
        state_payload = session_payload[state_name]
        if not isinstance(state_payload, dict):
            raise TypeError(
                f"{session_id}/{state_name}: state payload must be a dict, "
                f"got {type(state_payload).__name__}"
            )
        spike_trains = _validate_state_payload(
            session_id=session_id,
            state_name=state_name,
            state_payload=state_payload,
            n_neurons=n_neurons,
        )
        decoded_session[state_name] = _decode_state(
            spike_trains=spike_trains,
            place_fields=place_fields,
            position_window=position_window,
            time_window=time_window,
            session_id=session_id,
            state_name=state_name,
        )

    return decoded_session


def build_bayes_decode_artifact(aggregated: dict[str, Any]) -> dict[str, Any]:
    decoded_by_session: dict[str, Any] = {}
    for session_id in _ordered_session_ids(aggregated):
        if session_id not in aggregated:
            raise KeyError(f"Missing session in aggregate artifact: {session_id}")
        session_payload = aggregated[session_id]
        if not isinstance(session_payload, dict):
            raise TypeError(
                f"{session_id}: session payload must be a dict, "
                f"got {type(session_payload).__name__}"
            )
        decoded_by_session[session_id] = _decode_session(session_id, session_payload)
        state_counts = {
            state_name: len(decoded_by_session[session_id][state_name]["position_posteriors"])
            for state_name in STATE_ORDER
        }
        print(
            f"{session_id}: pre={state_counts['pre']} "
            f"awake={state_counts['awake']} post={state_counts['post']}"
        )
    return decoded_by_session


def main() -> None:
    artifact_dir = SCRIPT_DIR / "artifacts"
    input_path = artifact_dir / INPUT_FILENAME
    output_path = artifact_dir / OUTPUT_FILENAME

    aggregated = _load_pickle(input_path)
    if not isinstance(aggregated, dict):
        raise TypeError(
            f"{input_path}: expected top-level dict, got {type(aggregated).__name__}"
        )

    decoded_by_session = build_bayes_decode_artifact(aggregated)
    artifact_dir.mkdir(parents=True, exist_ok=True)
    _save_pickle(output_path, decoded_by_session)
    print(f"Saved Bayesian position posteriors to {output_path}")


if __name__ == "__main__":
    main()
