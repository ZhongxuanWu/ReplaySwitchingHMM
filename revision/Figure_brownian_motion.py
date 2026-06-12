#!/usr/bin/env python3
"""Build Brownian-motion artifacts and state-specific Stella2019 figures."""

from __future__ import annotations

import argparse
import os
import pickle
import sys
from pathlib import Path
from typing import Any, Iterable, Sequence

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib as mpl

mpl.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import linregress

from Process_agg_artifacts import SESSION_CONFIG, STATE_ORDER
from ssm.continuous_transition import make_driftdiffusion_transition
from ssm.optimization import perform_inference


AGGREGATE_FILENAME = "hybrid_drift_diffusion_by_brain_state.pkl"
LEGACY_TRAJECTORY_FILENAME = "pos_session_allSWRs.pkl"
ARTIFACTS_DIRNAME = "artifacts"
OUTPUT_DIRNAME = "brownian_motion"
OUTPUT_FILENAME = "all_ripples_dx_by_dt_by_brain_state.pkl"
DT_VALUES = np.arange(1, 11, dtype=np.int64)
TIME_WINDOW_S = 0.01
POSITION_BIN_SIZE_M = 0.02
POSITION_BIN_SIZE_CM = POSITION_BIN_SIZE_M * 100.0
DX_DEFINITION = "|argmax(position_marginal)[t+dt] - argmax(position_marginal)[t]|"
DIFFUSION_MODEL_TYPE = "diffusion"
DIFFUSION_OPTIM_PARAMS = (0.98, 0.0, 0.0, 50.0)
SIMULATION_STATE_NAME = "simulation"
SIMULATION_TRAJECTORY_FILENAME = "sim_diffusion.pkl"
SIMULATION_ARTIFACT_FILENAME = "simulated_diffusion_dx_by_dt.pkl"
SIMULATION_SESSION_COUNT = 20
SIMULATION_TRAJECTORIES_PER_SESSION = 50
SIMULATION_INIT_STATE = 60
SIMULATION_N_STEPS = 30
SIMULATION_POSITION_BIN_COUNT = 120
SIMULATION_TRANSITION_LAMBDA = 0.0
SIMULATION_TRANSITION_SIGMA = 45.0
SIMULATION_RNG_SEED = 2025

REPLAY_COLOR = "#8080FF"
SIMULATION_COLOR = "gray"
FIGURE_OUTPUT_FORMATS = ("png", "svg")
SESSION_MIN_RIPPLES = 10
SESSION_FIGURE_CONFIGS = (
    ("stella2019_session_driftdiffusion", "dd"),
    ("stella2019_session_allSWRs", "all"),
    ("stella2019_session_stationary", "stationary"),
    ("stella2019_session_uniform", "uniform"),
)
SPEED_GROUPS_M_PER_S = (
    (0.0, 2.0),
    (2.0, 4.0),
    (4.0, 6.0),
    (6.0, 8.0),
    (8.0, 10.0),
)
SPEED_GROUP_COLORS = (
    "#DCEAF7",
    "#A8D0E6",
    "#6BAED6",
    "#3182BD",
    "#08519C",
)

EXPECTED_SESSION_QUALIFYING_COUNTS = {
    "all": {"pre": 8, "awake": 9, "post": 8},
    "dd": {"pre": 8, "awake": 9, "post": 8},
    "stationary": {"pre": 8, "awake": 6, "post": 8},
    "uniform": {"pre": 8, "awake": 0, "post": 8},
}
EXPECTED_SPEED_GROUP_COUNTS = {
    "pre": {"total_dd": 462, "grouped": (138, 151, 57, 36, 22), "omitted_gt10": 58},
    "awake": {"total_dd": 630, "grouped": (210, 132, 93, 67, 53), "omitted_gt10": 75},
    "post": {"total_dd": 2231, "grouped": (876, 541, 306, 190, 116), "omitted_gt10": 202},
}
EXPECTED_OUTPUT_FILE_COUNTS = {"pre": 10, "awake": 8, "post": 10}


def _script_dir() -> Path:
    return Path(__file__).resolve().parent


def _load_pickle(path: Path) -> Any:
    with path.open("rb") as handle:
        return pickle.load(handle)


def _load_aggregate_payload(path: Path) -> dict[str, Any]:
    loaded = _load_pickle(path)
    if not isinstance(loaded, dict):
        raise TypeError(f"{path}: expected dict, got {type(loaded).__name__}")

    payload = loaded.get("payload", loaded)
    if not isinstance(payload, dict):
        raise TypeError(f"{path}: expected payload dict, got {type(payload).__name__}")

    missing_sessions = [session_id for session_id in SESSION_CONFIG if session_id not in payload]
    if missing_sessions:
        raise KeyError(f"{path}: missing sessions {missing_sessions}")

    return payload


def _validate_source_aggregate(aggregate: dict[str, Any]) -> None:
    for session_id in SESSION_CONFIG:
        session_payload = aggregate[session_id]
        if not isinstance(session_payload, dict):
            raise TypeError(
                f"{session_id}: expected session payload dict, got {type(session_payload).__name__}"
            )
        if "meta" not in session_payload:
            raise KeyError(f"{session_id}: missing session meta")

        session_meta = session_payload["meta"]
        time_window = float(session_meta["time_window"])
        position_window = float(session_meta["position_window"])
        if not np.isclose(time_window, TIME_WINDOW_S):
            raise ValueError(
                f"{session_id}: expected time_window {TIME_WINDOW_S}, got {time_window}"
            )
        if not np.isclose(position_window, POSITION_BIN_SIZE_M):
            raise ValueError(
                f"{session_id}: expected position_window {POSITION_BIN_SIZE_M}, got {position_window}"
            )

        missing_states = [state_name for state_name in STATE_ORDER if state_name not in session_payload]
        if missing_states:
            raise KeyError(f"{session_id}: missing states {missing_states}")

        for state_name in STATE_ORDER:
            state_payload = session_payload[state_name]
            if not isinstance(state_payload, dict):
                raise TypeError(
                    f"{session_id}/{state_name}: expected dict, got {type(state_payload).__name__}"
                )
            if "acausal_posteriors" not in state_payload:
                raise KeyError(f"{session_id}/{state_name}: missing acausal_posteriors")


def _position_marginal(acausal_posterior: np.ndarray) -> np.ndarray:
    marginal = np.sum(np.asarray(acausal_posterior), axis=1)
    posterior = np.asarray(marginal).squeeze()
    if posterior.ndim == 1:
        posterior = posterior[np.newaxis, :]
    if posterior.ndim != 2:
        raise ValueError(
            "Expected position marginal with shape (T, n_position_bins), "
            f"got shape {posterior.shape}"
        )
    return posterior


def _trajectory_from_posterior(acausal_posterior: np.ndarray) -> np.ndarray:
    posterior = _position_marginal(acausal_posterior)
    trajectory = np.argmax(posterior, axis=1).astype(np.int64, copy=False)
    if trajectory.ndim != 1:
        raise ValueError(f"Expected 1D trajectory, got shape {trajectory.shape}")
    return trajectory


def _load_diffusion_session_inputs(project_root: Path, session_id: str) -> dict[str, Any]:
    diffusion_path = (
        project_root
        / "results0505"
        / session_id
        / "dynamics_models"
        / DIFFUSION_MODEL_TYPE
        / "optim_results.npz"
    )
    with np.load(diffusion_path, allow_pickle=True) as loaded:
        return {
            "place_fields": loaded["place_fields"],
            "ripple_spike_trains": loaded["ripple_spike_trains"],
            "time_window": float(loaded["time_window"]),
            "position_window": float(loaded["position_window"]),
        }


def _iter_state_global_indices(session_id: str, state_name: str) -> list[int]:
    indices: list[int] = []
    for start, end in SESSION_CONFIG[session_id]["ranges"][state_name]:
        indices.extend(range(start, end))
    return indices


def _trajectory_from_diffusion_inference(
    place_fields: np.ndarray,
    ripple_spike_train: np.ndarray,
    time_window: float,
) -> np.ndarray:
    _, _, acausal_posterior, _ = perform_inference(
        DIFFUSION_OPTIM_PARAMS,
        place_fields,
        ripple_spike_train,
        time_window,
        DIFFUSION_MODEL_TYPE,
    )
    return _trajectory_from_posterior(acausal_posterior)


def _dx_for_dt(trajectory: np.ndarray, dt: int) -> np.ndarray:
    max_dt = int(trajectory.shape[0]) - 3
    if dt > max_dt:
        return np.empty(0, dtype=np.int64)
    dx = np.abs(trajectory[dt:] - trajectory[:-dt])
    return dx.astype(np.int64, copy=False)


def _as_trajectory_array(trajectory: np.ndarray) -> np.ndarray:
    trajectory_arr = np.asarray(trajectory, dtype=np.int64)
    if trajectory_arr.ndim != 1:
        raise ValueError(f"Expected 1D trajectory, got shape {trajectory_arr.shape}")
    return trajectory_arr


def _build_dx_artifact_from_nested_trajectories(
    trajectories_by_session: dict[str, dict[str, list[np.ndarray]]],
    source_artifact: str,
    extra_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    payload: dict[str, dict[str, Any]] = {}

    for session_id, session_payload in trajectories_by_session.items():
        payload[session_id] = {}
        for state_name, trajectories in session_payload.items():
            normalized_trajectories = [_as_trajectory_array(trajectory) for trajectory in trajectories]
            trajectory_lengths = np.asarray(
                [trajectory.shape[0] for trajectory in normalized_trajectories],
                dtype=np.int64,
            )
            delta_x_by_dt = {
                int(dt): [_dx_for_dt(trajectory, int(dt)) for trajectory in normalized_trajectories]
                for dt in DT_VALUES
            }
            payload[session_id][state_name] = {
                "trajectory_lengths": trajectory_lengths,
                "delta_x_by_dt": delta_x_by_dt,
            }

    meta: dict[str, Any] = {
        "dt_values": DT_VALUES.copy(),
        "time_window_s": TIME_WINDOW_S,
        "position_bin_size_m": POSITION_BIN_SIZE_M,
        "dx_unit": "position_bin",
        "dt_unit": "time_bin",
        "dx_definition": DX_DEFINITION,
        "source_artifact": source_artifact,
    }
    if extra_meta:
        meta.update(extra_meta)

    return {"meta": meta, "payload": payload}


def _validate_dx_artifact_against_counts(
    artifact: dict[str, Any],
    expected_counts: dict[str, dict[str, int]],
    expected_source_artifact: str,
) -> None:
    if set(artifact) != {"meta", "payload"}:
        raise ValueError(f"Unexpected top-level keys: {sorted(artifact)}")

    meta = artifact["meta"]
    payload = artifact["payload"]
    if not np.array_equal(meta["dt_values"], DT_VALUES):
        raise ValueError("Saved dt_values do not match expected 1..10 range")
    if float(meta["time_window_s"]) != TIME_WINDOW_S:
        raise ValueError("Saved time_window_s does not match expected value")
    if float(meta["position_bin_size_m"]) != POSITION_BIN_SIZE_M:
        raise ValueError("Saved position_bin_size_m does not match expected value")
    if meta["dx_unit"] != "position_bin":
        raise ValueError("Saved dx_unit does not match expected value")
    if meta["dt_unit"] != "time_bin":
        raise ValueError("Saved dt_unit does not match expected value")
    if meta["dx_definition"] != DX_DEFINITION:
        raise ValueError("Saved dx_definition does not match expected value")
    if meta["source_artifact"] != expected_source_artifact:
        raise ValueError("Saved source_artifact does not match expected value")

    expected_dt_keys = {int(dt) for dt in DT_VALUES}
    if set(payload) != set(expected_counts):
        raise ValueError("Saved payload session coverage does not match expected counts")

    for session_id, expected_states in expected_counts.items():
        session_payload = payload[session_id]
        if set(session_payload) != set(expected_states):
            raise ValueError(
                f"{session_id}: state coverage mismatch, got {sorted(session_payload)}"
            )

        for state_name, n_ripples in expected_states.items():
            state_payload = session_payload[state_name]
            trajectory_lengths = state_payload["trajectory_lengths"]
            if not isinstance(trajectory_lengths, np.ndarray):
                raise TypeError(
                    f"{session_id}/{state_name}: trajectory_lengths must be a numpy array"
                )
            if trajectory_lengths.dtype != np.int64:
                raise TypeError(
                    f"{session_id}/{state_name}: trajectory_lengths dtype must be int64, "
                    f"got {trajectory_lengths.dtype}"
                )
            if trajectory_lengths.ndim != 1 or trajectory_lengths.size != n_ripples:
                raise ValueError(
                    f"{session_id}/{state_name}: trajectory_lengths shape mismatch, "
                    f"got {trajectory_lengths.shape}, expected ({n_ripples},)"
                )

            delta_x_by_dt = state_payload["delta_x_by_dt"]
            if set(delta_x_by_dt) != expected_dt_keys:
                raise ValueError(
                    f"{session_id}/{state_name}: unexpected dt keys {sorted(delta_x_by_dt)}"
                )

            for dt in DT_VALUES:
                dx_list = delta_x_by_dt[int(dt)]
                if len(dx_list) != n_ripples:
                    raise ValueError(
                        f"{session_id}/{state_name}/dt={int(dt)}: expected {n_ripples} ripples, "
                        f"got {len(dx_list)}"
                    )
                for ripple_index, dx in enumerate(dx_list):
                    if not isinstance(dx, np.ndarray):
                        raise TypeError(
                            f"{session_id}/{state_name}/dt={int(dt)}/ripple={ripple_index}: "
                            f"expected numpy array, got {type(dx).__name__}"
                        )
                    if dx.dtype != np.int64:
                        raise TypeError(
                            f"{session_id}/{state_name}/dt={int(dt)}/ripple={ripple_index}: "
                            f"expected int64, got {dx.dtype}"
                        )
                    if dx.ndim != 1:
                        raise ValueError(
                            f"{session_id}/{state_name}/dt={int(dt)}/ripple={ripple_index}: "
                            f"expected 1D array, got shape {dx.shape}"
                        )
                    if np.any(dx < 0):
                        raise ValueError(
                            f"{session_id}/{state_name}/dt={int(dt)}/ripple={ripple_index}: "
                            "found negative displacement"
                        )

                    trajectory_length = int(trajectory_lengths[ripple_index])
                    expected_length = (
                        trajectory_length - int(dt) if int(dt) <= trajectory_length - 3 else 0
                    )
                    if dx.shape[0] != expected_length:
                        raise ValueError(
                            f"{session_id}/{state_name}/dt={int(dt)}/ripple={ripple_index}: "
                            f"expected length {expected_length}, got {dx.shape[0]}"
                        )


def _build_state_artifact(
    session_id: str,
    state_name: str,
    source_count: int,
    place_fields: np.ndarray,
    ripple_spike_trains: np.ndarray,
    time_window: float,
) -> tuple[dict[str, Any], list[np.ndarray]]:
    global_indices = _iter_state_global_indices(session_id, state_name)
    if len(global_indices) != source_count:
        raise ValueError(
            f"{session_id}/{state_name}: state range count {len(global_indices)} "
            f"does not match aggregate count {source_count}"
        )

    trajectory_lengths = np.empty(source_count, dtype=np.int64)
    delta_x_by_dt: dict[int, list[np.ndarray]] = {int(dt): [] for dt in DT_VALUES}
    trajectories: list[np.ndarray] = []

    for ripple_index, global_index in enumerate(global_indices):
        trajectory = _trajectory_from_diffusion_inference(
            place_fields,
            ripple_spike_trains[global_index],
            time_window,
        )
        trajectories.append(trajectory)
        trajectory_lengths[ripple_index] = int(trajectory.shape[0])

        for dt in DT_VALUES:
            delta_x_by_dt[int(dt)].append(_dx_for_dt(trajectory, int(dt)))

    return {
        "trajectory_lengths": trajectory_lengths,
        "delta_x_by_dt": delta_x_by_dt,
    }, trajectories


def build_raw_delta_x_artifact(
    project_root: Path,
    aggregate: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, dict[str, list[np.ndarray]]]]:
    payload: dict[str, dict[str, Any]] = {}
    trajectories_by_session: dict[str, dict[str, list[np.ndarray]]] = {}

    for session_id in SESSION_CONFIG:
        diffusion_inputs = _load_diffusion_session_inputs(project_root, session_id)
        if not np.isclose(diffusion_inputs["time_window"], TIME_WINDOW_S):
            raise ValueError(
                f"{session_id}: diffusion time_window {diffusion_inputs['time_window']} "
                f"does not match expected {TIME_WINDOW_S}"
            )
        if not np.isclose(diffusion_inputs["position_window"], POSITION_BIN_SIZE_M):
            raise ValueError(
                f"{session_id}: diffusion position_window {diffusion_inputs['position_window']} "
                f"does not match expected {POSITION_BIN_SIZE_M}"
            )

        total_source_count = sum(
            len(aggregate[session_id][state_name]["acausal_posteriors"])
            for state_name in STATE_ORDER
        )
        if len(diffusion_inputs["ripple_spike_trains"]) != total_source_count:
            raise ValueError(
                f"{session_id}: diffusion ripple count {len(diffusion_inputs['ripple_spike_trains'])} "
                f"does not match aggregate count {total_source_count}"
            )

        payload[session_id] = {}
        trajectories_by_session[session_id] = {}
        for state_name in STATE_ORDER:
            state_artifact, trajectories = _build_state_artifact(
                session_id,
                state_name,
                len(aggregate[session_id][state_name]["acausal_posteriors"]),
                diffusion_inputs["place_fields"],
                diffusion_inputs["ripple_spike_trains"],
                diffusion_inputs["time_window"],
            )
            payload[session_id][state_name] = state_artifact
            trajectories_by_session[session_id][state_name] = trajectories

    artifact = _build_dx_artifact_from_nested_trajectories(
        trajectories_by_session,
        source_artifact="submission-plos/artifacts/hybrid_drift_diffusion_by_brain_state.pkl",
        extra_meta={
            "trajectory_source": "results0505/<session_id>/dynamics_models/diffusion/optim_results.npz",
        },
    )
    return artifact, trajectories_by_session


def _validate_artifact_contract(artifact: dict[str, Any], aggregate: dict[str, Any]) -> None:
    expected_counts = {
        session_id: {
            state_name: len(aggregate[session_id][state_name]["acausal_posteriors"])
            for state_name in STATE_ORDER
        }
        for session_id in SESSION_CONFIG
    }
    _validate_dx_artifact_against_counts(
        artifact,
        expected_counts,
        expected_source_artifact="submission-plos/artifacts/hybrid_drift_diffusion_by_brain_state.pkl",
    )


def _load_legacy_trajectories(path: Path) -> list[list[np.ndarray]]:
    legacy = _load_pickle(path)
    if not isinstance(legacy, list):
        raise TypeError(f"{path}: expected list, got {type(legacy).__name__}")
    if len(legacy) != len(SESSION_CONFIG):
        raise ValueError(
            f"{path}: expected {len(SESSION_CONFIG)} sessions, got {len(legacy)}"
        )
    return legacy


def _awake_post_global_indices(session_id: str) -> list[int]:
    global_indices = _iter_state_global_indices(session_id, "awake") + _iter_state_global_indices(
        session_id,
        "post",
    )
    return sorted(global_indices)


def _trajectory_map_by_global_index(
    trajectories_by_session: dict[str, dict[str, list[np.ndarray]]],
    session_id: str,
) -> dict[int, np.ndarray]:
    trajectory_map: dict[int, np.ndarray] = {}
    for state_name in STATE_ORDER:
        global_indices = _iter_state_global_indices(session_id, state_name)
        trajectories = trajectories_by_session[session_id][state_name]
        if len(global_indices) != len(trajectories):
            raise ValueError(
                f"{session_id}/{state_name}: global-index mapping length mismatch"
            )
        for global_index, trajectory in zip(global_indices, trajectories):
            trajectory_map[global_index] = trajectory
    return trajectory_map


def _validate_trajectories_against_legacy(
    trajectories_by_session: dict[str, dict[str, list[np.ndarray]]],
    legacy_trajectories: list[list[np.ndarray]],
) -> None:
    for session_index, session_id in enumerate(SESSION_CONFIG):
        trajectory_map = _trajectory_map_by_global_index(trajectories_by_session, session_id)
        reconstructed = [
            trajectory_map[global_index]
            for global_index in _awake_post_global_indices(session_id)
        ]
        legacy_session = legacy_trajectories[session_index]
        if len(reconstructed) != len(legacy_session):
            raise ValueError(
                f"{session_id}: expected {len(legacy_session)} legacy trajectories, "
                f"got {len(reconstructed)}"
            )

        for ripple_index, (new_traj, legacy_traj) in enumerate(zip(reconstructed, legacy_session)):
            legacy_arr = np.asarray(legacy_traj, dtype=np.int64)
            if not np.array_equal(new_traj, legacy_arr):
                raise ValueError(
                    f"{session_id}: trajectory mismatch at awake+post ripple {ripple_index}"
                )


def _validate_dx_against_legacy(
    trajectories_by_session: dict[str, dict[str, list[np.ndarray]]],
    legacy_trajectories: list[list[np.ndarray]],
) -> None:
    for session_index, session_id in enumerate(SESSION_CONFIG):
        trajectory_map = _trajectory_map_by_global_index(trajectories_by_session, session_id)
        global_indices = _awake_post_global_indices(session_id)
        legacy_session = legacy_trajectories[session_index]

        for dt in DT_VALUES:
            legacy_dx = [_dx_for_dt(np.asarray(traj, dtype=np.int64), int(dt)) for traj in legacy_session]
            new_dx = [_dx_for_dt(trajectory_map[global_index], int(dt)) for global_index in global_indices]
            if len(new_dx) != len(legacy_dx):
                raise ValueError(
                    f"{session_id}/dt={int(dt)}: expected {len(legacy_dx)} legacy dx arrays, "
                    f"got {len(new_dx)}"
                )
            for ripple_index, (new_arr, legacy_arr) in enumerate(zip(new_dx, legacy_dx)):
                if not np.array_equal(new_arr, legacy_arr):
                    raise ValueError(
                        f"{session_id}/dt={int(dt)}: dx mismatch at awake+post ripple {ripple_index}"
                    )


def _simulation_session_id(session_index: int) -> str:
    return f"simulation_{session_index:02d}"


def _simulate_brownian_motion_sessions() -> list[list[np.ndarray]]:
    transition = make_driftdiffusion_transition(
        n_position_bins=SIMULATION_POSITION_BIN_COUNT,
        lamb=SIMULATION_TRANSITION_LAMBDA,
        sig=SIMULATION_TRANSITION_SIGMA,
        dt=TIME_WINDOW_S,
    )
    n_states = int(transition.shape[0])
    rng = np.random.default_rng(SIMULATION_RNG_SEED)

    simulated_sessions: list[list[np.ndarray]] = []
    for _session_index in range(SIMULATION_SESSION_COUNT):
        session_trajectories: list[np.ndarray] = []
        for _trajectory_index in range(SIMULATION_TRAJECTORIES_PER_SESSION):
            trajectory = np.empty(SIMULATION_N_STEPS, dtype=np.int64)
            current_state = SIMULATION_INIT_STATE
            trajectory[0] = current_state
            for step_index in range(1, SIMULATION_N_STEPS):
                transition_row = np.asarray(transition[current_state, :], dtype=float).copy()
                transition_row /= transition_row.sum()
                current_state = int(rng.choice(n_states, p=transition_row))
                trajectory[step_index] = current_state
            session_trajectories.append(trajectory)
        simulated_sessions.append(session_trajectories)

    return simulated_sessions


def _validate_simulated_sessions(simulated_sessions: list[list[np.ndarray]]) -> None:
    if len(simulated_sessions) != SIMULATION_SESSION_COUNT:
        raise ValueError(
            f"Expected {SIMULATION_SESSION_COUNT} simulated sessions, got {len(simulated_sessions)}"
        )

    for session_index, session_trajectories in enumerate(simulated_sessions):
        if len(session_trajectories) != SIMULATION_TRAJECTORIES_PER_SESSION:
            raise ValueError(
                f"simulation session {session_index}: expected "
                f"{SIMULATION_TRAJECTORIES_PER_SESSION} trajectories, got {len(session_trajectories)}"
            )

        for trajectory_index, trajectory in enumerate(session_trajectories):
            trajectory_arr = _as_trajectory_array(trajectory)
            if trajectory_arr.shape[0] != SIMULATION_N_STEPS:
                raise ValueError(
                    f"simulation session {session_index} trajectory {trajectory_index}: "
                    f"expected length {SIMULATION_N_STEPS}, got {trajectory_arr.shape[0]}"
                )
            if int(trajectory_arr[0]) != SIMULATION_INIT_STATE:
                raise ValueError(
                    f"simulation session {session_index} trajectory {trajectory_index}: "
                    f"expected initial state {SIMULATION_INIT_STATE}, got {int(trajectory_arr[0])}"
                )
            if np.any(trajectory_arr < 0) or np.any(trajectory_arr >= SIMULATION_POSITION_BIN_COUNT):
                raise ValueError(
                    f"simulation session {session_index} trajectory {trajectory_index}: "
                    "states out of valid position-bin range"
                )


def _simulated_sessions_to_nested_trajectories(
    simulated_sessions: list[list[np.ndarray]],
) -> dict[str, dict[str, list[np.ndarray]]]:
    trajectories_by_session: dict[str, dict[str, list[np.ndarray]]] = {}
    for session_index, session_trajectories in enumerate(simulated_sessions):
        trajectories_by_session[_simulation_session_id(session_index)] = {
            SIMULATION_STATE_NAME: [_as_trajectory_array(trajectory) for trajectory in session_trajectories]
        }
    return trajectories_by_session


def build_simulated_delta_x_artifact(
    simulated_sessions: list[list[np.ndarray]],
) -> tuple[dict[str, Any], dict[str, dict[str, list[np.ndarray]]]]:
    trajectories_by_session = _simulated_sessions_to_nested_trajectories(simulated_sessions)
    artifact = _build_dx_artifact_from_nested_trajectories(
        trajectories_by_session,
        source_artifact=f"submission-plos/{OUTPUT_DIRNAME}/{SIMULATION_TRAJECTORY_FILENAME}",
        extra_meta={
            "trajectory_source": "reproduced from submission/Figure6.py Brownian-motion simulation block",
            "simulation_state_name": SIMULATION_STATE_NAME,
            "simulation_seed": SIMULATION_RNG_SEED,
            "n_simulated_sessions": SIMULATION_SESSION_COUNT,
            "n_trajectories_per_session": SIMULATION_TRAJECTORIES_PER_SESSION,
            "n_steps": SIMULATION_N_STEPS,
            "init_state": SIMULATION_INIT_STATE,
            "n_position_bins": SIMULATION_POSITION_BIN_COUNT,
            "transition_lambda": SIMULATION_TRANSITION_LAMBDA,
            "transition_sigma": SIMULATION_TRANSITION_SIGMA,
        },
    )
    return artifact, trajectories_by_session


def _validate_simulated_artifact_contract(
    artifact: dict[str, Any],
    simulated_sessions: list[list[np.ndarray]],
) -> None:
    expected_counts = {
        _simulation_session_id(session_index): {SIMULATION_STATE_NAME: len(session_trajectories)}
        for session_index, session_trajectories in enumerate(simulated_sessions)
    }
    _validate_dx_artifact_against_counts(
        artifact,
        expected_counts,
        expected_source_artifact=f"submission-plos/{OUTPUT_DIRNAME}/{SIMULATION_TRAJECTORY_FILENAME}",
    )


def _save_simulated_sessions(simulated_sessions: list[list[np.ndarray]], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("wb") as handle:
        pickle.dump(simulated_sessions, handle, protocol=pickle.HIGHEST_PROTOCOL)


def _print_simulation_summary(
    artifact: dict[str, Any],
    trajectories_path: Path,
    artifact_path: Path,
) -> None:
    payload = artifact["payload"]
    eligible_counts = {int(dt): 0 for dt in DT_VALUES}

    for session_index in range(SIMULATION_SESSION_COUNT):
        session_id = _simulation_session_id(session_index)
        count = int(payload[session_id][SIMULATION_STATE_NAME]["trajectory_lengths"].size)
        print(f"{session_id}: trajectories={count}")
        for dt in DT_VALUES:
            eligible_counts[int(dt)] += sum(
                int(dx.shape[0] > 0)
                for dx in payload[session_id][SIMULATION_STATE_NAME]["delta_x_by_dt"][int(dt)]
            )

    print(
        "Totals: "
        f"sessions={SIMULATION_SESSION_COUNT} trajectories="
        f"{SIMULATION_SESSION_COUNT * SIMULATION_TRAJECTORIES_PER_SESSION}"
    )
    print(
        "Eligible trajectories by dt: "
        + ", ".join(f"{int(dt)}={eligible_counts[int(dt)]}" for dt in DT_VALUES)
    )
    print(f"Saved simulated trajectories to {trajectories_path}")
    print(f"Saved simulated Δx artifact to {artifact_path}")


def _save_artifact(artifact: dict[str, Any], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("wb") as handle:
        pickle.dump(artifact, handle, protocol=pickle.HIGHEST_PROTOCOL)


def _print_summary(artifact: dict[str, Any], output_path: Path) -> None:
    payload = artifact["payload"]
    state_counts = {state_name: 0 for state_name in STATE_ORDER}
    eligible_counts = {int(dt): 0 for dt in DT_VALUES}

    for session_id in SESSION_CONFIG:
        counts = {
            state_name: int(payload[session_id][state_name]["trajectory_lengths"].size)
            for state_name in STATE_ORDER
        }
        print(
            f"{session_id}: pre={counts['pre']} awake={counts['awake']} post={counts['post']}"
        )
        for state_name, count in counts.items():
            state_counts[state_name] += count

        for dt in DT_VALUES:
            eligible_counts[int(dt)] += sum(
                int(dx.shape[0] > 0)
                for state_name in STATE_ORDER
                for dx in payload[session_id][state_name]["delta_x_by_dt"][int(dt)]
            )

    print(
        "Totals: "
        f"pre={state_counts['pre']} awake={state_counts['awake']} post={state_counts['post']}"
    )
    print(
        "Eligible ripples by dt: "
        + ", ".join(f"{int(dt)}={eligible_counts[int(dt)]}" for dt in DT_VALUES)
    )
    print(f"Saved raw Δx artifact to {output_path}")


def _validate_loaded_dx_artifact(
    artifact: dict[str, Any],
    expected_sessions: Sequence[str],
    expected_states: Sequence[str],
    expected_source_artifact: str,
) -> None:
    if not isinstance(artifact, dict):
        raise TypeError(f"Expected dict artifact, got {type(artifact).__name__}")
    if set(artifact) != {"meta", "payload"}:
        raise ValueError(f"Unexpected artifact keys: {sorted(artifact)}")

    payload = artifact["payload"]
    if not isinstance(payload, dict):
        raise TypeError("Artifact payload must be a dict")
    if set(payload) != set(expected_sessions):
        raise ValueError(
            f"Unexpected session coverage in artifact: {sorted(payload)}"
        )

    expected_counts: dict[str, dict[str, int]] = {}
    for session_id in expected_sessions:
        session_payload = payload[session_id]
        if not isinstance(session_payload, dict):
            raise TypeError(
                f"{session_id}: expected dict session payload, got {type(session_payload).__name__}"
            )
        if set(session_payload) != set(expected_states):
            raise ValueError(
                f"{session_id}: unexpected states {sorted(session_payload)}"
            )
        expected_counts[session_id] = {}
        for state_name in expected_states:
            trajectory_lengths = session_payload[state_name]["trajectory_lengths"]
            expected_counts[session_id][state_name] = int(np.asarray(trajectory_lengths).size)

    _validate_dx_artifact_against_counts(
        artifact,
        expected_counts,
        expected_source_artifact=expected_source_artifact,
    )


def _load_replay_state_aggregate(script_dir: Path) -> dict[str, Any]:
    aggregate_path = script_dir / ARTIFACTS_DIRNAME / AGGREGATE_FILENAME
    aggregate = _load_aggregate_payload(aggregate_path)
    _validate_source_aggregate(aggregate)
    return aggregate


def _load_subset_indices_artifact(
    path: Path,
    replay_dx_payload: dict[str, dict[str, Any]],
) -> dict[str, dict[str, np.ndarray]]:
    loaded = _load_pickle(path)
    if not isinstance(loaded, dict):
        raise TypeError(f"{path}: expected dict, got {type(loaded).__name__}")
    if set(loaded) != set(SESSION_CONFIG):
        raise ValueError(f"{path}: unexpected session coverage {sorted(loaded)}")

    normalized: dict[str, dict[str, np.ndarray]] = {}
    for session_id in SESSION_CONFIG:
        session_payload = loaded[session_id]
        if not isinstance(session_payload, dict):
            raise TypeError(
                f"{path}: {session_id} payload must be a dict, got {type(session_payload).__name__}"
            )
        if set(session_payload) != set(STATE_ORDER):
            raise ValueError(
                f"{path}: {session_id} states mismatch, got {sorted(session_payload)}"
            )
        normalized[session_id] = {}
        for state_name in STATE_ORDER:
            indices = np.asarray(session_payload[state_name], dtype=np.int64)
            if indices.ndim != 1:
                raise ValueError(
                    f"{path}: {session_id}/{state_name} expected 1D indices, got {indices.shape}"
                )
            if np.any(indices < 0):
                raise ValueError(f"{path}: {session_id}/{state_name} contains negative indices")
            if indices.size != np.unique(indices).size:
                raise ValueError(f"{path}: {session_id}/{state_name} contains duplicate indices")
            state_count = int(replay_dx_payload[session_id][state_name]["trajectory_lengths"].size)
            if np.any(indices >= state_count):
                raise ValueError(
                    f"{path}: {session_id}/{state_name} contains index >= {state_count}"
                )
            normalized[session_id][state_name] = indices.copy()
    return normalized


def _load_dd_subset_indices(
    script_dir: Path,
    replay_dx_payload: dict[str, dict[str, Any]],
) -> dict[str, dict[str, np.ndarray]]:
    return _load_subset_indices_artifact(
        script_dir / ARTIFACTS_DIRNAME / "hybrid_drift_diffusion_dd_ripples_by_brain_state.pkl",
        replay_dx_payload,
    )


def _load_stationary_subset_indices(
    script_dir: Path,
    replay_dx_payload: dict[str, dict[str, Any]],
) -> dict[str, dict[str, np.ndarray]]:
    return _load_subset_indices_artifact(
        script_dir / ARTIFACTS_DIRNAME / "hybrid_drift_diffusion_stationary_ripples_by_brain_state.pkl",
        replay_dx_payload,
    )


def _load_uniform_subset_indices(
    script_dir: Path,
    replay_dx_payload: dict[str, dict[str, Any]],
) -> dict[str, dict[str, np.ndarray]]:
    return _load_subset_indices_artifact(
        script_dir / ARTIFACTS_DIRNAME / "hybrid_drift_diffusion_uniform_ripples_by_brain_state.pkl",
        replay_dx_payload,
    )


def _load_replay_delta_x_artifact(script_dir: Path) -> dict[str, Any]:
    artifact_path = script_dir / OUTPUT_DIRNAME / OUTPUT_FILENAME
    artifact = _load_pickle(artifact_path)
    _validate_loaded_dx_artifact(
        artifact,
        expected_sessions=tuple(SESSION_CONFIG),
        expected_states=STATE_ORDER,
        expected_source_artifact="submission-plos/artifacts/hybrid_drift_diffusion_by_brain_state.pkl",
    )
    return artifact


def _load_simulated_delta_x_artifact(script_dir: Path) -> dict[str, Any]:
    artifact_path = script_dir / OUTPUT_DIRNAME / SIMULATION_ARTIFACT_FILENAME
    artifact = _load_pickle(artifact_path)
    _validate_loaded_dx_artifact(
        artifact,
        expected_sessions=tuple(
            _simulation_session_id(session_index) for session_index in range(SIMULATION_SESSION_COUNT)
        ),
        expected_states=(SIMULATION_STATE_NAME,),
        expected_source_artifact=f"submission-plos/{OUTPUT_DIRNAME}/{SIMULATION_TRAJECTORY_FILENAME}",
    )
    simulation_state_name = artifact["meta"].get("simulation_state_name")
    if simulation_state_name != SIMULATION_STATE_NAME:
        raise ValueError(
            f"Unexpected simulation state name {simulation_state_name!r} in {artifact_path}"
        )
    return artifact


def _all_state_indices(state_payload: dict[str, Any]) -> np.ndarray:
    return np.arange(int(state_payload["trajectory_lengths"].size), dtype=np.int64)


def _selected_indices_for_family(
    family_key: str,
    session_id: str,
    state_name: str,
    state_payload: dict[str, Any],
    subset_indices_by_family: dict[str, dict[str, dict[str, np.ndarray]]],
) -> np.ndarray:
    if family_key == "all":
        return _all_state_indices(state_payload)
    return subset_indices_by_family[family_key][session_id][state_name]


def _select_dx_arrays_by_dt(
    state_payload: dict[str, Any],
    selected_indices: Sequence[int] | None = None,
) -> dict[int, list[np.ndarray]]:
    total_count = int(state_payload["trajectory_lengths"].size)
    if selected_indices is None:
        indices = np.arange(total_count, dtype=np.int64)
    else:
        indices = np.asarray(selected_indices, dtype=np.int64)
    if indices.ndim != 1:
        raise ValueError(f"Expected 1D selected indices, got {indices.shape}")
    if np.any(indices < 0) or np.any(indices >= total_count):
        raise ValueError("Selected indices are out of range for the state payload")

    selected_dx_by_dt: dict[int, list[np.ndarray]] = {}
    for dt in DT_VALUES:
        dx_list = state_payload["delta_x_by_dt"][int(dt)]
        selected_dx_by_dt[int(dt)] = [dx_list[int(index)] for index in indices]
    return selected_dx_by_dt


def _pool_selected_dx_by_dt(
    payload_selections: Iterable[tuple[dict[str, Any], Sequence[int] | None]],
) -> dict[int, list[np.ndarray]]:
    pooled = {int(dt): [] for dt in DT_VALUES}
    for state_payload, selected_indices in payload_selections:
        selected_dx_by_dt = _select_dx_arrays_by_dt(state_payload, selected_indices)
        for dt in DT_VALUES:
            pooled[int(dt)].extend(selected_dx_by_dt[int(dt)])
    return pooled


def _compute_metrics_from_selected_dx(
    selected_dx_by_dt: dict[int, list[np.ndarray]],
) -> tuple[np.ndarray, np.ndarray, float]:
    msd = np.zeros(DT_VALUES.size, dtype=float)
    for dt_index, dt in enumerate(DT_VALUES):
        dx_arrays = [np.asarray(dx, dtype=float) for dx in selected_dx_by_dt[int(dt)]]
        if not dx_arrays:
            raise ValueError(f"No Δx arrays available for dt={int(dt)}")
        pooled_dx = np.concatenate(dx_arrays)
        if pooled_dx.size == 0:
            raise ValueError(f"Empty pooled Δx array for dt={int(dt)}")
        msd[dt_index] = np.mean(np.square(pooled_dx))

    rmsd = np.sqrt(msd)
    slope = float(linregress(np.log10(DT_VALUES.astype(float)), np.log10(rmsd)).slope)
    return msd, rmsd, slope


def _compute_metrics_from_state_payload(
    state_payload: dict[str, Any],
    selected_indices: Sequence[int] | None = None,
) -> tuple[np.ndarray, np.ndarray, float]:
    return _compute_metrics_from_selected_dx(
        _select_dx_arrays_by_dt(state_payload, selected_indices)
    )


def _compute_simulation_session_metrics(
    simulation_payload: dict[str, dict[str, Any]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    msd_rows: list[np.ndarray] = []
    rmsd_rows: list[np.ndarray] = []
    slopes: list[float] = []
    for session_index in range(SIMULATION_SESSION_COUNT):
        session_id = _simulation_session_id(session_index)
        msd, rmsd, slope = _compute_metrics_from_state_payload(
            simulation_payload[session_id][SIMULATION_STATE_NAME]
        )
        msd_rows.append(msd)
        rmsd_rows.append(rmsd)
        slopes.append(slope)
    return np.vstack(msd_rows), np.vstack(rmsd_rows), np.asarray(slopes, dtype=float)


def _compute_pooled_simulation_metrics(
    simulation_payload: dict[str, dict[str, Any]],
) -> tuple[np.ndarray, np.ndarray, float]:
    pooled_selected_dx = _pool_selected_dx_by_dt(
        (
            simulation_payload[_simulation_session_id(session_index)][SIMULATION_STATE_NAME],
            None,
        )
        for session_index in range(SIMULATION_SESSION_COUNT)
    )
    return _compute_metrics_from_selected_dx(pooled_selected_dx)


def _collect_session_figure_data(
    replay_payload: dict[str, dict[str, Any]],
    subset_indices_by_family: dict[str, dict[str, dict[str, np.ndarray]]],
    family_key: str,
    state_name: str,
) -> dict[str, Any]:
    replay_session_ids: list[str] = []
    replay_counts: dict[str, int] = {}
    replay_msd_rows: list[np.ndarray] = []
    replay_rmsd_rows: list[np.ndarray] = []
    replay_slopes: list[float] = []

    for session_id in SESSION_CONFIG:
        state_payload = replay_payload[session_id][state_name]
        selected_indices = _selected_indices_for_family(
            family_key,
            session_id,
            state_name,
            state_payload,
            subset_indices_by_family,
        )
        selected_count = int(np.asarray(selected_indices).size)
        if selected_count < SESSION_MIN_RIPPLES:
            continue
        msd, rmsd, slope = _compute_metrics_from_state_payload(state_payload, selected_indices)
        replay_session_ids.append(session_id)
        replay_counts[session_id] = selected_count
        replay_msd_rows.append(msd)
        replay_rmsd_rows.append(rmsd)
        replay_slopes.append(slope)

    expected_count = EXPECTED_SESSION_QUALIFYING_COUNTS[family_key][state_name]
    if len(replay_session_ids) != expected_count:
        raise ValueError(
            f"{state_name}/{family_key}: expected {expected_count} qualifying sessions, "
            f"got {len(replay_session_ids)}"
        )

    if not replay_session_ids:
        return {
            "session_ids": replay_session_ids,
            "counts": replay_counts,
            "msd": np.empty((0, DT_VALUES.size), dtype=float),
            "rmsd": np.empty((0, DT_VALUES.size), dtype=float),
            "slopes": np.empty(0, dtype=float),
        }

    return {
        "session_ids": replay_session_ids,
        "counts": replay_counts,
        "msd": np.vstack(replay_msd_rows),
        "rmsd": np.vstack(replay_rmsd_rows),
        "slopes": np.asarray(replay_slopes, dtype=float),
    }


def _build_speed_group_data(
    aggregate: dict[str, Any],
    replay_payload: dict[str, dict[str, Any]],
    dd_subset_indices: dict[str, dict[str, np.ndarray]],
    state_name: str,
) -> dict[str, Any]:
    grouped_selections: list[list[tuple[dict[str, Any], np.ndarray]]] = [
        [] for _ in SPEED_GROUPS_M_PER_S
    ]
    group_counts = np.zeros(len(SPEED_GROUPS_M_PER_S), dtype=int)
    total_dd = 0
    omitted_gt10 = 0

    for session_id in SESSION_CONFIG:
        local_indices = dd_subset_indices[session_id][state_name]
        total_dd += int(local_indices.size)
        if local_indices.size == 0:
            continue

        state_payload = replay_payload[session_id][state_name]
        optim_results = np.asarray(aggregate[session_id][state_name]["optim_results"], dtype=float)
        speeds_m_per_s = np.abs(optim_results[local_indices, 2]) * POSITION_BIN_SIZE_M
        assigned = np.zeros(local_indices.size, dtype=bool)

        for group_index, (lower, upper) in enumerate(SPEED_GROUPS_M_PER_S):
            if group_index < len(SPEED_GROUPS_M_PER_S) - 1:
                mask = (speeds_m_per_s >= lower) & (speeds_m_per_s < upper)
            else:
                mask = (speeds_m_per_s >= lower) & (speeds_m_per_s <= upper)
            if np.any(mask):
                grouped_selections[group_index].append((state_payload, local_indices[mask]))
                group_counts[group_index] += int(np.sum(mask))
                assigned |= mask

        omitted_gt10 += int(np.sum(speeds_m_per_s > SPEED_GROUPS_M_PER_S[-1][1]))
        unassigned_in_range = (speeds_m_per_s <= SPEED_GROUPS_M_PER_S[-1][1]) & ~assigned
        if np.any(unassigned_in_range):
            raise ValueError(f"{state_name}: found unassigned DD speeds within the legacy bins")

    expected = EXPECTED_SPEED_GROUP_COUNTS[state_name]
    if total_dd != expected["total_dd"]:
        raise ValueError(
            f"{state_name}: expected {expected['total_dd']} DD ripples, got {total_dd}"
        )
    if tuple(int(count) for count in group_counts) != expected["grouped"]:
        raise ValueError(
            f"{state_name}: expected grouped counts {expected['grouped']}, "
            f"got {tuple(int(count) for count in group_counts)}"
        )
    if omitted_gt10 != expected["omitted_gt10"]:
        raise ValueError(
            f"{state_name}: expected {expected['omitted_gt10']} omitted DD ripples, "
            f"got {omitted_gt10}"
        )

    group_metrics: list[dict[str, Any]] = []
    for group_index, ((lower, upper), selections, color) in enumerate(
        zip(SPEED_GROUPS_M_PER_S, grouped_selections, SPEED_GROUP_COLORS)
    ):
        if not selections:
            raise ValueError(f"{state_name}: DD speed group {group_index} is empty")
        msd, rmsd, slope = _compute_metrics_from_selected_dx(
            _pool_selected_dx_by_dt(selections)
        )
        if group_index < len(SPEED_GROUPS_M_PER_S) - 1:
            label = f"[{int(lower)},{int(upper)}) m/s"
        else:
            label = f"[{int(lower)},{int(upper)}] m/s"
        group_metrics.append(
            {
                "label": label,
                "color": color,
                "count": int(group_counts[group_index]),
                "msd": msd,
                "rmsd": rmsd,
                "slope": slope,
            }
        )

    return {
        "total_dd": total_dd,
        "grouped_counts": tuple(int(count) for count in group_counts),
        "omitted_gt10": omitted_gt10,
        "group_metrics": group_metrics,
    }


def _dt_values_ms() -> np.ndarray:
    return DT_VALUES.astype(float) * (TIME_WINDOW_S * 1000.0)


def _log_dt_values_ms() -> np.ndarray:
    return np.log10(_dt_values_ms())


def _format_tick_label(value: float) -> str:
    text = f"{value:.2f}"
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return text


def _session_msd_axis_limit(
    replay_mean: np.ndarray,
    replay_std: np.ndarray,
    sim_mean: np.ndarray,
    sim_std: np.ndarray,
) -> float:
    max_value = max(
        float(np.max(replay_mean + replay_std)),
        float(np.max(sim_mean + sim_std)),
    )
    return max(800.0, 200.0 * np.ceil(max_value / 200.0))


def _speedgroup_msd_axis_limit(
    replay_msds: Sequence[np.ndarray],
    sim_msd: np.ndarray,
) -> float:
    max_value = max(float(np.max(sim_msd)), *(float(np.max(msd)) for msd in replay_msds))
    return max(1200.0, 300.0 * np.ceil(max_value / 300.0))


def _apply_msd_axis_style(ax: mpl.axes.Axes, upper_limit: float, tick_step: float) -> None:
    ticks = np.arange(0.0, upper_limit + tick_step, tick_step)
    ax.set_xlim(-2.0, 102.0)
    ax.set_ylim(-20.0, upper_limit + 20.0)
    ax.set_xticks([0, 20, 40, 60, 80, 100])
    ax.set_xticklabels([0, 20, 40, 60, 80, 100])
    ax.set_yticks(ticks)
    ax.set_yticklabels(
        [_format_tick_label(tick * POSITION_BIN_SIZE_CM**2) for tick in ticks]
    )
    ax.set_xlabel(r"$\Delta t$ (ms)")
    ax.set_ylabel(r"MSD (cm$^2$)")


def _apply_rmsd_axis_style(ax: mpl.axes.Axes) -> None:
    ax.set_xlim(0.95, 2.05)
    ax.set_xticks([1.0, 1.2, 1.4, 1.6, 1.8, 2.0])
    ax.set_xticklabels([1.0, 1.2, 1.4, 1.6, 1.8, 2.0])
    ax.set_xlabel(r"$\log_{10}(\Delta t\ \mathrm{ms})$")
    ax.set_ylabel(r"$\log_{10}(\mathrm{RMSD}\ \mathrm{cm})$")


def _apply_slope_axis_style(ax: mpl.axes.Axes, replay_slopes: np.ndarray, sim_slopes: np.ndarray) -> None:
    y_min = min(0.2, float(np.min(replay_slopes)) - 0.05, float(np.min(sim_slopes)) - 0.05)
    y_max = max(1.0, float(np.max(replay_slopes)) + 0.05, float(np.max(sim_slopes)) + 0.05)
    ax.set_xlim(-0.5, 1.5)
    ax.set_ylim(y_min, y_max)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Data", "Simulation"])
    ax.set_ylabel("Log-log RMSD slope")


def _save_figure(fig: mpl.figure.Figure, output_base: Path) -> list[Path]:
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


def _remove_omitted_outputs(output_base: Path) -> None:
    for suffix in FIGURE_OUTPUT_FORMATS:
        output_path = output_base.with_suffix(f".{suffix}")
        if output_path.exists():
            output_path.unlink()


def _plot_session_figure(
    output_base: Path,
    replay_metrics: dict[str, Any],
    simulation_msd: np.ndarray,
    simulation_rmsd: np.ndarray,
    simulation_slopes: np.ndarray,
    omit_replay_msd_origin: bool = False,
) -> list[Path]:
    x = np.concatenate(([0.0], _dt_values_ms()))
    x_log = _log_dt_values_ms()

    replay_msd = replay_metrics["msd"]
    replay_rmsd_log = np.log10(replay_metrics["rmsd"] * POSITION_BIN_SIZE_CM)
    replay_slopes = replay_metrics["slopes"]
    simulation_rmsd_log = np.log10(simulation_rmsd * POSITION_BIN_SIZE_CM)

    replay_mean_msd = np.mean(replay_msd, axis=0)
    replay_std_msd = np.std(replay_msd, axis=0)
    sim_mean_msd = np.mean(simulation_msd, axis=0)
    sim_std_msd = np.std(simulation_msd, axis=0)

    replay_mean_log = np.mean(replay_rmsd_log, axis=0)
    replay_std_log = np.std(replay_rmsd_log, axis=0)
    sim_mean_log = np.mean(simulation_rmsd_log, axis=0)
    sim_std_log = np.std(simulation_rmsd_log, axis=0)

    replay_msd_origin = np.nan if omit_replay_msd_origin else 0.0
    replay_mean_msd_with_zero = np.concatenate(([replay_msd_origin], replay_mean_msd))
    replay_std_msd_with_zero = np.concatenate(([replay_msd_origin], replay_std_msd))
    sim_mean_msd_with_zero = np.concatenate(([0.0], sim_mean_msd))
    sim_std_msd_with_zero = np.concatenate(([0.0], sim_std_msd))

    fig, axes = plt.subplots(1, 3, figsize=(24, 6))
    msd_upper = _session_msd_axis_limit(
        replay_mean_msd,
        replay_std_msd,
        sim_mean_msd,
        sim_std_msd,
    )

    axes[0].plot(
        x,
        replay_mean_msd_with_zero,
        linestyle="-",
        linewidth=2,
        marker="o",
        color=REPLAY_COLOR,
        label="data",
    )
    axes[0].fill_between(
        x,
        replay_mean_msd_with_zero - replay_std_msd_with_zero,
        replay_mean_msd_with_zero + replay_std_msd_with_zero,
        color=REPLAY_COLOR,
        alpha=0.2,
    )
    axes[0].plot(
        x,
        sim_mean_msd_with_zero,
        linestyle="-",
        linewidth=2,
        marker="o",
        color=SIMULATION_COLOR,
        label="simulation",
    )
    axes[0].fill_between(
        x,
        sim_mean_msd_with_zero - sim_std_msd_with_zero,
        sim_mean_msd_with_zero + sim_std_msd_with_zero,
        color=SIMULATION_COLOR,
        alpha=0.2,
    )
    _apply_msd_axis_style(axes[0], upper_limit=msd_upper, tick_step=200.0)

    axes[1].plot(
        x_log,
        replay_mean_log,
        linestyle="-",
        linewidth=2,
        marker="o",
        color=REPLAY_COLOR,
        label="data",
    )
    axes[1].fill_between(
        x_log,
        replay_mean_log - replay_std_log,
        replay_mean_log + replay_std_log,
        color=REPLAY_COLOR,
        alpha=0.2,
    )
    axes[1].plot(
        x_log,
        sim_mean_log,
        linestyle="-",
        linewidth=2,
        marker="o",
        color=SIMULATION_COLOR,
        label="simulation",
    )
    axes[1].fill_between(
        x_log,
        sim_mean_log - sim_std_log,
        sim_mean_log + sim_std_log,
        color=SIMULATION_COLOR,
        alpha=0.2,
    )
    _apply_rmsd_axis_style(axes[1])
    axes[1].legend(loc="best")

    jitter_rng = np.random.default_rng(SIMULATION_RNG_SEED)
    replay_x = jitter_rng.normal(0.0, 0.02, size=replay_slopes.size)
    sim_x = jitter_rng.normal(1.0, 0.02, size=simulation_slopes.size)
    axes[2].scatter(
        replay_x,
        replay_slopes,
        c=REPLAY_COLOR,
        s=180,
        alpha=1.0,
        edgecolors="w",
        linewidths=1.5,
    )
    axes[2].scatter(
        sim_x,
        simulation_slopes,
        c=SIMULATION_COLOR,
        s=180,
        alpha=1.0,
        edgecolors="w",
        linewidths=1.5,
    )
    axes[2].hlines(
        float(np.mean(replay_slopes)),
        -0.22,
        0.22,
        colors=REPLAY_COLOR,
        linestyles="--",
        linewidth=3.0,
    )
    axes[2].hlines(
        float(np.mean(simulation_slopes)),
        0.78,
        1.22,
        colors=SIMULATION_COLOR,
        linestyles="--",
        linewidth=3.0,
    )
    _apply_slope_axis_style(axes[2], replay_slopes, simulation_slopes)

    for ax in axes:
        ax.set_box_aspect(1)

    return _save_figure(fig, output_base)


def _plot_speedgroup_figure(
    output_base: Path,
    speed_group_data: dict[str, Any],
    simulation_metrics: tuple[np.ndarray, np.ndarray, float],
) -> list[Path]:
    simulation_msd, simulation_rmsd, _ = simulation_metrics
    x = np.concatenate(([0.0], _dt_values_ms()))
    x_log = _log_dt_values_ms()

    fig, axes = plt.subplots(1, 2, figsize=(17, 6))
    replay_msds = [group["msd"] for group in speed_group_data["group_metrics"]]
    msd_upper = _speedgroup_msd_axis_limit(replay_msds, simulation_msd)

    for group in speed_group_data["group_metrics"]:
        axes[0].plot(
            x,
            np.concatenate(([0.0], group["msd"])),
            linestyle="-",
            linewidth=2,
            marker="o",
            color=group["color"],
            label=group["label"],
        )
    axes[0].plot(
        x,
        np.concatenate(([0.0], simulation_msd)),
        linestyle="-",
        linewidth=2,
        marker="o",
        color=SIMULATION_COLOR,
        label="simulation",
    )
    _apply_msd_axis_style(axes[0], upper_limit=msd_upper, tick_step=300.0)

    for group in speed_group_data["group_metrics"]:
        axes[1].plot(
            x_log,
            np.log10(group["rmsd"] * POSITION_BIN_SIZE_CM),
            linestyle="-",
            linewidth=2,
            marker="o",
            color=group["color"],
            label=group["label"],
        )
    axes[1].plot(
        x_log,
        np.log10(simulation_rmsd * POSITION_BIN_SIZE_CM),
        linestyle="-",
        linewidth=2,
        marker="o",
        color=SIMULATION_COLOR,
        label="simulation",
    )
    _apply_rmsd_axis_style(axes[1])
    axes[0].legend(loc="best")

    for ax in axes:
        ax.set_box_aspect(1)

    return _save_figure(fig, output_base)


def _validate_generated_outputs(output_root: Path) -> dict[str, int]:
    counts: dict[str, int] = {}
    total = 0
    for state_name, expected_count in EXPECTED_OUTPUT_FILE_COUNTS.items():
        state_dir = output_root / state_name
        actual_count = len(
            [
                path
                for path in state_dir.iterdir()
                if path.is_file() and path.suffix in {".png", ".svg"}
            ]
        )
        if actual_count != expected_count:
            raise ValueError(
                f"{state_dir}: expected {expected_count} figure files, got {actual_count}"
            )
        counts[state_name] = actual_count
        total += actual_count

    omitted_base = output_root / "awake" / "stella2019_session_uniform"
    for suffix in FIGURE_OUTPUT_FORMATS:
        omitted_path = omitted_base.with_suffix(f".{suffix}")
        if omitted_path.exists():
            raise ValueError(f"Expected omitted output to be absent: {omitted_path}")

    expected_total = sum(EXPECTED_OUTPUT_FILE_COUNTS.values())
    if total != expected_total:
        raise ValueError(f"Expected {expected_total} total figure files, got {total}")

    return counts


def build_replay_delta_x_artifact_stage(script_dir: Path | None = None) -> Path:
    if script_dir is None:
        script_dir = _script_dir()
    project_root = script_dir.parent

    aggregate_path = script_dir / ARTIFACTS_DIRNAME / AGGREGATE_FILENAME
    legacy_path = project_root / "submission" / "Figure6" / LEGACY_TRAJECTORY_FILENAME
    output_path = script_dir / OUTPUT_DIRNAME / OUTPUT_FILENAME

    aggregate = _load_aggregate_payload(aggregate_path)
    _validate_source_aggregate(aggregate)

    artifact, trajectories_by_session = build_raw_delta_x_artifact(project_root, aggregate)
    _validate_artifact_contract(artifact, aggregate)

    legacy_trajectories = _load_legacy_trajectories(legacy_path)
    _validate_trajectories_against_legacy(trajectories_by_session, legacy_trajectories)
    _validate_dx_against_legacy(trajectories_by_session, legacy_trajectories)

    _save_artifact(artifact, output_path)

    saved_artifact = _load_pickle(output_path)
    _validate_artifact_contract(saved_artifact, aggregate)

    print("Validated legacy awake+post trajectories against submission/Figure6/pos_session_allSWRs.pkl")
    print("Validated awake+post Δx collections against legacy trajectories")
    _print_summary(saved_artifact, output_path)
    return output_path


def build_simulated_delta_x_artifact_stage(script_dir: Path | None = None) -> tuple[Path, Path]:
    if script_dir is None:
        script_dir = _script_dir()

    output_dir = script_dir / OUTPUT_DIRNAME
    trajectories_path = output_dir / SIMULATION_TRAJECTORY_FILENAME
    artifact_path = output_dir / SIMULATION_ARTIFACT_FILENAME

    simulated_sessions = _simulate_brownian_motion_sessions()
    _validate_simulated_sessions(simulated_sessions)

    artifact, _ = build_simulated_delta_x_artifact(simulated_sessions)
    _validate_simulated_artifact_contract(artifact, simulated_sessions)

    _save_simulated_sessions(simulated_sessions, trajectories_path)
    _save_artifact(artifact, artifact_path)

    saved_simulated_sessions = _load_pickle(trajectories_path)
    _validate_simulated_sessions(saved_simulated_sessions)
    saved_artifact = _load_pickle(artifact_path)
    _validate_simulated_artifact_contract(saved_artifact, saved_simulated_sessions)

    _print_simulation_summary(saved_artifact, trajectories_path, artifact_path)
    return trajectories_path, artifact_path


def generate_state_specific_stella2019_figures(script_dir: Path | None = None) -> dict[str, Any]:
    if script_dir is None:
        script_dir = _script_dir()

    output_root = script_dir / OUTPUT_DIRNAME
    aggregate = _load_replay_state_aggregate(script_dir)
    replay_artifact = _load_replay_delta_x_artifact(script_dir)
    replay_payload = replay_artifact["payload"]
    simulation_artifact = _load_simulated_delta_x_artifact(script_dir)
    simulation_payload = simulation_artifact["payload"]
    subset_indices_by_family = {
        "dd": _load_dd_subset_indices(script_dir, replay_payload),
        "stationary": _load_stationary_subset_indices(script_dir, replay_payload),
        "uniform": _load_uniform_subset_indices(script_dir, replay_payload),
    }

    simulation_session_msd, simulation_session_rmsd, simulation_session_slopes = (
        _compute_simulation_session_metrics(simulation_payload)
    )
    pooled_simulation_metrics = _compute_pooled_simulation_metrics(simulation_payload)

    generated_paths: list[Path] = []
    logical_figure_count = 0

    for state_name in STATE_ORDER:
        state_dir = output_root / state_name
        state_dir.mkdir(parents=True, exist_ok=True)

        for basename, family_key in SESSION_FIGURE_CONFIGS:
            output_base = state_dir / basename
            replay_metrics = _collect_session_figure_data(
                replay_payload,
                subset_indices_by_family,
                family_key,
                state_name,
            )
            if replay_metrics["session_ids"]:
                saved_paths = _plot_session_figure(
                    output_base,
                    replay_metrics,
                    simulation_session_msd,
                    simulation_session_rmsd,
                    simulation_session_slopes,
                    omit_replay_msd_origin=(family_key == "uniform"),
                )
                generated_paths.extend(saved_paths)
                logical_figure_count += 1
                counts_text = ", ".join(
                    f"{session_id}={replay_metrics['counts'][session_id]}"
                    for session_id in replay_metrics["session_ids"]
                )
                print(
                    f"{state_name}/{basename}: qualifying_sessions={len(replay_metrics['session_ids'])} "
                    f"[{counts_text}] -> saved {', '.join(str(path) for path in saved_paths)}",
                    end="\n\n",
                )
            else:
                _remove_omitted_outputs(output_base)
                print(
                    f"{state_name}/{basename}: qualifying_sessions=0 at threshold "
                    f"{SESSION_MIN_RIPPLES}; figure intentionally omitted",
                    end="\n\n",
                )

        speedgroup_data = _build_speed_group_data(
            aggregate,
            replay_payload,
            subset_indices_by_family["dd"],
            state_name,
        )
        speedgroup_output_base = state_dir / "stella2019_speedgroup"
        saved_paths = _plot_speedgroup_figure(
            speedgroup_output_base,
            speedgroup_data,
            pooled_simulation_metrics,
        )
        generated_paths.extend(saved_paths)
        logical_figure_count += 1
        grouped_text = " / ".join(str(count) for count in speedgroup_data["grouped_counts"])
        print(
            f"{state_name}/stella2019_speedgroup: total_dd={speedgroup_data['total_dd']} "
            f"grouped={grouped_text} omitted_gt10={speedgroup_data['omitted_gt10']} "
            f"-> saved {', '.join(str(path) for path in saved_paths)}",
            end="\n\n",
        )

    file_counts = _validate_generated_outputs(output_root)
    total_output_count = sum(file_counts.values())
    print(
        "Generated state-specific Stella2019 outputs: "
        f"logical_figures={logical_figure_count} files={total_output_count} "
        f"(pre={file_counts['pre']}, awake={file_counts['awake']}, post={file_counts['post']})"
    )
    return {
        "generated_paths": generated_paths,
        "logical_figure_count": logical_figure_count,
        "file_counts": file_counts,
    }


if __name__ == "__main__" and 0:
    build_replay_delta_x_artifact_stage()

if __name__ == "__main__" and 0:
    build_simulated_delta_x_artifact_stage()

if __name__ == "__main__" and 1:
    generate_state_specific_stella2019_figures()
