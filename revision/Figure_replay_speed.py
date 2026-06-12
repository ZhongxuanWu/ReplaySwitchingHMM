#!/usr/bin/env python3
"""Plot running, behavior, and replay speed distributions."""

from __future__ import annotations

import os
import pickle
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

from Process_agg_artifacts import SESSION_CONFIG, STATE_ORDER


AGGREGATE_FILENAME = "hybrid_drift_diffusion_by_brain_state.pkl"
DD_FILENAME = "hybrid_drift_diffusion_dd_ripples_by_brain_state.pkl"
DATASET_ROOT = Path.home() / "Datasets" / "Neural_data" / "Pfeiffer1D"
OUTPUT_DIRNAME = "replay_speed"
POSITION_BIN_SIZE_M = 0.02
# Summary of the simulated-diffusion speed distribution used as the reference.
SIM_DIFFUSION_SPEED_MEAN = 1.488
SIM_DIFFUSION_SPEED_SD = 1.581558
SIM_DIFFUSION_SPEED_N = 28610
RUNNING_BINS = np.linspace(0.0, 1.2, 21)
BEHAVIOR_BINS = np.linspace(0.0, 1.0, 21)
REPLAY_BINS = np.linspace(0.0, 15.0, 21)
STATE_TITLES = {"pre": "Pre-sleep", "awake": "Awake", "post": "Post-sleep"}
HIST_COLOR = "0.55"
REFERENCE_COLOR = "0.25"

def _load_pickle(path: Path) -> Any:
    with path.open("rb") as handle:
        return pickle.load(handle)


def _clear_output_dir(output_dir: Path) -> None:
    for pattern in ("*.png", "*.svg"):
        for path in output_dir.glob(pattern):
            path.unlink()


def _session_dataset_dir(session_id: str) -> Path:
    rat_name, track_name = session_id.split("_")
    return DATASET_ROOT / rat_name.replace("rat", "Rat") / track_name.capitalize()


def _as_epoch_sequences(values: np.ndarray) -> list[np.ndarray]:
    if isinstance(values, np.ndarray) and values.dtype == object:
        return [np.asarray(epoch) for epoch in values]
    return [np.asarray(values)]


def _load_behavior_epochs(
    session_ids: list[str],
) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray]]:
    time_epochs: list[np.ndarray] = []
    xpos_epochs: list[np.ndarray] = []
    speed_epochs: list[np.ndarray] = []

    for session_id in session_ids:
        processed_path = _session_dataset_dir(session_id) / "processed" / "processed_data.npz"
        if not processed_path.exists():
            raise FileNotFoundError(f"Missing processed data for {session_id}: {processed_path}")

        with np.load(processed_path, allow_pickle=True) as loaded:
            time_epochs.extend(_as_epoch_sequences(loaded["time_bin_centers"]))
            xpos_epochs.extend(_as_epoch_sequences(loaded["x_pos_intp"]))
            speed_epochs.extend(_as_epoch_sequences(loaded["speed_intp"]))

    return time_epochs, xpos_epochs, speed_epochs


def _calculate_running_speed(
    time_epochs: list[np.ndarray],
    xpos_epochs: list[np.ndarray],
) -> np.ndarray:
    mov_speed: list[float] = []

    for timepoints, xpos in zip(time_epochs, xpos_epochs):
        midpoint = (np.min(xpos) + np.max(xpos)) / 2.0
        endpoint_low = midpoint - 25.0
        endpoint_high = midpoint + 25.0

        up_cross = np.where((xpos[:-1] < midpoint) & (xpos[1:] >= midpoint))[0] + 1
        down_cross = np.where((xpos[:-1] > midpoint) & (xpos[1:] <= midpoint))[0] + 1
        crossings = [(int(index), "up") for index in up_cross]
        crossings.extend((int(index), "down") for index in down_cross)
        crossings.sort(key=lambda item: item[0])

        for cross_index, direction in crossings:
            if direction == "up":
                starts = np.where(xpos[:cross_index] <= endpoint_low)[0]
                ends = np.where(xpos[cross_index:] >= endpoint_high)[0]
            else:
                starts = np.where(xpos[:cross_index] >= endpoint_high)[0]
                ends = np.where(xpos[cross_index:] <= endpoint_low)[0]

            if starts.size == 0 or ends.size == 0:
                continue

            start_index = int(starts[-1])
            end_index = int(cross_index + ends[0])
            if end_index - start_index < 2:
                continue

            time_segment = timepoints[start_index : end_index + 1]
            xpos_segment = xpos[start_index : end_index + 1]
            slope, _ = np.polyfit(time_segment, xpos_segment, 1)
            mov_speed.append(abs(float(slope)))

    return np.asarray(mov_speed, dtype=float) / 100.0


def _calculate_behavior_speed(speed_epochs: list[np.ndarray]) -> np.ndarray:
    return np.concatenate(speed_epochs).astype(float, copy=False) / 100.0


def _validate_replay_artifacts(
    aggregated: dict[str, Any],
    dd_by_state: dict[str, dict[str, np.ndarray]],
) -> None:
    for session_id in SESSION_CONFIG:
        if session_id not in aggregated:
            raise KeyError(f"Missing session in aggregate artifact: {session_id}")
        if session_id not in dd_by_state:
            raise KeyError(f"Missing session in DD artifact: {session_id}")

        for state_name in STATE_ORDER:
            optim_results = aggregated[session_id][state_name]["optim_results"]
            dd_indices = dd_by_state[session_id][state_name]
            if optim_results.ndim != 2 or optim_results.shape[1] < 3:
                raise ValueError(
                    f"{session_id}/{state_name}: expected optim_results with at least 3 columns, "
                    f"got shape {optim_results.shape}"
                )
            if dd_indices.ndim != 1 or not np.issubdtype(dd_indices.dtype, np.integer):
                raise TypeError(
                    f"{session_id}/{state_name}: DD indices must be a 1D integer array, "
                    f"got {dd_indices.dtype} with shape {dd_indices.shape}"
                )
            if np.any(dd_indices < 0) or np.any(dd_indices >= optim_results.shape[0]):
                raise ValueError(
                    f"{session_id}/{state_name}: DD indices out of bounds for {optim_results.shape[0]} ripples"
                )


def _collect_replay_speed_by_state(
    aggregated: dict[str, Any],
    dd_by_state: dict[str, dict[str, np.ndarray]],
) -> dict[str, np.ndarray]:
    replay_speed_by_state: dict[str, list[np.ndarray]] = {state_name: [] for state_name in STATE_ORDER}

    for session_id in SESSION_CONFIG:
        for state_name in STATE_ORDER:
            optim_results = aggregated[session_id][state_name]["optim_results"]
            dd_indices = dd_by_state[session_id][state_name]
            replay_speed = np.abs(optim_results[dd_indices, 2]) * POSITION_BIN_SIZE_M
            replay_speed_by_state[state_name].append(replay_speed.astype(float, copy=False))

    return {
        state_name: np.concatenate(chunks) if chunks else np.empty(0, dtype=float)
        for state_name, chunks in replay_speed_by_state.items()
    }


def _reconstruct_replay_speed_in_global_order(
    session_id: str,
    session_payload: dict[str, Any],
    session_dd: dict[str, np.ndarray],
) -> np.ndarray:
    state_ranges = SESSION_CONFIG[session_id]["ranges"]
    total_count = sum(end - start for ranges in state_ranges.values() for start, end in ranges)
    replay_speed = np.full(total_count, np.nan, dtype=float)

    for state_name in STATE_ORDER:
        local_indices = session_dd[state_name]
        local_speed = np.abs(session_payload[state_name]["optim_results"][local_indices, 2]) * POSITION_BIN_SIZE_M
        offset = 0
        for start, end in state_ranges[state_name]:
            chunk_size = end - start
            in_chunk = (local_indices >= offset) & (local_indices < offset + chunk_size)
            global_indices = local_indices[in_chunk] - offset + start
            replay_speed[global_indices] = local_speed[in_chunk]
            offset += chunk_size

    return replay_speed


def _validate_replay_speed_against_legacy(
    project_root: Path,
    aggregated: dict[str, Any],
    dd_by_state: dict[str, dict[str, np.ndarray]],
) -> None:
    for session_id, cfg in SESSION_CONFIG.items():
        reconstructed = _reconstruct_replay_speed_in_global_order(
            session_id,
            aggregated[session_id],
            dd_by_state[session_id],
        )

        result_dir = project_root / cfg["result_dir"]
        legacy_dd = np.load(result_dir / "dd_ripples.npy")
        with np.load(result_dir / "optim_results.npz", allow_pickle=True) as loaded:
            legacy_speed = np.abs(loaded["optim_results"][legacy_dd, 2]) * POSITION_BIN_SIZE_M

        if not np.allclose(reconstructed[legacy_dd], legacy_speed):
            raise ValueError(
                f"{session_id}: reconstructed replay speeds do not match legacy optim_results/dd_ripples"
            )


def _plot_histogram(ax: plt.Axes, values: np.ndarray, bins: np.ndarray, color: str, title: str) -> None:
    ax.hist(
        values, bins=bins, weights=np.ones_like(values) / len(values),
        color=color, edgecolor="white", linewidth=1.2, density=False, alpha=0.9)
    ax.axvline(np.mean(values), color="tab:red", linestyle="--", linewidth=2.0)
    ax.set_title(title)


def _welch_ttest_greater_from_summary(
    sample: np.ndarray,
    reference_mean: float,
    reference_sd: float,
    reference_n: int,
) -> tuple[float, float, float]:
    sample_n = sample.size
    sample_sd = float(np.std(sample, ddof=1))
    sample_var_term = sample_sd**2 / sample_n
    reference_var_term = reference_sd**2 / reference_n
    standard_error = np.sqrt(sample_var_term + reference_var_term)
    t_statistic = (float(np.mean(sample)) - reference_mean) / standard_error
    degrees_freedom = (sample_var_term + reference_var_term) ** 2 / (
        sample_var_term**2 / (sample_n - 1)
        + reference_var_term**2 / (reference_n - 1)
    )
    p_value = float(stats.t.sf(t_statistic, degrees_freedom))
    return t_statistic, degrees_freedom, p_value


def _collect_replay_speed_stats(
    replay_speed_by_state: dict[str, np.ndarray],
) -> dict[str, tuple[float, float, float]]:
    return {
        state_name: _welch_ttest_greater_from_summary(
            replay_speed,
            SIM_DIFFUSION_SPEED_MEAN,
            SIM_DIFFUSION_SPEED_SD,
            SIM_DIFFUSION_SPEED_N,
        )
        for state_name, replay_speed in replay_speed_by_state.items()
    }


def _significance_label(p_value: float) -> str:
    if p_value < 0.001:
        return "***"
    if p_value < 0.01:
        return "**"
    if p_value < 0.05:
        return "*"
    return "n.s."


def _draw_significance_annotation(
    ax: plt.Axes,
    replay_speed: np.ndarray,
    p_value: float,
) -> None:
    ax.axvline(
        SIM_DIFFUSION_SPEED_MEAN,
        color=REFERENCE_COLOR,
        linestyle="--",
        linewidth=2.0,
        zorder=4,
    )

    label = _significance_label(p_value)
    if label == "n.s.":
        return

    replay_mean = float(np.mean(replay_speed))
    x0, x1 = sorted((SIM_DIFFUSION_SPEED_MEAN, replay_mean))
    bracket_y = 0.165
    cap_y = 0.150
    ax.plot(
        [x0, x0, x1, x1],
        [cap_y, bracket_y, bracket_y, cap_y],
        color="black",
        linewidth=2.6,
        solid_capstyle="butt",
        clip_on=False,
        zorder=5,
    )
    ax.text(
        (x0 + x1) / 2.0,
        bracket_y,
        label,
        ha="center",
        va="bottom",
        fontsize=28,
        fontweight="bold",
        clip_on=False,
        zorder=6,
    )


def _plot_running_behavior(
    mov_speed: np.ndarray,
    beh_speed: np.ndarray,
    output_dir: Path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 6), constrained_layout=True)

    _plot_histogram(axes[0], mov_speed, RUNNING_BINS, color=HIST_COLOR, title="Running")
    axes[0].set_xlabel("Speed (m/s)")
    axes[0].set_ylabel("Prop. of laps")
    axes[0].set_xlim(0.0, 1.2)
    axes[0].set_xticks([0.0, 0.4, 0.8, 1.2])
    axes[0].set_xticklabels(["0.0", "0.4", "0.8", "1.2"])
    axes[0].set_yticks([0.0, 0.03, 0.06, 0.09])
    axes[0].set_yticklabels(["0.0", ".03", ".06", ".09"])
    axes[0].set_aspect(1.0 / axes[0].get_data_ratio(), adjustable='box')

    _plot_histogram(axes[1], beh_speed, BEHAVIOR_BINS, color=HIST_COLOR, title="Behavior")
    axes[1].set_xlabel("Speed (m/s)")
    axes[1].set_ylabel("Prop. of time")
    axes[1].set_xlim(0.0, 1.2)
    axes[1].set_xticks([0.0, 0.4, 0.8, 1.2])
    axes[1].set_xticklabels(["0.0", "0.4", "0.8", "1.2"])
    axes[1].set_yticks([0.0, 0.15, 0.30, 0.45])
    axes[1].set_yticklabels(["0.0", ".15", ".30", ".45"])
    axes[1].set_aspect(1.0 / axes[1].get_data_ratio(), adjustable='box')

    for ext in ("png", "svg"):
        save_kwargs = {"dpi": 300} if ext == "png" else {}
        fig.savefig(output_dir / f"running_behavior_speed.{ext}", **save_kwargs)
    plt.close(fig)


def _plot_replay_by_state(
    replay_speed_by_state: dict[str, np.ndarray],
    output_dir: Path,
    replay_speed_stats: dict[str, tuple[float, float, float]] | None = None,
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(18, 6), sharey=False, constrained_layout=True)

    for axis, state_name in zip(axes, STATE_ORDER):
        replay_speed = replay_speed_by_state[state_name]
        _plot_histogram(
            axis,
            replay_speed,
            REPLAY_BINS,
            color=HIST_COLOR,
            title=STATE_TITLES[state_name],
        )
        if replay_speed_stats is not None:
            _draw_significance_annotation(axis, replay_speed, replay_speed_stats[state_name][2])
        axis.set_xlabel("Speed (m/s)")
        axis.set_ylabel("Prop. of events")
        axis.set_xlim(0.0, 15.0)
        axis.set_xticks([0.0, 5.0, 10.0, 15.0])
        axis.set_yticks([0.00, 0.06, 0.12, 0.18])
        axis.set_yticklabels(["0.0", ".06", ".12", ".18"])
        axis.text(
            0.98, 0.95,
            f"n={replay_speed.size}",
            transform=axis.transAxes,
            ha="right", va="top",
            fontsize=30,
        )

    for ext in ("png", "svg"):
        save_kwargs = {"dpi": 300} if ext == "png" else {}
        fig.savefig(output_dir / f"replay_speed_by_brain_state.{ext}", **save_kwargs)
    plt.close(fig)


def main() -> None:
    script_dir = Path(__file__).resolve().parent
    project_root = script_dir.parent
    artifact_dir = script_dir / "artifacts"
    output_dir = script_dir / OUTPUT_DIRNAME
    output_dir.mkdir(parents=True, exist_ok=True)
    # _clear_output_dir(output_dir)

    aggregated = _load_pickle(artifact_dir / AGGREGATE_FILENAME)
    dd_by_state = _load_pickle(artifact_dir / DD_FILENAME)
    _validate_replay_artifacts(aggregated, dd_by_state)
    _validate_replay_speed_against_legacy(project_root, aggregated, dd_by_state)

    session_ids = list(SESSION_CONFIG)
    time_epochs, xpos_epochs, speed_epochs = _load_behavior_epochs(session_ids)
    mov_speed = _calculate_running_speed(time_epochs, xpos_epochs)
    beh_speed = _calculate_behavior_speed(speed_epochs)
    replay_speed_by_state = _collect_replay_speed_by_state(aggregated, dd_by_state)
    replay_speed_stats = _collect_replay_speed_stats(replay_speed_by_state)

    _plot_running_behavior(mov_speed, beh_speed, output_dir)
    _plot_replay_by_state(replay_speed_by_state, output_dir, replay_speed_stats)


    total_ripples_by_state = {
        state_name: sum(
            aggregated[session_id][state_name]["optim_results"].shape[0]
            for session_id in SESSION_CONFIG
        )
        for state_name in STATE_ORDER
    }

    print(
        f"Total ripples: "
        f"pre={total_ripples_by_state['pre']} "
        f"awake={total_ripples_by_state['awake']} "
        f"post={total_ripples_by_state['post']}"
    )

    print(
        f"Running speed: n={mov_speed.size} mean={np.mean(mov_speed):.3f} m/s; "
        f"Behavior speed: n={beh_speed.size} mean={np.mean(beh_speed):.3f} m/s"
    )
    for state_name in STATE_ORDER:
        replay_speed = replay_speed_by_state[state_name]
        t_statistic, degrees_freedom, p_value = replay_speed_stats[state_name]
        print(
            f"{state_name}: replay n={replay_speed.size} "
            f"mean={np.mean(replay_speed):.3f} m/s"
        )
        print(
            f"{state_name}: replay speed > simulated diffusion "
            f"(Welch t-test against mean={SIM_DIFFUSION_SPEED_MEAN:.3f} m/s): "
            f"t={t_statistic:.3f}, df={degrees_freedom:.1f}, p={p_value:.3e}"
        )
    print(f"Saved replay-speed figures to {output_dir}")


if __name__ == "__main__":
    main()
