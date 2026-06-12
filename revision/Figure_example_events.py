#!/usr/bin/env python3
"""Plot example SWR events with spike rasters and decoded posteriors."""

from __future__ import annotations

import os
import pickle
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import matplotlib as mpl  # noqa: E402

mpl.use("Agg")
MPL_RC_PATH = REPO_ROOT / "matplotlibrc"
if MPL_RC_PATH.exists():
    mpl.rc_file(MPL_RC_PATH)

import matplotlib.pyplot as plt  # noqa: E402

from Process_agg_artifacts import SESSION_CONFIG, STATE_ORDER  # noqa: E402


AGGREGATE_FILENAME = "hybrid_drift_diffusion_by_brain_state.pkl"
BAYES_FILENAME = "bayesian_position_posteriors_by_brain_state.pkl"
OUTPUT_DIRNAME = "example_events"
FIGURE_OUTPUT_FORMATS = ("png", "svg")

DD_IDS = (
    ("rat1_linear3", 3885),
    ("rat1_linear3", 3023),
    ("rat1_linear3", 3886),
    ("rat1_linear1", 1958),
    ("rat1_linear1", 2288),
    ("rat1_linear1", 2311),
    ("rat1_linear1", 2331),
)
SPEED_IDS = (
    ("rat1_linear3", 3780),
    ("rat1_linear3", 3767),
    ("rat1_linear3", 3892),
    ("rat1_linear3", 3215),
    ("rat1_linear3", 3855),
    ("rat1_linear3", 3608),
)
ST_IDS = (
    ("rat1_linear4", 1906),
    ("rat1_linear4", 2856),
    ("rat5_linear4", 2460),
    ("rat1_linear4", 4727),
    ("rat1_linear1", 654),
    ("rat1_linear4", 4507),
    ("rat5_linear4", 2855),
    ("rat5_linear4", 1855),
    ("rat1_linear3", 1558),
    ("rat5_linear3", 2261),
)
FR_IDS = (
    ("rat2_linear1", 995),
    ("rat1_linear1", 1281),
    ("rat5_linear3", 2293),
    ("rat1_linear1", 1452),
    ("rat1_linear2", 1681),
    ("rat1_linear3", 3910),
    ("rat1_linear3", 1927),
    ("rat1_linear2", 1517),
    ("rat1_linear4", 3348),
)
UN_IDS = (
    ("rat5_linear4", 1498),
    ("rat5_linear4", 2174),
    ("rat5_linear4", 2172),
    ("rat1_linear3", 1817),
    ("rat1_linear4", 844),
    ("rat1_linear4", 3005),
    ("rat5_linear4", 2483),
    ("rat5_linear4", 2932),
    ("rat1_linear1", 808),
    ("rat5_linear4", 1626),
    ("rat5_linear3", 1429),
    ("rat1_linear4", 2627),
    ("rat1_linear4", 1249),
    ("rat1_linear4", 2917),
    ("rat1_linear4", 862),
)
DRIFT_2_3_MPERS = (
    ("rat1_linear3", 2721),
    ("rat1_linear3", 1778),
    ("rat1_linear3", 2748),
    ("rat2_linear1", 786),
    ("rat5_linear4", 1418),
    ("rat2_linear2", 1279),
    ("rat1_linear3", 1014),
    ("rat2_linear2", 1174),
    ("rat2_linear1", 858),
    ("rat2_linear1", 698),
)
EVENT_IDS: tuple[tuple[str, int], ...] = DRIFT_2_3_MPERS

CLASSIFICATION_THRESHOLD = 0.7
POSTERIOR_VMIN = 0.0
POSTERIOR_VMAX = 0.2
RASTER_MARKER_SIZE = 160
RASTER_LINEWIDTH = 4
FIGURE_SIZE = (7, 13)
TRACK_LENGTH_M = 1.8

STATE_COLORS = {
    "driftdiffusion1": "#00CD9E",
    "fragmented": "#666666",
    "stationary": "#FFAB3F",
    "fragmented_driftdiffusion": "white",
    "unclass": "white",
}
STATE_LABELS = {
    "driftdiffusion1": "DD.",
    "fragmented": "Uni.",
    "stationary": "St.",
}


@dataclass(frozen=True)
class EventData:
    session_id: str
    global_index: int
    state_name: str
    local_index: int
    spike_train: np.ndarray
    bayesian_posterior: np.ndarray
    dynamics_posterior: np.ndarray
    position_posterior: np.ndarray
    time_window: float
    position_window: float
    fitted_lambda: float
    fitted_sigma: float


def _load_pickle(path: Path) -> Any:
    if not path.exists():
        raise FileNotFoundError(f"Missing required artifact: {path}")
    with path.open("rb") as handle:
        return pickle.load(handle)


def _load_artifact(path: Path) -> dict[str, Any]:
    loaded = _load_pickle(path)
    if not isinstance(loaded, dict):
        raise TypeError(f"{path}: expected dict, got {type(loaded).__name__}")
    payload = loaded.get("payload", loaded)
    if not isinstance(payload, dict):
        raise TypeError(f"{path}: expected payload dict, got {type(payload).__name__}")
    return payload


def _session_index_to_state_local(session_id: str, global_index: int) -> tuple[str, int]:
    if session_id not in SESSION_CONFIG:
        raise KeyError(f"Unknown session in EVENT_IDS: {session_id}")
    if global_index < 0:
        raise ValueError(f"{session_id}: ripple index must be non-negative, got {global_index}")

    state_ranges = SESSION_CONFIG[session_id]["ranges"]
    for state_name in STATE_ORDER:
        local_offset = 0
        for start, end in state_ranges[state_name]:
            if start <= global_index < end:
                return state_name, local_offset + (global_index - start)
            local_offset += end - start

    total_count = sum(end - start for ranges in state_ranges.values() for start, end in ranges)
    raise IndexError(
        f"{session_id}: ripple index {global_index} is outside session range [0, {total_count})"
    )


def _as_2d_array(value: Any, label: str) -> np.ndarray:
    array = np.asarray(value)
    if array.ndim != 2:
        raise ValueError(f"{label}: expected 2D array, got shape {array.shape}")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{label}: array contains non-finite values")
    return array


def _marginalize_acausal_posterior(
    acausal_posterior: Any,
    label: str,
) -> tuple[np.ndarray, np.ndarray]:
    posterior = np.asarray(acausal_posterior)
    if posterior.ndim != 4:
        raise ValueError(f"{label}: expected acausal posterior shape (T, K, X, 1), got {posterior.shape}")
    if posterior.shape[1] != 3:
        raise ValueError(f"{label}: expected 3 dynamics states, got shape {posterior.shape}")
    if posterior.shape[-1] != 1:
        raise ValueError(f"{label}: expected final singleton axis, got shape {posterior.shape}")
    if not np.all(np.isfinite(posterior)):
        raise ValueError(f"{label}: acausal posterior contains non-finite values")

    dynamics_posterior = posterior.sum(axis=2)[:, :, 0]
    position_posterior = posterior.sum(axis=1)[:, :, 0]
    return dynamics_posterior, position_posterior


def _validate_event_shapes(event: EventData) -> None:
    n_time = event.spike_train.shape[0]
    n_position_bins = event.bayesian_posterior.shape[1]

    if event.bayesian_posterior.shape[0] != n_time:
        raise ValueError(
            f"{event.session_id}/{event.global_index}: bayesian posterior time bins "
            f"{event.bayesian_posterior.shape[0]} do not match spike train time bins {n_time}"
        )
    if event.dynamics_posterior.shape != (n_time, 3):
        raise ValueError(
            f"{event.session_id}/{event.global_index}: dynamics posterior shape "
            f"{event.dynamics_posterior.shape} does not match expected {(n_time, 3)}"
        )
    if event.position_posterior.shape != (n_time, n_position_bins):
        raise ValueError(
            f"{event.session_id}/{event.global_index}: acausal position posterior shape "
            f"{event.position_posterior.shape} does not match expected {(n_time, n_position_bins)}"
        )


def _load_event_data(
    aggregate: dict[str, Any],
    bayes: dict[str, Any],
    session_id: str,
    global_index: int,
) -> EventData:
    state_name, local_index = _session_index_to_state_local(session_id, global_index)
    event_label = f"{session_id}/{global_index} ({state_name}[{local_index}])"

    if session_id not in aggregate:
        raise KeyError(f"{event_label}: missing session in aggregate artifact")
    if session_id not in bayes:
        raise KeyError(f"{event_label}: missing session in Bayesian artifact")

    aggregate_session = aggregate[session_id]
    bayes_session = bayes[session_id]
    meta = aggregate_session["meta"]
    time_window = float(meta["time_window"])
    position_window = float(meta["position_window"])

    aggregate_state = aggregate_session[state_name]
    bayes_state = bayes_session[state_name]

    spike_trains = aggregate_state["spike_trains"]
    acausal_posteriors = aggregate_state["acausal_posteriors"]
    optim_results = np.asarray(aggregate_state["optim_results"])
    bayesian_posteriors = bayes_state["position_posteriors"]
    for name, seq in (
        ("spike_trains", spike_trains),
        ("acausal_posteriors", acausal_posteriors),
        ("position_posteriors", bayesian_posteriors),
    ):
        if local_index >= len(seq):
            raise IndexError(
                f"{event_label}: local index is outside {name} length {len(seq)}"
            )
    if optim_results.ndim != 2 or optim_results.shape[1] < 5:
        raise ValueError(
            f"{event_label}: expected optim_results shape (N, >=5), got {optim_results.shape}"
        )
    if local_index >= optim_results.shape[0]:
        raise IndexError(
            f"{event_label}: local index is outside optim_results length {optim_results.shape[0]}"
        )

    spike_train = _as_2d_array(spike_trains[local_index], f"{event_label}/spike_train")
    bayesian_posterior = _as_2d_array(
        bayesian_posteriors[local_index],
        f"{event_label}/bayesian_posterior",
    )
    dynamics_posterior, position_posterior = _marginalize_acausal_posterior(
        acausal_posteriors[local_index],
        f"{event_label}/acausal_posterior",
    )

    event = EventData(
        session_id=session_id,
        global_index=global_index,
        state_name=state_name,
        local_index=local_index,
        spike_train=spike_train,
        bayesian_posterior=bayesian_posterior,
        dynamics_posterior=dynamics_posterior,
        position_posterior=position_posterior,
        time_window=time_window,
        position_window=position_window,
        fitted_lambda=float(optim_results[local_index, 2]),
        fitted_sigma=float(optim_results[local_index, 4]),
    )
    _validate_event_shapes(event)
    return event


def _classify_dynamics(dynamics_posterior: np.ndarray) -> np.ndarray:
    labels = np.full(dynamics_posterior.shape[0], "unclass", dtype=object)
    dd_probs = dynamics_posterior[:, 0]
    uniform_probs = dynamics_posterior[:, 1]
    stationary_probs = dynamics_posterior[:, 2]

    labels[dd_probs >= CLASSIFICATION_THRESHOLD] = "driftdiffusion1"
    labels[uniform_probs >= CLASSIFICATION_THRESHOLD] = "fragmented"
    labels[stationary_probs >= CLASSIFICATION_THRESHOLD] = "stationary"

    unresolved = labels == "unclass"
    labels[unresolved & ((stationary_probs + dd_probs) >= CLASSIFICATION_THRESHOLD)] = "stationary"
    unresolved = labels == "unclass"
    labels[unresolved & ((uniform_probs + dd_probs) >= CLASSIFICATION_THRESHOLD)] = (
        "fragmented_driftdiffusion"
    )
    return labels


def _shade_dynamic_runs(ax: plt.Axes, labels: np.ndarray) -> None:
    if labels.size == 0:
        return

    start = 0
    current = labels[0]
    for time_index in range(1, labels.size + 1):
        if time_index == labels.size or labels[time_index] != current:
            ax.axvspan(
                start - 0.5,
                time_index - 0.5,
                color=STATE_COLORS[str(current)],
                alpha=0.3,
                linewidth=0,
                zorder=0,
            )
            if time_index < labels.size:
                current = labels[time_index]
            start = time_index


def _format_position_axis(ax: plt.Axes) -> None:
    ax.set_yticks([0, TRACK_LENGTH_M])
    ax.set_yticklabels(["0", f"{TRACK_LENGTH_M:.1f}"])
    ax.spines["top"].set_visible(True)
    ax.spines["right"].set_visible(True)


def _plot_position_posterior(
    fig: plt.Figure,
    ax: plt.Axes,
    posterior: np.ndarray,
    n_time: int,
) -> None:
    image = ax.imshow(
        posterior.T,
        aspect="auto",
        cmap="hot",
        origin="lower",
        extent=[-0.5, n_time - 0.5, 0, TRACK_LENGTH_M],
        vmin=POSTERIOR_VMIN,
        vmax=POSTERIOR_VMAX,
    )
    _format_position_axis(ax)
    # cbar = fig.colorbar(image, ax=ax, label="")
    # cbar.set_ticks([POSTERIOR_VMIN, POSTERIOR_VMAX])


def plot_event(event: EventData, output_dir: Path) -> None:
    n_time, n_neurons = event.spike_train.shape
    end_time_ms = int(round(n_time * event.time_window * 1000.0))

    fig, axes = plt.subplots(
        4,
        1,
        figsize=FIGURE_SIZE,
        constrained_layout=True,
        sharex=True,
        gridspec_kw={"height_ratios": [1.1, 1.2, 1.1, 1.2]},
    )

    spike_time_ind, neuron_ind = np.nonzero(event.spike_train)
    axes[0].scatter(
        spike_time_ind,
        neuron_ind,
        color="black",
        marker="|",
        s=RASTER_MARKER_SIZE,
        linewidth=RASTER_LINEWIDTH,
        zorder=1,
    )
    axes[0].set_ylim(-0.5, n_neurons - 0.5)
    axes[0].set_yticks([-0.5, n_neurons - 0.5])
    axes[0].set_yticklabels(["1", str(n_neurons)])
    axes[0].set_ylabel("Neuron")

    _plot_position_posterior(
        fig,
        axes[1],
        event.bayesian_posterior,
        n_time,
    )
    axes[1].set_ylabel("Position (m)")

    labels = _classify_dynamics(event.dynamics_posterior)
    _shade_dynamic_runs(axes[2], labels)
    time_bins = np.arange(n_time)
    axes[2].plot(
        time_bins,
        event.dynamics_posterior[:, 0],
        label=STATE_LABELS["driftdiffusion1"],
        color=STATE_COLORS["driftdiffusion1"],
        linewidth=2.5,
        linestyle="-",
        marker="o",
        markersize=7,
        zorder=1,
    )
    axes[2].plot(
        time_bins,
        event.dynamics_posterior[:, 2],
        label=STATE_LABELS["stationary"],
        color=STATE_COLORS["stationary"],
        linewidth=2.5,
        linestyle="-",
        marker="o",
        markersize=7,
        zorder=1,
    )
    axes[2].plot(
        time_bins,
        event.dynamics_posterior[:, 1],
        label=STATE_LABELS["fragmented"],
        color=STATE_COLORS["fragmented"],
        linewidth=2.5,
        linestyle="-",
        marker="o",
        markersize=7,
        zorder=1,
    )
    axes[2].set_ylim(-0.025, 1.03)
    axes[2].set_xlim(0, n_time)
    axes[2].set_yticks([-0.025, 1.03])
    axes[2].set_yticklabels(["0", "1"])
    axes[2].set_ylabel("State prob.")
    # axes[2].spines["top"].set_visible(True)
    # axes[2].spines["right"].set_visible(True)
    # axes[2].legend(loc="upper right", ncol=3, handlelength=1.0, columnspacing=0.8)

    _plot_position_posterior(
        fig,
        axes[3],
        event.position_posterior,
        n_time,
    )
    axes[3].set_ylabel("Position (m)")

    for ax in (axes[0], axes[1], axes[3]):
        ax.set_xlim(-0.5, n_time - 0.5)
    axes[-1].set_xticks([0, n_time - 1])
    axes[-1].set_xticklabels(["0", f"{end_time_ms} ms"])

    output_stem = output_dir / f"example_event_{event.session_id}_{event.global_index}"
    for suffix in FIGURE_OUTPUT_FORMATS:
        fig.savefig(f"{output_stem}.{suffix}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    artifact_dir = SCRIPT_DIR / "artifacts"
    aggregate = _load_artifact(artifact_dir / AGGREGATE_FILENAME)
    bayes = _load_artifact(artifact_dir / BAYES_FILENAME)

    output_dir = SCRIPT_DIR / OUTPUT_DIRNAME
    output_dir.mkdir(parents=True, exist_ok=True)

    for session_id, global_index in EVENT_IDS:
        event = _load_event_data(aggregate, bayes, session_id, global_index)
        plot_event(event, output_dir)
        print(
            f"Saved {event.session_id} ripple {event.global_index} "
            f"({event.state_name}[{event.local_index}]); "
            f"lambda={event.fitted_lambda:.6g}, sigma={event.fitted_sigma:.6g}"
        )

    print(f"Saved example event figures to {output_dir}")


if __name__ == "__main__":
    main()
