#!/usr/bin/env python3
"""Analyze real and shuffle dynamic durations by brain state."""

from __future__ import annotations

import os
import pickle
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Iterator

import numpy as np


os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import matplotlib as mpl  # noqa: E402

MPL_RC_PATH = REPO_ROOT / "matplotlibrc"
if MPL_RC_PATH.exists():
    mpl.rc_file(MPL_RC_PATH)

import matplotlib.colors as mcolors  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.ticker import FixedLocator, MaxNLocator  # noqa: E402
from mpl_toolkits.axes_grid1.inset_locator import inset_axes  # noqa: E402

from Process_agg_artifacts import SESSION_CONFIG, STATE_ORDER  # noqa: E402
from Process_classify_ripples import (  # noqa: E402
    DD_LABEL,
    STATIONARY_LABEL,
    UNCLASSIFIED_LABEL,
    UNIFORM_LABEL,
    posterior_to_bin_labels,
)

try:  # noqa: E402
    from tqdm import tqdm
except ImportError:  # pragma: no cover - convenience fallback
    tqdm = None


N_REPEATS = 120
THRESHOLDS = np.arange(0, 16, dtype=np.int64)
POSTERIOR_PATTERN = re.compile(r"^acausal_posteriors_(\d+)_(\d+)\.pkl$")

OUTPUT_DIRNAME = "shuffle_analysis"
SUMMARY_FILENAME = "dynamics_duration_summary.pkl"
AGGREGATE_FILENAME = "hybrid_drift_diffusion_by_brain_state.pkl"
FIGURE_OUTPUT_FORMATS = ("png", "svg")

SHUFFLE_CONTROLS = ("shuffle_timebin", "shuffle_neuron", "shuffle_placefields")
CONTROL_TITLES = {
    "shuffle_timebin": "Time-bin shuffle",
    "shuffle_neuron": "Neuron shuffle",
    "shuffle_placefields": "Place-field shuffle",
}
STATE_TITLES = {
    "pre": "Pre-sleep",
    "awake": "Awake",
    "post": "Post-sleep",
}
STATE_COLORS = {
    "pre": "#56B4E9",
    "awake": "#009E73",
    "post": "#D55E00",
}
DYNAMIC_LABELS = (DD_LABEL, STATIONARY_LABEL, UNIFORM_LABEL, UNCLASSIFIED_LABEL)
DYNAMIC_TITLES = {
    DD_LABEL: "Drift-diffusion",
    STATIONARY_LABEL: "Stationary",
    UNIFORM_LABEL: "Uniform",
    UNCLASSIFIED_LABEL: "No class",
}
DYNAMIC_FIGURE_STEMS = {
    DD_LABEL: "real_vs_shuffle_dd",
    STATIONARY_LABEL: "real_vs_shuffle_st",
    UNIFORM_LABEL: "real_vs_shuffle_fr",
}
DYNAMIC_DEFAULT_YLIMS = {
    DD_LABEL: 0.60,
    STATIONARY_LABEL: 0.85,
    UNIFORM_LABEL: 0.85,
}


@dataclass(frozen=True)
class SessionIndex:
    session_id: str
    total_count: int
    state_counts: dict[str, int]
    state_by_global_index: tuple[str, ...]
    pre_global_indices: np.ndarray
    nonpre_global_indices: np.ndarray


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


def _pval_to_stars(pval: float) -> str:
    if pval < 0.001:
        return "***"
    if pval < 0.01:
        return "**"
    if pval < 0.05:
        return "*"
    return ""


def _state_ranges_to_indices(ranges: list[tuple[int, int]]) -> np.ndarray:
    if not ranges:
        return np.empty(0, dtype=np.int64)
    return np.concatenate(
        [np.arange(start, end, dtype=np.int64) for start, end in ranges],
        axis=0,
    )


def _build_session_index(session_id: str) -> SessionIndex:
    config = SESSION_CONFIG[session_id]
    ranges_by_state = config["ranges"]
    state_counts = {
        state_name: int(sum(end - start for start, end in ranges_by_state[state_name]))
        for state_name in STATE_ORDER
    }
    total_count = int(sum(state_counts.values()))
    state_by_global_index: list[str | None] = [None] * total_count
    for state_name in STATE_ORDER:
        for start, end in ranges_by_state[state_name]:
            if not (0 <= start <= end <= total_count):
                raise ValueError(
                    f"{session_id}: invalid {state_name} range {(start, end)} "
                    f"for total {total_count}"
                )
            for global_index in range(start, end):
                if state_by_global_index[global_index] is not None:
                    raise ValueError(
                        f"{session_id}: global ripple {global_index} is assigned twice"
                    )
                state_by_global_index[global_index] = state_name

    missing = [idx for idx, state_name in enumerate(state_by_global_index) if state_name is None]
    if missing:
        raise ValueError(
            f"{session_id}: state ranges do not cover all ripples; first missing "
            f"indices are {missing[:5]}"
        )

    pre_global_indices = _state_ranges_to_indices(ranges_by_state["pre"])
    nonpre_global_indices = np.asarray(
        [
            global_index
            for global_index, state_name in enumerate(state_by_global_index)
            if state_name != "pre"
        ],
        dtype=np.int64,
    )
    return SessionIndex(
        session_id=session_id,
        total_count=total_count,
        state_counts=state_counts,
        state_by_global_index=tuple(str(state_name) for state_name in state_by_global_index),
        pre_global_indices=pre_global_indices,
        nonpre_global_indices=nonpre_global_indices,
    )


def _all_session_indices() -> dict[str, SessionIndex]:
    return {
        session_id: _build_session_index(session_id)
        for session_id in SESSION_CONFIG
    }


def _shuffle_dir(session_id: str, control_name: str) -> Path:
    if session_id == "rat1_linear1" and control_name in {"shuffle_timebin", "shuffle_neuron"}:
        return REPO_ROOT / "results2" / control_name
    return REPO_ROOT / "results0505" / session_id / control_name


def _posterior_chunks(inference_dir: Path) -> list[tuple[int, int, Path]]:
    chunks: list[tuple[int, int, Path]] = []
    if not inference_dir.exists():
        raise FileNotFoundError(f"{inference_dir}: missing inference directory")
    for path in inference_dir.iterdir():
        match = POSTERIOR_PATTERN.match(path.name)
        if match is None:
            continue
        chunks.append((int(match.group(1)), int(match.group(2)), path))
    if not chunks:
        raise FileNotFoundError(f"{inference_dir}: no acausal posterior chunks found")
    chunks.sort(key=lambda item: item[0])
    return chunks


def _validate_posterior_chunks(inference_dir: Path, expected_count: int) -> list[tuple[int, int, Path]]:
    chunks = _posterior_chunks(inference_dir)
    next_start = 0
    for start, end, path in chunks:
        if start != next_start:
            raise ValueError(f"{path}: chunk starts at {start}, expected {next_start}")
        if end <= start:
            raise ValueError(f"{path}: invalid chunk span {(start, end)}")
        next_start = end
    if next_start != expected_count:
        raise ValueError(
            f"{inference_dir}: posterior chunks stop at {next_start}, expected {expected_count}"
        )
    return chunks


def _iter_acausal_posteriors(
    inference_dir: Path,
    expected_count: int,
) -> Iterator[tuple[int, np.ndarray]]:
    chunks = _validate_posterior_chunks(inference_dir, expected_count)
    next_start = 0
    for start, end, path in chunks:
        if start != next_start:
            raise ValueError(f"{path}: chunk starts at {start}, expected {next_start}")
        payload = _load_pickle(path)
        if not isinstance(payload, list):
            raise TypeError(f"{path}: expected list, got {type(payload).__name__}")
        if len(payload) != end - start:
            raise ValueError(
                f"{path}: filename span {(start, end)} does not match payload "
                f"length {len(payload)}"
            )
        for offset, acausal_posterior in enumerate(payload):
            yield start + offset, acausal_posterior
        next_start = end
    if next_start != expected_count:
        raise ValueError(
            f"{inference_dir}: posterior chunks stop at {next_start}, expected {expected_count}"
        )


def _validate_shuffle_optim_results(
    control_dir: Path,
    control_name: str,
    session_index: SessionIndex,
) -> None:
    optim_path = control_dir / "optim_results_shuffled_120repeats.npz"
    if not optim_path.exists():
        raise FileNotFoundError(f"{optim_path}: missing shuffle optim results")

    with np.load(optim_path, allow_pickle=True) as loaded:
        if control_name == "shuffle_placefields":
            if "optim_results" not in loaded.files:
                raise KeyError(f"{optim_path}: missing optim_results")
            optim_results = loaded["optim_results"]
            expected_shape = (N_REPEATS, session_index.total_count, 5)
            if optim_results.shape != expected_shape:
                raise ValueError(
                    f"{optim_path}: expected optim_results shape {expected_shape}, "
                    f"got {optim_results.shape}"
                )
        else:
            for key in ("optim_results_pre", "optim_results_post"):
                if key not in loaded.files:
                    raise KeyError(f"{optim_path}: missing {key}")
            expected_pre = N_REPEATS * session_index.state_counts["pre"]
            expected_post = N_REPEATS * (
                session_index.total_count - session_index.state_counts["pre"]
            )
            optim_pre = loaded["optim_results_pre"]
            optim_post = loaded["optim_results_post"]
            if optim_pre.shape != (expected_pre, 5):
                raise ValueError(
                    f"{optim_path}: expected optim_results_pre shape "
                    f"{(expected_pre, 5)}, got {optim_pre.shape}"
                )
            if optim_post.shape != (expected_post, 5):
                raise ValueError(
                    f"{optim_path}: expected optim_results_post shape "
                    f"{(expected_post, 5)}, got {optim_post.shape}"
                )


def _validate_real_aggregate(
    aggregate: dict[str, Any],
    session_indices: dict[str, SessionIndex],
) -> None:
    expected_sessions = set(session_indices)
    if set(aggregate) != expected_sessions:
        missing = sorted(expected_sessions - set(aggregate))
        extra = sorted(set(aggregate) - expected_sessions)
        raise ValueError(f"real aggregate session mismatch; missing={missing}, extra={extra}")

    for session_id, session_index in session_indices.items():
        session_payload = aggregate[session_id]
        if not isinstance(session_payload, dict):
            raise TypeError(
                f"{session_id}: expected session payload dict, "
                f"got {type(session_payload).__name__}"
            )
        missing_states = [state_name for state_name in STATE_ORDER if state_name not in session_payload]
        if missing_states:
            raise ValueError(f"{session_id}: missing brain states {missing_states}")
        for state_name in STATE_ORDER:
            state_payload = session_payload[state_name]
            if not isinstance(state_payload, dict):
                raise TypeError(
                    f"{session_id}/{state_name}: expected dict, "
                    f"got {type(state_payload).__name__}"
                )
            for key in ("acausal_posteriors", "optim_results"):
                if key not in state_payload:
                    raise KeyError(f"{session_id}/{state_name}: missing {key}")
            acausal_posteriors = state_payload["acausal_posteriors"]
            optim_results = np.asarray(state_payload["optim_results"])
            expected_count = session_index.state_counts[state_name]
            if len(acausal_posteriors) != expected_count:
                raise ValueError(
                    f"{session_id}/{state_name}: expected {expected_count} real "
                    f"posteriors, got {len(acausal_posteriors)}"
                )
            if optim_results.shape != (expected_count, 5):
                raise ValueError(
                    f"{session_id}/{state_name}: expected optim_results shape "
                    f"{(expected_count, 5)}, got {optim_results.shape}"
                )


def validate_inputs(load_real: bool = True) -> dict[str, SessionIndex]:
    session_indices = _all_session_indices()

    if load_real:
        aggregate_path = SCRIPT_DIR / "artifacts" / AGGREGATE_FILENAME
        aggregate = _load_pickle(aggregate_path)
        if not isinstance(aggregate, dict):
            raise TypeError(
                f"{aggregate_path}: expected dict, got {type(aggregate).__name__}"
            )
        _validate_real_aggregate(aggregate, session_indices)

    for session_id, session_index in session_indices.items():
        expected_count = N_REPEATS * session_index.total_count
        for control_name in SHUFFLE_CONTROLS:
            control_dir = _shuffle_dir(session_id, control_name)
            _validate_shuffle_optim_results(control_dir, control_name, session_index)
            _validate_posterior_chunks(control_dir / "inference", expected_count)

    return session_indices


def _empty_real_exceed() -> dict[str, dict[str, np.ndarray]]:
    return {
        label: {
            state_name: np.zeros(THRESHOLDS.shape[0], dtype=np.int64)
            for state_name in STATE_ORDER
        }
        for label in DYNAMIC_LABELS
    }


def _empty_shuffle_exceed() -> dict[str, dict[str, dict[str, np.ndarray]]]:
    return {
        label: {
            control_name: {
                state_name: np.zeros((N_REPEATS, THRESHOLDS.shape[0]), dtype=np.int64)
                for state_name in STATE_ORDER
            }
            for control_name in SHUFFLE_CONTROLS
        }
        for label in DYNAMIC_LABELS
    }


def _empty_shuffle_denominators() -> dict[str, dict[str, np.ndarray]]:
    return {
        control_name: {
            state_name: np.zeros(N_REPEATS, dtype=np.int64)
            for state_name in STATE_ORDER
        }
        for control_name in SHUFFLE_CONTROLS
    }


def _duration_counts_from_labels(labels: np.ndarray) -> dict[str, int]:
    return {
        label: int(np.count_nonzero(labels == label))
        for label in DYNAMIC_LABELS
    }


def _update_real_counts(
    real_exceed: dict[str, dict[str, np.ndarray]],
    real_denominators: dict[str, int],
    acausal_posterior: np.ndarray,
    session_id: str,
    state_name: str,
    ripple_index: int,
) -> None:
    labels = posterior_to_bin_labels(
        acausal_posterior,
        session_id,
        state_name,
        ripple_index,
    )
    duration_counts = _duration_counts_from_labels(labels)
    for label in DYNAMIC_LABELS:
        real_exceed[label][state_name] += duration_counts[label] > THRESHOLDS
    real_denominators[state_name] += 1


def _map_shuffle_flat_index(
    flat_index: int,
    control_name: str,
    session_index: SessionIndex,
) -> tuple[int, int, str]:
    if control_name == "shuffle_placefields":
        repeat_index = flat_index // session_index.total_count
        global_index = flat_index % session_index.total_count
    else:
        pre_count = session_index.state_counts["pre"]
        pre_flat_count = N_REPEATS * pre_count
        if flat_index < pre_flat_count:
            if pre_count == 0:
                raise ValueError(f"{session_index.session_id}: invalid pre shuffle index")
            repeat_index = flat_index // pre_count
            pre_offset = flat_index % pre_count
            global_index = int(session_index.pre_global_indices[pre_offset])
        else:
            nonpre_count = session_index.total_count - pre_count
            nonpre_flat_index = flat_index - pre_flat_count
            if nonpre_count == 0:
                raise ValueError(f"{session_index.session_id}: invalid non-pre shuffle index")
            repeat_index = nonpre_flat_index // nonpre_count
            nonpre_offset = nonpre_flat_index % nonpre_count
            global_index = int(session_index.nonpre_global_indices[nonpre_offset])

    if not (0 <= repeat_index < N_REPEATS):
        raise ValueError(
            f"{session_index.session_id}/{control_name}: repeat {repeat_index} "
            f"out of bounds for flat index {flat_index}"
        )
    state_name = session_index.state_by_global_index[global_index]
    return int(repeat_index), int(global_index), state_name


def _compute_real_summary(
    aggregate: dict[str, Any],
    session_indices: dict[str, SessionIndex],
) -> tuple[dict[str, dict[str, np.ndarray]], dict[str, int]]:
    real_exceed = _empty_real_exceed()
    real_denominators = {state_name: 0 for state_name in STATE_ORDER}

    session_items = list(session_indices.items())
    for session_id, session_index in _progress(
        session_items,
        desc="Real posteriors",
        unit="session",
    ):
        for state_name in STATE_ORDER:
            acausal_posteriors = aggregate[session_id][state_name]["acausal_posteriors"]
            expected_count = session_index.state_counts[state_name]
            if len(acausal_posteriors) != expected_count:
                raise ValueError(
                    f"{session_id}/{state_name}: expected {expected_count} real "
                    f"posteriors, got {len(acausal_posteriors)}"
                )
            for ripple_index, acausal_posterior in enumerate(acausal_posteriors):
                _update_real_counts(
                    real_exceed,
                    real_denominators,
                    acausal_posterior,
                    session_id,
                    state_name,
                    ripple_index,
                )

    return real_exceed, real_denominators


def _compute_shuffle_summary(
    session_indices: dict[str, SessionIndex],
) -> tuple[dict[str, dict[str, dict[str, np.ndarray]]], dict[str, dict[str, np.ndarray]]]:
    shuffle_exceed = _empty_shuffle_exceed()
    shuffle_denominators = _empty_shuffle_denominators()

    work_items = [
        (session_id, control_name)
        for session_id in session_indices
        for control_name in SHUFFLE_CONTROLS
    ]
    for session_id, control_name in _progress(
        work_items,
        desc="Shuffle posteriors",
        unit="artifact",
    ):
        session_index = session_indices[session_id]
        control_dir = _shuffle_dir(session_id, control_name)
        expected_count = N_REPEATS * session_index.total_count
        _validate_shuffle_optim_results(control_dir, control_name, session_index)

        for flat_index, acausal_posterior in _iter_acausal_posteriors(
            control_dir / "inference",
            expected_count,
        ):
            repeat_index, global_index, state_name = _map_shuffle_flat_index(
                flat_index,
                control_name,
                session_index,
            )
            labels = posterior_to_bin_labels(
                acausal_posterior,
                session_id,
                state_name,
                global_index,
            )
            duration_counts = _duration_counts_from_labels(labels)
            for label in DYNAMIC_LABELS:
                shuffle_exceed[label][control_name][state_name][repeat_index] += (
                    duration_counts[label] > THRESHOLDS
                )
            shuffle_denominators[control_name][state_name][repeat_index] += 1

    return shuffle_exceed, shuffle_denominators


def _build_real_props(
    real_exceed: dict[str, dict[str, np.ndarray]],
    real_denominators: dict[str, int],
) -> dict[str, dict[str, np.ndarray]]:
    real_props: dict[str, dict[str, np.ndarray]] = {
        label: {} for label in DYNAMIC_LABELS
    }
    for label in DYNAMIC_LABELS:
        for state_name in STATE_ORDER:
            denominator = real_denominators[state_name]
            if denominator == 0:
                real_props[label][state_name] = np.full(THRESHOLDS.shape, np.nan)
            else:
                real_props[label][state_name] = (
                    real_exceed[label][state_name].astype(float) / denominator
                )
    return real_props


def _build_shuffle_props(
    shuffle_exceed: dict[str, dict[str, dict[str, np.ndarray]]],
    shuffle_denominators: dict[str, dict[str, np.ndarray]],
) -> dict[str, dict[str, dict[str, np.ndarray]]]:
    shuffle_props: dict[str, dict[str, dict[str, np.ndarray]]] = {
        label: {control_name: {} for control_name in SHUFFLE_CONTROLS}
        for label in DYNAMIC_LABELS
    }
    for label in DYNAMIC_LABELS:
        for control_name in SHUFFLE_CONTROLS:
            for state_name in STATE_ORDER:
                denominator = shuffle_denominators[control_name][state_name].astype(float)
                values = shuffle_exceed[label][control_name][state_name].astype(float)
                with np.errstate(divide="ignore", invalid="ignore"):
                    by_repeat = values / denominator[:, np.newaxis]
                by_repeat[denominator == 0, :] = np.nan
                shuffle_props[label][control_name][state_name] = by_repeat.T
    return shuffle_props


def _validate_shuffle_denominators(
    shuffle_denominators: dict[str, dict[str, np.ndarray]],
    session_indices: dict[str, SessionIndex],
) -> None:
    expected_by_state = {
        state_name: int(
            sum(session_index.state_counts[state_name] for session_index in session_indices.values())
        )
        for state_name in STATE_ORDER
    }
    for control_name in SHUFFLE_CONTROLS:
        for state_name in STATE_ORDER:
            observed = shuffle_denominators[control_name][state_name]
            expected = expected_by_state[state_name]
            if not np.all(observed == expected):
                raise ValueError(
                    f"{control_name}/{state_name}: expected every repeat to have "
                    f"{expected} ripples, got min={observed.min()} max={observed.max()}"
                )


def compute_summary() -> dict[str, Any]:
    session_indices = validate_inputs(load_real=False)
    aggregate_path = SCRIPT_DIR / "artifacts" / AGGREGATE_FILENAME
    aggregate = _load_pickle(aggregate_path)
    if not isinstance(aggregate, dict):
        raise TypeError(f"{aggregate_path}: expected dict, got {type(aggregate).__name__}")
    _validate_real_aggregate(aggregate, session_indices)

    real_exceed, real_denominators = _compute_real_summary(aggregate, session_indices)
    shuffle_exceed, shuffle_denominators = _compute_shuffle_summary(session_indices)
    _validate_shuffle_denominators(shuffle_denominators, session_indices)

    state_counts = {
        state_name: int(sum(index.state_counts[state_name] for index in session_indices.values()))
        for state_name in STATE_ORDER
    }
    metadata = {
        "source_real_artifact": str(aggregate_path.relative_to(REPO_ROOT)),
        "n_repeats": N_REPEATS,
        "thresholds": THRESHOLDS.copy(),
        "threshold_bin_ms": 10,
        "state_order": STATE_ORDER,
        "shuffle_controls": SHUFFLE_CONTROLS,
        "dynamic_labels": DYNAMIC_LABELS,
        "session_order": tuple(session_indices),
        "state_counts": state_counts,
    }
    return {
        "metadata": metadata,
        "real_denominators": real_denominators,
        "shuffle_denominators": shuffle_denominators,
        "real_props": _build_real_props(real_exceed, real_denominators),
        "shuffle_props": _build_shuffle_props(shuffle_exceed, shuffle_denominators),
    }


def _finite_max(*arrays: np.ndarray) -> float:
    maxima: list[float] = []
    for array in arrays:
        finite = np.asarray(array, dtype=float)
        finite = finite[np.isfinite(finite)]
        if finite.size:
            maxima.append(float(finite.max()))
    return max(maxima) if maxima else 0.0


def _dynamic_ylim(dynamic_label: str, real_curve: np.ndarray, shuffle_matrix: np.ndarray) -> tuple[float, float]:
    default_upper = DYNAMIC_DEFAULT_YLIMS[dynamic_label]
    observed_upper = _finite_max(real_curve, shuffle_matrix)
    upper = max(default_upper, observed_upper * 1.15)
    return 0.0, upper


def _format_main_axis(ax: plt.Axes, dynamic_label: str, real_curve: np.ndarray, shuffle_matrix: np.ndarray) -> None:
    ax.set_xlim(float(THRESHOLDS.min()) - 0.75, float(THRESHOLDS.max()) + 0.75)
    ax.set_xticks([0, 5, 10, 15])
    ax.set_xticklabels([0, 50, 100, 150])
    ax.set_ylim(*_dynamic_ylim(dynamic_label, real_curve, shuffle_matrix))
    ax.set_aspect(1.0 / ax.get_data_ratio(), adjustable='box')


def _format_inset_axis(ax: plt.Axes) -> None:
    ax.set_xlim([0, 15])
    ax.set_xticks([0, 5, 10, 15])
    ax.set_xticklabels([0, 50, 100, 150])
    ymin, ymax = ax.get_ylim()
    if ymin > 0 or ymax < 0:
        ax.set_ylim(min(ymin, 0.0), max(ymax, 0.0))
        ymin, ymax = ax.get_ylim()
    locator = MaxNLocator(nbins=3)
    ticks = locator.tick_values(ymin, ymax)
    ticks = np.unique(np.append(ticks, 0.0))
    ticks = ticks[(ticks >= ymin) & (ticks <= ymax)]
    ax.yaxis.set_major_locator(FixedLocator(ticks))
    ax.tick_params(axis="both", labelsize=14, width=3.0, length=8.0)
    for spine in ax.spines.values():
        spine.set_linewidth(3.0)
    ax.set_aspect(1.0 / ax.get_data_ratio(), adjustable='box')


def _plot_real_vs_shuffle(
    summary: dict[str, Any],
    dynamic_label: str,
    output_dir: Path,
) -> list[Path]:
    real_props = summary["real_props"][dynamic_label]
    shuffle_props = summary["shuffle_props"][dynamic_label]

    fig, axes = plt.subplots(
        len(STATE_ORDER),
        len(SHUFFLE_CONTROLS),
        figsize=(18, 15),
        sharex=False,
        sharey=False,
        constrained_layout=True,
    )
    for row_index, state_name in enumerate(STATE_ORDER):
        for col_index, control_name in enumerate(SHUFFLE_CONTROLS):
            ax = axes[row_index, col_index]
            real_curve = real_props[state_name]
            shuffle_matrix = shuffle_props[control_name][state_name]
            ax.plot(
                THRESHOLDS,
                real_curve,
                "-o",
                color=STATE_COLORS[state_name],
                linewidth=3.0,
                markersize=6,
                label="Real data",
                zorder=3,
            )
            violin_data = [
                shuffle_matrix[threshold_index, np.isfinite(shuffle_matrix[threshold_index])]
                for threshold_index in range(THRESHOLDS.shape[0])
            ]
            parts = ax.violinplot(
                dataset=violin_data,
                positions=THRESHOLDS,
                widths=0.5,
                showextrema=False,
                showmeans=False,
            )
            for body in parts["bodies"]:
                body.set_facecolor("gray")
                body.set_edgecolor("black")
                body.set_alpha(0.8)

            _, ymax = _dynamic_ylim(dynamic_label, real_curve, shuffle_matrix)
            for threshold_index, threshold in enumerate(THRESHOLDS):
                shuffle_values = shuffle_matrix[threshold_index]
                shuffle_values = shuffle_values[np.isfinite(shuffle_values)]
                if shuffle_values.size == 0 or not np.isfinite(real_curve[threshold_index]):
                    continue
                pval = float(np.mean(shuffle_values >= real_curve[threshold_index]))
                stars = _pval_to_stars(pval)
                if stars:
                    y_position = min(
                        ymax * 0.96,
                        float(real_curve[threshold_index]) + 0.035 * ymax,
                    )
                    ax.text(
                        threshold,
                        y_position,
                        stars,
                        ha="center",
                        va="bottom",
                        color="black",
                        fontsize=16,
                        fontweight="bold",
                    )

            _format_main_axis(ax, dynamic_label, real_curve, shuffle_matrix)
            if row_index == 0:
                ax.set_title(CONTROL_TITLES[control_name])
            if col_index == 0:
                ax.set_ylabel(f"{STATE_TITLES[state_name]} Proportion")
            if row_index == len(STATE_ORDER) - 1:
                ax.set_xlabel("Duration threshold (ms)")

            inset = inset_axes(
                ax,
                width="28%",
                height="28%",
                loc="upper right",
                bbox_to_anchor=(0.0, 0.0, 1.0, 1.0),
                bbox_transform=ax.transAxes,
                borderpad=0.7,
            )
            shuffle_mean = np.nanmean(shuffle_matrix, axis=1)
            inset.plot(
                THRESHOLDS,
                real_curve - shuffle_mean,
                color="0.50",# "#006400",
                linewidth=3.0,
            )
            _format_inset_axis(inset)

    real_handle = Line2D(
        [0],
        [0],
        color="black",
        marker="o",
        linewidth=3.0,
        label="Real data",
    )
    shuffle_handle = Patch(facecolor="gray", edgecolor="black", alpha=0.8, label="Shuffle")
    # axes[0, -1].legend(handles=[real_handle, shuffle_handle], loc="best")
    # fig.suptitle(f"{DYNAMIC_TITLES[dynamic_label]} duration: real vs shuffle")
    return _save_figure(fig, output_dir, DYNAMIC_FIGURE_STEMS[dynamic_label])


def _plot_shuffle_dd_by_brain_states(summary: dict[str, Any], output_dir: Path) -> list[Path]:
    shuffle_props = summary["shuffle_props"][DD_LABEL]
    fig, axes = plt.subplots(
        1,
        len(SHUFFLE_CONTROLS),
        figsize=(18, 5.8),
        sharex=False,
        sharey=False,
        constrained_layout=True,
    )
    for axis_index, control_name in enumerate(SHUFFLE_CONTROLS):
        ax = axes[axis_index]
        for state_name in STATE_ORDER:
            matrix = shuffle_props[control_name][state_name]
            color = STATE_COLORS[state_name]
            violin_data = [
                matrix[threshold_index, np.isfinite(matrix[threshold_index])]
                for threshold_index in range(THRESHOLDS.shape[0])
            ]
            parts = ax.violinplot(
                dataset=violin_data,
                positions=THRESHOLDS,
                widths=0.5,
                showextrema=False,
                showmeans=False,
            )
            rgb = mcolors.to_rgb(color)
            for body in parts["bodies"]:
                body.set_alpha(None)
                body.set_facecolor((rgb[0], rgb[1], rgb[2], 0.18))
                body.set_edgecolor((0, 0, 0, 0.75))
                body.set_linewidth(0.8)
            ax.plot(
                THRESHOLDS,
                np.nanmean(matrix, axis=1),
                color=color,
                marker="o",
                markersize=6,
                linewidth=3.0,
                zorder=10,
                label=STATE_TITLES[state_name],
            )

        ax.set_title(CONTROL_TITLES[control_name])
        ax.set_xlabel("Duration threshold (ms)")
        if axis_index == 0:
            ax.set_ylabel("Shuffle proportion")
        ax.set_xlim(float(THRESHOLDS.min()) - 0.75, float(THRESHOLDS.max()) + 0.75)
        ax.set_xticks([0, 5, 10, 15])
        ax.set_xticklabels([0, 50, 100, 150])
        observed_upper = _finite_max(
            *[shuffle_props[control_name][state_name] for state_name in STATE_ORDER]
        )
        # ax.set_ylim(0, max(DYNAMIC_DEFAULT_YLIMS[DD_LABEL], observed_upper * 1.15))
        ax.set_ylim(0, 0.22)
        ax.set_aspect(1.0 / ax.get_data_ratio(), adjustable='box')

    axes[-1].legend(loc="upper right")
    # fig.suptitle("Shuffle drift-diffusion duration by brain state")
    return _save_figure(fig, output_dir, "shuffle_dd_by_brain_states")


def _save_figure(fig: plt.Figure, output_dir: Path, stem: str) -> list[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    output_paths: list[Path] = []
    for suffix in FIGURE_OUTPUT_FORMATS:
        output_path = output_dir / f"{stem}.{suffix}"
        save_kwargs: dict[str, Any] = {"bbox_inches": "tight"}
        if suffix == "png":
            save_kwargs["dpi"] = 300
        fig.savefig(output_path, **save_kwargs)
        output_paths.append(output_path)
    plt.close(fig)
    return output_paths


def make_figures(summary: dict[str, Any], output_dir: Path) -> list[Path]:
    output_paths: list[Path] = []
    for dynamic_label in (DD_LABEL, STATIONARY_LABEL, UNIFORM_LABEL):
        output_paths.extend(_plot_real_vs_shuffle(summary, dynamic_label, output_dir))
    output_paths.extend(_plot_shuffle_dd_by_brain_states(summary, output_dir))
    return output_paths


def _summary_path(output_dir: Path) -> Path:
    return output_dir / SUMMARY_FILENAME


# Compute the compact duration summary from real and shuffle posteriors
if __name__ == "__main__" and 0:
    output_dir = SCRIPT_DIR / OUTPUT_DIRNAME
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = _summary_path(output_dir)

    summary = compute_summary()
    _save_pickle(summary_path, summary)
    print(f"Saved summary to {summary_path}")


# Visualize the summary
if __name__ == "__main__" and 1:
    output_dir = SCRIPT_DIR / OUTPUT_DIRNAME
    summary_path = _summary_path(output_dir)
    summary = _load_pickle(summary_path)
    output_paths = make_figures(summary, output_dir)
    for output_path in output_paths:
        print(f"Saved {output_path}")
