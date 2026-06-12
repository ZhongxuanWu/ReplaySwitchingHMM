#!/usr/bin/env python3
"""Plot absolute MAP residual quantiles between Bayesian and switching-HMM decoding."""

from __future__ import annotations

import csv
import os
import pickle
import sys
from collections import defaultdict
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

import matplotlib.patheffects as pe  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from Figure_example_events import STATE_COLORS  # noqa: E402
from Process_agg_artifacts import SESSION_CONFIG, STATE_ORDER  # noqa: E402
from Process_classify_ripples import (  # noqa: E402
    DD_LABEL,
    STATIONARY_LABEL,
    UNCLASSIFIED_LABEL,
    UNIFORM_LABEL,
)


AGGREGATE_FILENAME = "hybrid_drift_diffusion_by_brain_state.pkl"
BAYES_FILENAME = "bayesian_position_posteriors_by_brain_state.pkl"
OUTPUT_DIRNAME = "residual_analysis"
SUMMARY_FILENAME = "map_residual_quantiles.tsv"
FIGURE_BASENAME = "map_residual_quantiles"
FIGURE_OUTPUT_FORMATS = ("png", "svg")
RNG_SEED = 20260501

DYNAMIC_ORDER = (DD_LABEL, UNIFORM_LABEL, STATIONARY_LABEL, UNCLASSIFIED_LABEL)
DYNAMIC_TITLES = {
    DD_LABEL: "Drift-diffusion",
    UNIFORM_LABEL: "Uniform",
    STATIONARY_LABEL: "Stationary",
    UNCLASSIFIED_LABEL: "No class",
}
DYNAMIC_COLORS = {
    DD_LABEL: STATE_COLORS["driftdiffusion1"],
    UNIFORM_LABEL: STATE_COLORS["fragmented"],
    STATIONARY_LABEL: STATE_COLORS["stationary"],
    UNCLASSIFIED_LABEL: STATE_COLORS["unclass"],
}
STATE_TITLES = {
    "pre": "Pre-sleep",
    "awake": "Awake",
    "post": "Post-sleep",
}
QUANTILE_LEVELS = np.arange(0, 105, 5, dtype=float) / 100.0
SHUFFLE_COLOR = "0.70"

ResidualMap = dict[tuple[str, str], np.ndarray]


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


def _ordered_session_ids(*artifacts: dict[str, Any]) -> list[str]:
    session_sets = [set(artifact) for artifact in artifacts]
    common_sessions = set.intersection(*session_sets)
    configured = [session_id for session_id in SESSION_CONFIG if session_id in common_sessions]
    extras = sorted(common_sessions.difference(configured))
    return configured + extras


def _normalize_rows(posterior: np.ndarray) -> np.ndarray:
    posterior = np.asarray(posterior, dtype=np.float64)
    if posterior.ndim != 2:
        raise ValueError(f"Expected posterior shape (T, X), got {posterior.shape}")
    if not np.all(np.isfinite(posterior)):
        raise ValueError("Posterior contains non-finite values")
    denom = posterior.sum(axis=1, keepdims=True)
    return posterior / np.maximum(denom, np.finfo(np.float64).tiny)


def _position_marginal(acausal_posterior: np.ndarray) -> np.ndarray:
    posterior = np.asarray(acausal_posterior, dtype=np.float64)
    if posterior.ndim < 3:
        raise ValueError(
            "Expected HMM posterior with time, dynamics, and position axes, "
            f"got {posterior.shape}"
        )
    if posterior.shape[1] != len(DYNAMIC_ORDER) - 1:
        raise ValueError(
            f"Expected HMM dynamics axis of size 3, got posterior shape {posterior.shape}"
        )
    if not np.all(np.isfinite(posterior)):
        raise ValueError("HMM posterior contains non-finite values")

    marginal = posterior.sum(axis=1)
    if marginal.ndim > 2:
        marginal = marginal.sum(axis=tuple(range(2, marginal.ndim)))
    return _normalize_rows(marginal)


def _validate_event_inputs(
    session_id: str,
    state_name: str,
    ripple_index: int,
    hmm_position: np.ndarray,
    bayes_position: np.ndarray,
    labels: np.ndarray,
) -> None:
    if hmm_position.shape != bayes_position.shape:
        raise ValueError(
            f"{session_id}/{state_name}/{ripple_index}: posterior shapes do not match: "
            f"HMM={hmm_position.shape}, Bayesian={bayes_position.shape}"
        )
    if labels.shape != (hmm_position.shape[0],):
        raise ValueError(
            f"{session_id}/{state_name}/{ripple_index}: dynamic labels shape {labels.shape} "
            f"does not match posterior time bins {hmm_position.shape[0]}"
        )
    unknown = set(np.unique(labels)).difference(DYNAMIC_ORDER)
    if unknown:
        raise KeyError(
            f"{session_id}/{state_name}/{ripple_index}: unknown dynamic labels "
            f"{sorted(str(label) for label in unknown)}"
        )


def _permuted_without_self(indices: np.ndarray, rng: np.random.Generator) -> np.ndarray | None:
    indices = np.asarray(indices, dtype=np.int64)
    if indices.size < 2:
        return None
    for _ in range(20):
        permuted = indices[rng.permutation(indices.size)]
        if not np.any(permuted == indices):
            return permuted
    return np.roll(indices, 1)


def collect_map_residuals(
    aggregate: dict[str, Any],
    bayes: dict[str, Any],
    rng: np.random.Generator,
) -> tuple[ResidualMap, ResidualMap]:
    """Return real and shuffled absolute MAP residuals in centimeters."""

    real: dict[tuple[str, str], list[np.ndarray]] = defaultdict(list)
    shuffle: dict[tuple[str, str], list[np.ndarray]] = defaultdict(list)

    for session_id in _ordered_session_ids(aggregate, bayes):
        aggregate_session = aggregate[session_id]
        bayes_session = bayes[session_id]
        position_window = float(
            aggregate_session.get("meta", {}).get(
                "position_window",
                bayes_session.get("meta", {}).get("position_window", 0.02),
            )
        )
        position_scale_cm = position_window * 100.0

        for state_name in STATE_ORDER:
            aggregate_state = aggregate_session[state_name]
            bayes_state = bayes_session[state_name]
            acausal_posteriors = aggregate_state["acausal_posteriors"]
            bayesian_posteriors = bayes_state["position_posteriors"]
            dynamic_categories = aggregate_state["dynamic_categories"]

            if not (
                len(acausal_posteriors)
                == len(bayesian_posteriors)
                == len(dynamic_categories)
            ):
                raise ValueError(
                    f"{session_id}/{state_name}: artifact lengths differ: "
                    f"acausal={len(acausal_posteriors)}, "
                    f"bayesian={len(bayesian_posteriors)}, "
                    f"labels={len(dynamic_categories)}"
                )
            if not acausal_posteriors:
                continue

            hmm_map_parts: list[np.ndarray] = []
            bayes_map_parts: list[np.ndarray] = []
            label_parts: list[np.ndarray] = []

            for ripple_index, (acausal_posterior, bayesian_posterior, labels_raw) in enumerate(
                zip(acausal_posteriors, bayesian_posteriors, dynamic_categories)
            ):
                hmm_position = _position_marginal(acausal_posterior)
                bayes_position = _normalize_rows(bayesian_posterior)
                labels = np.asarray(labels_raw, dtype=str)
                _validate_event_inputs(
                    session_id,
                    state_name,
                    ripple_index,
                    hmm_position,
                    bayes_position,
                    labels,
                )

                hmm_map = np.argmax(hmm_position, axis=1).astype(np.int64, copy=False)
                bayes_map = np.argmax(bayes_position, axis=1).astype(np.int64, copy=False)
                residual_cm = np.abs(bayes_map - hmm_map).astype(np.float64) * position_scale_cm

                for dynamic_label in DYNAMIC_ORDER:
                    mask = labels == dynamic_label
                    if np.any(mask):
                        real[(state_name, dynamic_label)].append(residual_cm[mask])

                hmm_map_parts.append(hmm_map)
                bayes_map_parts.append(bayes_map)
                label_parts.append(labels)

            hmm_map_all = np.concatenate(hmm_map_parts)
            bayes_map_all = np.concatenate(bayes_map_parts)
            labels_all = np.concatenate(label_parts)
            for dynamic_label in DYNAMIC_ORDER:
                indices = np.flatnonzero(labels_all == dynamic_label)
                permuted = _permuted_without_self(indices, rng)
                if permuted is None:
                    continue
                shuffled_residual_cm = np.abs(
                    bayes_map_all[permuted] - hmm_map_all[indices]
                ).astype(np.float64) * position_scale_cm
                shuffle[(state_name, dynamic_label)].append(shuffled_residual_cm)

    real_arrays = {
        key: np.concatenate(values)
        for key, values in real.items()
        if values
    }
    shuffle_arrays = {
        key: np.concatenate(values)
        for key, values in shuffle.items()
        if values
    }
    return real_arrays, shuffle_arrays


def _quantiles(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    if values.size == 0:
        return np.full(QUANTILE_LEVELS.shape, np.nan, dtype=np.float64)
    return np.quantile(values, QUANTILE_LEVELS)


def build_quantile_table(real: ResidualMap, shuffle: ResidualMap) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for dataset_name, residuals in (("real", real), ("shuffle", shuffle)):
        for state_name in STATE_ORDER:
            for dynamic_label in DYNAMIC_ORDER:
                values = residuals.get((state_name, dynamic_label), np.empty(0))
                quantiles = _quantiles(values)
                row: dict[str, Any] = {
                    "dataset": dataset_name,
                    "brain_state": state_name,
                    "dynamic_class": dynamic_label,
                    "n_time_bins": int(values.size),
                }
                for level, value in zip(QUANTILE_LEVELS, quantiles):
                    row[f"q{int(round(level * 100)):02d}_cm"] = float(value)
                rows.append(row)
    return rows


def save_quantile_table(rows: list[dict[str, Any]], path: Path) -> None:
    fieldnames = [
        "dataset",
        "brain_state",
        "dynamic_class",
        "n_time_bins",
        *[f"q{int(round(level * 100)):02d}_cm" for level in QUANTILE_LEVELS],
    ]
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, delimiter="\t")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _cell_quantile_values(
    rows: list[dict[str, Any]],
    dataset: str,
    state_name: str,
    dynamic_label: str,
) -> np.ndarray:
    for row in rows:
        if (
            row["dataset"] == dataset
            and row["brain_state"] == state_name
            and row["dynamic_class"] == dynamic_label
        ):
            return np.asarray(
                [row[f"q{int(round(level * 100)):02d}_cm"] for level in QUANTILE_LEVELS],
                dtype=float,
            )
    return np.full(QUANTILE_LEVELS.shape, np.nan, dtype=float)


def _line_path_effects(dynamic_label: str) -> list[Any] | None:
    if dynamic_label != UNCLASSIFIED_LABEL:
        return None
    return [pe.Stroke(linewidth=6.0, foreground="0.10"), pe.Normal()]


def plot_quantiles(rows: list[dict[str, Any]], output_dir: Path) -> None:
    quantile_percent = QUANTILE_LEVELS * 100.0
    all_values = np.asarray(
        [
            row[f"q{int(round(level * 100)):02d}_cm"]
            for row in rows
            for level in QUANTILE_LEVELS
        ],
        dtype=float,
    )
    finite_values = all_values[np.isfinite(all_values)]
    if finite_values.size == 0:
        raise ValueError("No finite quantiles available for plotting")
    y_limit = max(20.0, float(np.ceil(np.max(np.abs(finite_values)) / 10.0) * 10.0))

    fig, axes = plt.subplots(
        len(STATE_ORDER),
        len(DYNAMIC_ORDER),
        figsize=(22, 13),
        sharex=False,
        sharey=False,
        constrained_layout=True,
    )

    for row_index, state_name in enumerate(STATE_ORDER):
        for col_index, dynamic_label in enumerate(DYNAMIC_ORDER):
            ax = axes[row_index, col_index]
            real_quantiles = _cell_quantile_values(rows, "real", state_name, dynamic_label)
            shuffle_quantiles = _cell_quantile_values(rows, "shuffle", state_name, dynamic_label)

            # ax.axhline(0.0, color="0.85", linewidth=2.0, zorder=0)
            ax.plot(
                quantile_percent,
                shuffle_quantiles,
                color=SHUFFLE_COLOR,
                linestyle="--",
                marker="o",
                markersize=6,
                linewidth=3.0,
                label="Shuffle",
                zorder=1,
            )
            line, = ax.plot(
                quantile_percent,
                real_quantiles,
                color=DYNAMIC_COLORS[dynamic_label],
                marker="o",
                markerfacecolor=DYNAMIC_COLORS[dynamic_label],
                markeredgecolor="0.30" if dynamic_label == UNCLASSIFIED_LABEL else DYNAMIC_COLORS[dynamic_label],
                markersize=6,
                linewidth=3.0,
                label="Real",
                zorder=2,
            )
            effects = _line_path_effects(dynamic_label)
            if effects is not None:
                line.set_path_effects(effects)

            ax.set_ylim(0, 185)
            ax.set_yticks([0, 60, 120, 180])
            ax.set_yticklabels([0, 60, 120, 180])
            ax.set_xticks([0, 25, 50, 75, 100])
            ax.set_ylabel("Residual (cm)")
            if row_index == 0:
                ax.set_title(DYNAMIC_TITLES[dynamic_label])
            if row_index == len(STATE_ORDER) - 1:
                ax.set_xlabel("Quantile (%)")
            ax.set_aspect(1.0 / ax.get_data_ratio(), adjustable="box")

    # legend_handles = [
    #     Line2D([0], [0], color="black", marker="o", linewidth=3.0, label="Real"),
    #     Line2D([0], [0], color=SHUFFLE_COLOR, marker="0", linestyle="--", linewidth=3.0, label="Shuffle"),
    # ]
    # fig.legend(
    #     handles=legend_handles,
    #     loc="upper center",
    #     ncol=2,
    #     bbox_to_anchor=(0.5, 1.04),
    #     frameon=False,
    # )

    output_stem = output_dir / FIGURE_BASENAME
    for suffix in FIGURE_OUTPUT_FORMATS:
        fig.savefig(f"{output_stem}.{suffix}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    artifact_dir = SCRIPT_DIR / "artifacts"
    output_dir = SCRIPT_DIR / OUTPUT_DIRNAME
    output_dir.mkdir(parents=True, exist_ok=True)

    aggregate = _load_artifact(artifact_dir / AGGREGATE_FILENAME)
    bayes = _load_artifact(artifact_dir / BAYES_FILENAME)
    rng = np.random.default_rng(RNG_SEED)

    real, shuffle = collect_map_residuals(aggregate, bayes, rng)
    rows = build_quantile_table(real, shuffle)
    summary_path = output_dir / SUMMARY_FILENAME
    save_quantile_table(rows, summary_path)
    plot_quantiles(rows, output_dir)

    print(f"Saved MAP residual quantiles to {summary_path}")
    print(f"Saved MAP residual figures to {output_dir}")


if __name__ == "__main__":
    main()
