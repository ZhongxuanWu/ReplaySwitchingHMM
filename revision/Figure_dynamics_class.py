#!/usr/bin/env python3
"""Plot dynamic composition and duration by brain state."""

from __future__ import annotations

import os
import pickle
from collections import Counter
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib.pyplot as plt
import numpy as np

from Process_classify_ripples import (
    DD_LABEL,
    STATIONARY_LABEL,
    UNCLASSIFIED_LABEL,
    UNIFORM_LABEL,
    dynamic_labels_to_combo,
    posterior_to_bin_labels,
)


AGGREGATE_FILENAME = "hybrid_drift_diffusion_by_brain_state.pkl"
STATE_ORDER = ("pre", "awake", "post")
DURATION_CODES = (DD_LABEL, STATIONARY_LABEL, UNIFORM_LABEL, UNCLASSIFIED_LABEL)
DISPLAY_LABELS = {
    DD_LABEL: "Drift-diffusion",
    STATIONARY_LABEL: "Stationary",
    UNIFORM_LABEL: "Uniform",
    UNCLASSIFIED_LABEL: "No class",
}
UPSET_ROWS = (
    (DD_LABEL, DISPLAY_LABELS[DD_LABEL]),
    (STATIONARY_LABEL, DISPLAY_LABELS[STATIONARY_LABEL]),
    (UNIFORM_LABEL, DISPLAY_LABELS[UNIFORM_LABEL]),
    (UNCLASSIFIED_LABEL, DISPLAY_LABELS[UNCLASSIFIED_LABEL]),
)
COMBO_MIN_FRACTION = 0.01
BAR_ALPHA = 0.65


def _load_pickle(path: Path) -> Any:
    with path.open("rb") as handle:
        return pickle.load(handle)


def _load_aggregated_artifacts(path: Path) -> dict[str, Any]:
    aggregated = _load_pickle(path)
    if not isinstance(aggregated, dict):
        raise TypeError(f"{path}: expected dict, got {type(aggregated).__name__}")
    return aggregated


def _classify_acausal_posteriors(
    acausal_posteriors: list[np.ndarray],
    session_id: str,
    state_name: str,
    ripple_indices: np.ndarray | None = None,
) -> tuple[list[set[str]], list[np.ndarray]]:
    if not isinstance(acausal_posteriors, list):
        raise TypeError(
            f"{session_id}/{state_name}: acausal_posteriors must be a list, "
            f"got {type(acausal_posteriors).__name__}"
        )

    if ripple_indices is None:
        selected_indices = np.arange(len(acausal_posteriors), dtype=np.int64)
    else:
        selected_indices = np.asarray(ripple_indices)
        if selected_indices.ndim != 1:
            raise ValueError(
                f"{session_id}/{state_name}: ripple indices must be 1D, "
                f"got shape {selected_indices.shape}"
            )
        if not np.issubdtype(selected_indices.dtype, np.integer):
            raise TypeError(
                f"{session_id}/{state_name}: ripple indices must be integers, "
                f"got {selected_indices.dtype}"
            )
        if selected_indices.size > 0 and (
            np.any(selected_indices < 0) or np.any(selected_indices >= len(acausal_posteriors))
        ):
            raise ValueError(
                f"{session_id}/{state_name}: ripple indices out of bounds "
                f"for {len(acausal_posteriors)} posteriors"
            )

    combos: list[set[str]] = []
    dynamic_categories: list[np.ndarray] = []
    for ripple_index in selected_indices.tolist():
        ripple_index = int(ripple_index)
        labels = posterior_to_bin_labels(
            acausal_posteriors[ripple_index],
            session_id,
            state_name,
            ripple_index,
        )
        combos.append(dynamic_labels_to_combo(labels))
        dynamic_categories.append(labels)
    return combos, dynamic_categories


def _collect_state_dynamics_from_posteriors(
    aggregated: dict[str, Any],
    state_name: str,
) -> tuple[list[set[str]], list[np.ndarray]]:
    combos: list[set[str]] = []
    dynamic_categories: list[np.ndarray] = []
    for session_id, session_payload in aggregated.items():
        try:
            state_payload = session_payload[state_name]
            acausal_posteriors = state_payload["acausal_posteriors"]
        except KeyError as exc:
            raise KeyError(f"{session_id}/{state_name}: missing {exc.args[0]}") from exc

        state_combos, state_dynamic_categories = _classify_acausal_posteriors(
            acausal_posteriors,
            session_id,
            state_name,
        )
        combos.extend(state_combos)
        dynamic_categories.extend(state_dynamic_categories)
    return combos, dynamic_categories


def _combo_to_string(combo: set[str]) -> str:
    raw_order = {raw: idx for idx, (raw, _) in enumerate(UPSET_ROWS)}
    return "+".join(sorted(combo, key=lambda raw: raw_order.get(raw, len(raw_order)))) if combo else "none"


def _normalize_combo(combo: set[str]) -> set[str]:
    normalized = {"un" if raw == "fr_dd" else raw for raw in combo}
    unknown = normalized.difference(DISPLAY_LABELS)
    if unknown:
        raise KeyError(f"Unknown dynamic combo labels: {sorted(unknown)}")
    return normalized


def _normalize_dynamic_labels(labels: np.ndarray) -> np.ndarray:
    normalized = labels.copy()
    normalized[normalized == "fr_dd"] = "un"
    unknown = set(np.unique(normalized)).difference(DISPLAY_LABELS)
    if unknown:
        raise KeyError(f"Unknown dynamic labels: {sorted(unknown)}")
    return normalized


def _build_upset_counts(
    combos: list[set[str]],
    min_fraction: float = COMBO_MIN_FRACTION,
) -> tuple[list[str], np.ndarray, np.ndarray, np.ndarray]:
    if not combos:
        raise ValueError("No dynamic combo entries available for plotting")

    normalized_combos = [_normalize_combo(combo) for combo in combos]
    combo_strings = [_combo_to_string(combo) for combo in normalized_combos]
    n_events = len(combo_strings)
    counts = Counter(combo_strings)
    filtered = [
        (label, count)
        for label, count in counts.items()
        if count / n_events > min_fraction
    ]
    if not filtered:
        filtered = counts.most_common(1)
    filtered.sort(key=lambda item: (-item[1], item[0]))

    combo_labels = [label for label, _ in filtered]
    combo_percent = np.array([count / n_events * 100 for _, count in filtered], dtype=float)

    presence = np.zeros((len(combo_labels), len(UPSET_ROWS)), dtype=bool)
    raw_to_row = {raw: idx for idx, (raw, _) in enumerate(UPSET_ROWS)}
    for combo_index, combo_label in enumerate(combo_labels):
        if combo_label == "none":
            continue
        for raw in combo_label.split("+"):
            if raw not in raw_to_row:
                raise KeyError(f"Unknown dynamic combo label: {raw}")
            presence[combo_index, raw_to_row[raw]] = True

    marginal_counts = Counter()
    for combo in normalized_combos:
        for raw in combo:
            if raw not in raw_to_row:
                raise KeyError(f"Unknown dynamic combo label: {raw}")
            marginal_counts[raw] += 1
    marginal_percent = np.array(
        [marginal_counts[raw] / n_events * 100 for raw, _ in UPSET_ROWS],
        dtype=float,
    )
    return combo_labels, combo_percent, presence, marginal_percent


def _plot_upset(combos: list[set[str]], output_dir: Path) -> None:
    _, combo_percent, presence, marginal_percent = _build_upset_counts(combos)
    y = np.arange(len(UPSET_ROWS))
    x = np.arange(len(combo_percent))

    fig = plt.figure(figsize=(18, 7), constrained_layout=True)
    gs = fig.add_gridspec(
        2,
        2,
        width_ratios=[1, 3],
        height_ratios=[1, 3],
        wspace=0.02,
        hspace=0.05,
    )

    ax_left = fig.add_subplot(gs[1, 0])
    ax_left.barh(y, marginal_percent, color="black", alpha=BAR_ALPHA)
    ax_left.invert_yaxis()
    ax_left.invert_xaxis()
    ax_left.set_yticks(y)
    ax_left.set_yticklabels([label for _, label in UPSET_ROWS])
    ax_left.set_xlabel("% of Category")
    ax_left.tick_params(axis="y", which="both", left=False, labelleft=False)
    for spine in ("top", "right", "left"):
        ax_left.spines[spine].set_visible(False)

    ax_matrix = fig.add_subplot(gs[1, 1], sharey=ax_left)
    for combo_index in x:
        ax_matrix.scatter(
            [combo_index] * len(y),
            y,
            marker="o",
            facecolors="none",
            edgecolors="lightgrey",
            s=180,
            zorder=1,
        )
        present_rows = np.where(presence[combo_index])[0]
        ax_matrix.scatter(
            [combo_index] * len(present_rows),
            present_rows,
            marker="o",
            color="gray",
            s=180,
            zorder=3,
        )
        if len(present_rows) > 1:
            ax_matrix.vlines(
                combo_index,
                present_rows.min(),
                present_rows.max(),
                linewidth=3,
                color="gray",
                zorder=2,
            )
    ax_matrix.set_xticks([])
    ax_matrix.set_yticks(y)
    ax_matrix.set_yticklabels([label for _, label in UPSET_ROWS])
    ax_matrix.yaxis.tick_right()
    ax_matrix.tick_params(axis="y", left=False, right=False, labelleft=False, labelright=True)
    for spine in ("top", "bottom"):
        ax_matrix.spines[spine].set_visible(False)

    ax_top = fig.add_subplot(gs[0, 1], sharex=ax_matrix)
    ax_top.bar(x, combo_percent, color="black", alpha=BAR_ALPHA)
    ax_top.set_xticks([])
    ax_top.set_ylabel("% of Ripples")
    ymax = combo_percent.max() if combo_percent.size else 0.0
    ax_top.set_ylim(0, ymax * 1.1 if ymax > 0 else 1.0)

    for ext in ("png", "svg"):
        save_kwargs = {"dpi": 300} if ext == "png" else {}
        fig.savefig(output_dir / f"dynamic_category.{ext}", **save_kwargs)
    plt.close(fig)


def _plot_duration(dynamic_categories: list[np.ndarray], output_dir: Path) -> None:
    counts = Counter()
    total_bins = 0
    for labels in dynamic_categories:
        normalized_labels = _normalize_dynamic_labels(labels)
        counts.update(normalized_labels.tolist())
        total_bins += len(normalized_labels)
    if total_bins == 0:
        raise ValueError("No dynamic label entries available for plotting")

    dynamics_frac = np.array(
        [counts[code] / total_bins for code in DURATION_CODES],
        dtype=float,
    )

    fig, ax = plt.subplots(1, 1, figsize=(6, 7), constrained_layout=True)
    ax.bar(np.arange(len(DURATION_CODES)), dynamics_frac, color="black", alpha=BAR_ALPHA)
    ax.set_xticks(np.arange(len(DURATION_CODES)))
    ax.set_xticklabels(
        [DISPLAY_LABELS[code] for code in DURATION_CODES],
        rotation=45,
        ha="right",
        rotation_mode="anchor",
    )
    ax.set_ylabel("% of time")
    ax.set_aspect(1.0 / ax.get_data_ratio(), adjustable='box')

    for ext in ("png", "svg"):
        save_kwargs = {"dpi": 300} if ext == "png" else {}
        fig.savefig(output_dir / f"dynamic_duration.{ext}", **save_kwargs)
    plt.close(fig)


def main() -> None:
    script_dir = Path(__file__).resolve().parent
    aggregate_path = script_dir / "artifacts" / AGGREGATE_FILENAME
    output_root = script_dir / "dynamics_class"
    output_root.mkdir(parents=True, exist_ok=True)

    aggregated = _load_aggregated_artifacts(aggregate_path)
    for state_name in STATE_ORDER:
        state_output_dir = output_root / state_name
        state_output_dir.mkdir(parents=True, exist_ok=True)

        combos, dynamic_categories = _collect_state_dynamics_from_posteriors(
            aggregated,
            state_name,
        )
        _plot_upset(combos, state_output_dir)
        _plot_duration(dynamic_categories, state_output_dir)

        print(
            f"{state_name}: saved {len(combos)} ripples and "
            f"{sum(len(labels) for labels in dynamic_categories)} time bins "
            f"to {state_output_dir}"
        )


if __name__ == "__main__":
    main()
