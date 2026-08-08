#!/usr/bin/env python3
"""Classify all committed partial-decode chunks and plot dynamics by state.

The decoder writes a posterior pickle and then a fit checkpoint using atomic
renames.  This driver snapshots the names that are present at startup and only
uses matching, validated pairs in the contiguous prefix beginning at event
zero.  Consequently it is safe to run while decoding continues: a single
unpaired trailing artifact is reported and ignored, and chunks committed after
the snapshot are left for the next invocation.

This file intentionally contains its own artifact validation, brain-state
assignment, dynamics classification, aggregation, and plotting logic.  It does
not import ``decode.py`` or anything in ``submission-plos``.
"""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
import io
import json
import os
from pathlib import Path
import pickle
import re
import stat
import tempfile
from typing import Any, Iterable, Mapping, Sequence

import numpy as np


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
MATPLOTLIBRC_PATH = REPO_ROOT / "matplotlibrc"

# Select the backend and repository style before importing pyplot.  A private
# configuration directory also avoids cache writes in a user's home directory.
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
import matplotlib  # noqa: E402

matplotlib.use("Agg", force=True)
if not MATPLOTLIBRC_PATH.is_file():
    raise FileNotFoundError(f"Missing repository matplotlibrc: {MATPLOTLIBRC_PATH}")
matplotlib.rc_file(MATPLOTLIBRC_PATH)
import matplotlib.pyplot as plt  # noqa: E402


DEFAULT_DATASET_ROOT = Path.home() / "Datasets" / "Neural_data" / "Pfeiffer1D"
DEFAULT_EVENTS_DIR = SCRIPT_DIR / "artifacts" / "events"
DEFAULT_DECODE_DIR = SCRIPT_DIR / "artifacts" / "decode"
DEFAULT_OUTPUT_DIR = SCRIPT_DIR / "dynamics_class"

SESSION_IDS = (
    "rat1_linear1",
    "rat1_linear2",
    "rat1_linear3",
    "rat1_linear4",
    "rat2_linear1",
    "rat2_linear2",
    "rat3_linear3",
    "rat5_linear3",
    "rat5_linear4",
)
STATE_ORDER = ("pre", "awake", "post")

DD_LABEL = "dd"
UNIFORM_LABEL = "fr"
STATIONARY_LABEL = "st"
UNCLASSIFIED_LABEL = "un"
DYNAMIC_CODES = (DD_LABEL, STATIONARY_LABEL, UNIFORM_LABEL, UNCLASSIFIED_LABEL)
DYNAMIC_AXIS_CODES = (DD_LABEL, UNIFORM_LABEL, STATIONARY_LABEL)
DYNAMIC_LABEL_COUNT = len(DYNAMIC_AXIS_CODES)
DISPLAY_LABELS = {
    DD_LABEL: "Drift-diffusion",
    STATIONARY_LABEL: "Stationary",
    UNIFORM_LABEL: "Uniform",
    UNCLASSIFIED_LABEL: "No class",
}
UPSET_ROWS = tuple((code, DISPLAY_LABELS[code]) for code in DYNAMIC_CODES)

CLASSIFICATION_THRESHOLD = 0.7
COMBO_MIN_CONSECUTIVE_BINS = 2
COMBO_MIN_FRACTION = 0.01
BAR_ALPHA = 0.65

DECODER_SCHEMA_VERSION = 1
FIGURE_COVERAGE_SCHEMA_VERSION = 1
POSTERIOR_ATOL = 1e-10
POSTERIOR_RTOL = 1e-8
PARAMETER_BOUNDS = np.asarray(
    [[0.50, 0.99], [-750.0, 750.0], [-750.0, 750.0], [5.0, 50.0]],
    dtype=np.float64,
)

CHECKPOINT_PATTERN = re.compile(r"^fit_results_(\d+)_(\d+)\.npz$")
POSTERIOR_PATTERN = re.compile(r"^acausal_posteriors_(\d+)_(\d+)\.pkl$")
CHECKPOINT_REQUIRED_KEYS = (
    "schema_version",
    "session_id",
    "chunk_start",
    "chunk_end",
    "chunk_size",
    "input_fingerprint",
    "configuration_fingerprint",
    "source_event_indices",
    "optim_results",
    "optimizer_success",
    "optimizer_status",
    "optimizer_message",
    "optimizer_objective",
    "optimizer_iterations",
    "optimizer_evaluations",
    "optimizer_gradient_evaluations",
)
FIGURE_FILENAMES = (
    "dynamic_category.png",
    "dynamic_category.svg",
    "dynamic_duration.png",
    "dynamic_duration.svg",
)


class DynamicsValidationError(ValueError):
    """Raised when a source or decode artifact is internally inconsistent."""


@dataclass(frozen=True)
class FileSnapshot:
    """Identity and stable stat fields captured before analysis begins."""

    path: Path
    size_bytes: int
    mtime_ns: int
    device: int
    inode: int

    def as_json(self, *, sha256: str | None = None) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "path": str(self.path),
            "size_bytes": self.size_bytes,
            "mtime_ns": self.mtime_ns,
            "device": self.device,
            "inode": self.inode,
        }
        if sha256 is not None:
            payload["sha256"] = sha256
        return payload


@dataclass(frozen=True)
class SessionSourceSnapshot:
    events: FileSnapshot
    processed: FileSnapshot


@dataclass(frozen=True)
class SessionArtifactSnapshot:
    session_dir: Path
    session_dir_present: bool
    checkpoints: Mapping[tuple[int, int], FileSnapshot]
    posteriors: Mapping[tuple[int, int], FileSnapshot]
    final_artifact: FileSnapshot | None


@dataclass(frozen=True)
class AnalysisSnapshot:
    captured_at_utc: str
    dataset_root: Path
    events_dir: Path
    decode_dir: Path
    sessions: tuple[str, ...]
    sources: Mapping[str, SessionSourceSnapshot]
    artifacts: Mapping[str, SessionArtifactSnapshot]


@dataclass(frozen=True)
class SessionMetadata:
    total_events: int
    event_time_bins: np.ndarray
    peak_timestamps: np.ndarray
    brain_state_labels: np.ndarray
    run_epochs: np.ndarray
    position_bins: int
    source_files_json: Mapping[str, Mapping[str, Any]]


@dataclass(frozen=True)
class CheckpointMetadata:
    chunk_size: int
    input_fingerprint: str
    configuration_fingerprint: str


@dataclass
class StateAggregate:
    """Streaming state-level counters; no posterior arrays are retained."""

    event_count: int = 0
    time_bin_count: int = 0
    time_bin_class_counts: Counter[str] = field(default_factory=Counter)
    ripple_class_counts: Counter[str] = field(default_factory=Counter)
    ripple_combination_counts: Counter[str] = field(default_factory=Counter)

    def add(self, labels: np.ndarray) -> None:
        combo = dynamic_labels_to_combo(labels)
        combo_string = combo_to_string(combo)
        self.event_count += 1
        self.time_bin_count += int(labels.size)
        self.time_bin_class_counts.update(labels.tolist())
        self.ripple_class_counts.update(combo)
        self.ripple_combination_counts[combo_string] += 1

    def as_json(self) -> dict[str, Any]:
        return {
            "event_count": self.event_count,
            "time_bin_count": self.time_bin_count,
            "time_bin_class_counts": {
                code: int(self.time_bin_class_counts[code]) for code in DYNAMIC_CODES
            },
            "ripple_class_counts": {
                code: int(self.ripple_class_counts[code]) for code in DYNAMIC_CODES
            },
            "ripple_combination_counts": {
                combo: int(count)
                for combo, count in sorted(self.ripple_combination_counts.items())
            },
        }


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Classify every validated committed partial-decode chunk and plot "
            "dynamics composition by pre/awake/post brain state."
        )
    )
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=DEFAULT_DATASET_ROOT,
        help=f"Pfeiffer1D dataset root (default: {DEFAULT_DATASET_ROOT})",
    )
    parser.add_argument(
        "--events-dir",
        type=Path,
        default=DEFAULT_EVENTS_DIR,
        help=f"MUA event artifact directory (default: {DEFAULT_EVENTS_DIR})",
    )
    parser.add_argument(
        "--decode-dir",
        type=Path,
        default=DEFAULT_DECODE_DIR,
        help=f"Decoder artifact directory (default: {DEFAULT_DECODE_DIR})",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Figure output directory (default: {DEFAULT_OUTPUT_DIR})",
    )
    parser.add_argument(
        "--sessions",
        nargs="+",
        choices=SESSION_IDS,
        default=list(SESSION_IDS),
        metavar="SESSION",
        help="Sessions to include (default: all nine sessions)",
    )
    args = parser.parse_args(argv)
    if len(args.sessions) != len(set(args.sessions)):
        parser.error("--sessions must not contain duplicate session IDs")
    return args


def _session_dataset_dir(dataset_root: Path, session_id: str) -> Path:
    parts = session_id.split("_")
    if len(parts) != 2 or not parts[0].startswith("rat") or not parts[1].startswith("linear"):
        raise DynamicsValidationError(f"Invalid session ID: {session_id!r}")
    return (
        Path(dataset_root)
        / parts[0].replace("rat", "Rat", 1)
        / parts[1].capitalize()
    )


def _capture_file(path: Path) -> FileSnapshot:
    resolved = path.expanduser().resolve()
    try:
        file_stat = resolved.stat()
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"Missing required input: {resolved}") from exc
    if not stat.S_ISREG(file_stat.st_mode):
        raise DynamicsValidationError(f"Expected a regular file: {resolved}")
    return FileSnapshot(
        path=resolved,
        size_bytes=int(file_stat.st_size),
        mtime_ns=int(file_stat.st_mtime_ns),
        device=int(file_stat.st_dev),
        inode=int(file_stat.st_ino),
    )


def _matches_snapshot(snapshot: FileSnapshot, file_stat: os.stat_result) -> bool:
    return (
        stat.S_ISREG(file_stat.st_mode)
        and int(file_stat.st_size) == snapshot.size_bytes
        and int(file_stat.st_mtime_ns) == snapshot.mtime_ns
        and int(file_stat.st_dev) == snapshot.device
        and int(file_stat.st_ino) == snapshot.inode
    )


def _read_snapshot_bytes(snapshot: FileSnapshot) -> tuple[bytes, str]:
    """Read one captured file and reject replacement or mutation after capture."""

    try:
        before = snapshot.path.stat()
    except FileNotFoundError as exc:
        raise DynamicsValidationError(
            f"Snapshot input disappeared during analysis: {snapshot.path}"
        ) from exc
    if not _matches_snapshot(snapshot, before):
        raise DynamicsValidationError(
            f"Snapshot input changed before it was read: {snapshot.path}"
        )
    try:
        payload = snapshot.path.read_bytes()
        after = snapshot.path.stat()
    except OSError as exc:
        raise DynamicsValidationError(f"Unable to read {snapshot.path}: {exc}") from exc
    if not _matches_snapshot(snapshot, after) or len(payload) != snapshot.size_bytes:
        raise DynamicsValidationError(
            f"Snapshot input changed while it was read: {snapshot.path}"
        )
    return payload, hashlib.sha256(payload).hexdigest()


def _indexed_snapshots(
    directory: Path,
    pattern: re.Pattern[str],
) -> dict[tuple[int, int], FileSnapshot]:
    if not directory.exists():
        return {}
    if not directory.is_dir():
        raise DynamicsValidationError(f"Expected a directory: {directory}")
    indexed: dict[tuple[int, int], FileSnapshot] = {}
    for path in directory.iterdir():
        match = pattern.fullmatch(path.name)
        if match is None:
            continue
        chunk_range = (int(match.group(1)), int(match.group(2)))
        if chunk_range in indexed:
            raise DynamicsValidationError(
                f"{directory}: duplicate indexed artifact range {chunk_range}"
            )
        indexed[chunk_range] = _capture_file(path)
    return indexed


def capture_session_artifacts(
    decode_dir: Path,
    session_id: str,
) -> SessionArtifactSnapshot:
    """Capture names and stat identities without opening any decode artifact."""

    session_dir = (Path(decode_dir).expanduser().resolve() / session_id)
    if not session_dir.exists():
        return SessionArtifactSnapshot(session_dir, False, {}, {}, None)
    if not session_dir.is_dir():
        raise DynamicsValidationError(f"Expected a session directory: {session_dir}")
    final_path = session_dir / "optim_results.npz"
    final_snapshot = _capture_file(final_path) if final_path.exists() else None
    return SessionArtifactSnapshot(
        session_dir=session_dir,
        session_dir_present=True,
        checkpoints=_indexed_snapshots(session_dir / "checkpoints", CHECKPOINT_PATTERN),
        posteriors=_indexed_snapshots(session_dir / "inference", POSTERIOR_PATTERN),
        final_artifact=final_snapshot,
    )


def capture_analysis_snapshot(
    dataset_root: Path,
    events_dir: Path,
    decode_dir: Path,
    sessions: Sequence[str],
) -> AnalysisSnapshot:
    """Freeze every selected source and decode filename before classification."""

    dataset_root = Path(dataset_root).expanduser().resolve()
    events_dir = Path(events_dir).expanduser().resolve()
    decode_dir = Path(decode_dir).expanduser().resolve()
    sources: dict[str, SessionSourceSnapshot] = {}
    artifacts: dict[str, SessionArtifactSnapshot] = {}
    for session_id in sessions:
        processed_path = (
            _session_dataset_dir(dataset_root, session_id)
            / "processed"
            / "processed_data.npz"
        )
        events_path = events_dir / f"{session_id}_mua_events.npz"
        sources[session_id] = SessionSourceSnapshot(
            events=_capture_file(events_path),
            processed=_capture_file(processed_path),
        )
        artifacts[session_id] = capture_session_artifacts(decode_dir, session_id)
    return AnalysisSnapshot(
        captured_at_utc=_utc_now(),
        dataset_root=dataset_root,
        events_dir=events_dir,
        decode_dir=decode_dir,
        sessions=tuple(sessions),
        sources=sources,
        artifacts=artifacts,
    )


def select_committed_chunks(
    snapshot: SessionArtifactSnapshot,
    total_events: int,
) -> tuple[list[tuple[int, int, FileSnapshot, FileSnapshot]], list[FileSnapshot]]:
    """Return the contiguous paired prefix and at most one trailing orphan."""

    if total_events < 0:
        raise DynamicsValidationError("total_events cannot be negative")
    all_ranges = sorted(set(snapshot.checkpoints) | set(snapshot.posteriors))
    committed: list[tuple[int, int, FileSnapshot, FileSnapshot]] = []
    ignored: list[FileSnapshot] = []
    completed_end = 0
    for range_index, (start, end) in enumerate(all_ranges):
        context = f"{snapshot.session_dir}: decode range [{start}, {end})"
        if start != completed_end:
            raise DynamicsValidationError(
                f"{context} creates a gap or overlap; expected start {completed_end}"
            )
        if end <= start or end > total_events:
            raise DynamicsValidationError(
                f"{context} is invalid for {total_events} source events"
            )
        checkpoint = snapshot.checkpoints.get((start, end))
        posterior = snapshot.posteriors.get((start, end))
        if checkpoint is None or posterior is None:
            if range_index != len(all_ranges) - 1:
                raise DynamicsValidationError(
                    f"{context} is unpaired but is not the trailing range"
                )
            ignored = [item for item in (checkpoint, posterior) if item is not None]
            if len(ignored) != 1:
                raise DynamicsValidationError(
                    f"{context} does not contain exactly one trailing orphan"
                )
            break
        committed.append((start, end, checkpoint, posterior))
        completed_end = end
    return committed, ignored


def _require_npz_keys(loaded: Any, required: Iterable[str], path: Path) -> None:
    missing = [key for key in required if key not in loaded.files]
    if missing:
        raise DynamicsValidationError(f"{path}: missing required arrays {missing}")


def _npz_scalar(loaded: Any, key: str, path: Path) -> Any:
    if key not in loaded.files:
        raise DynamicsValidationError(f"{path}: missing {key}")
    value = np.asarray(loaded[key])
    if value.shape != ():
        raise DynamicsValidationError(f"{path}: {key} must be scalar, got {value.shape}")
    return value.item()


def _load_run_epochs(raw: np.ndarray, path: Path) -> np.ndarray:
    if isinstance(raw, np.ndarray) and raw.dtype == object:
        raw_epochs = [np.asarray(epoch, dtype=np.float64) for epoch in raw.tolist()]
    else:
        raw_epochs = [np.asarray(raw, dtype=np.float64)]
    if not raw_epochs:
        raise DynamicsValidationError(f"{path}: at least one run epoch is required")
    bounds: list[tuple[float, float]] = []
    for index, epoch in enumerate(raw_epochs):
        if epoch.ndim != 1 or epoch.size < 2:
            raise DynamicsValidationError(
                f"{path}: run epoch {index} must contain at least two edges"
            )
        if not np.all(np.isfinite(epoch)) or np.any(np.diff(epoch) <= 0.0):
            raise DynamicsValidationError(
                f"{path}: run epoch {index} edges must be finite and increasing"
            )
        bounds.append((float(epoch[0]), float(epoch[-1])))
    run_epochs = np.asarray(bounds, dtype=np.float64)
    if run_epochs.shape[0] > 1:
        if np.any(np.diff(run_epochs[:, 0]) <= 0.0):
            raise DynamicsValidationError(f"{path}: run epochs must be start-time ordered")
        if np.any(run_epochs[1:, 0] <= run_epochs[:-1, 1]):
            raise DynamicsValidationError(f"{path}: run epochs must not overlap")
    return run_epochs


def assign_brain_states(
    peak_timestamps: np.ndarray,
    run_epochs: np.ndarray,
) -> np.ndarray:
    """Assign inclusive run bounds to awake and all inter-run gaps to post."""

    peaks = np.asarray(peak_timestamps, dtype=np.float64)
    epochs = np.asarray(run_epochs, dtype=np.float64)
    if peaks.ndim != 1:
        raise DynamicsValidationError("peak_timestamps must be one-dimensional")
    if epochs.ndim != 2 or epochs.shape[1] != 2 or epochs.shape[0] == 0:
        raise DynamicsValidationError("run_epochs must have shape (n_epochs, 2)")
    if not np.all(np.isfinite(peaks)) or not np.all(np.isfinite(epochs)):
        raise DynamicsValidationError("peak timestamps and run epochs must be finite")
    if np.any(epochs[:, 1] <= epochs[:, 0]):
        raise DynamicsValidationError("run epochs must have positive duration")
    if epochs.shape[0] > 1 and (
        np.any(np.diff(epochs[:, 0]) <= 0.0)
        or np.any(epochs[1:, 0] <= epochs[:-1, 1])
    ):
        raise DynamicsValidationError("run epochs must be ordered and non-overlapping")

    labels = np.full(peaks.shape, "post", dtype="<U5")
    labels[peaks < epochs[0, 0]] = "pre"
    awake = np.zeros(peaks.shape, dtype=bool)
    for run_start, run_end in epochs:
        awake |= (peaks >= run_start) & (peaks <= run_end)
    labels[awake] = "awake"
    return labels


def load_session_metadata(source: SessionSourceSnapshot) -> SessionMetadata:
    """Load the source event identity and independently derive brain states."""

    processed_bytes, processed_hash = _read_snapshot_bytes(source.processed)
    try:
        processed_context = np.load(io.BytesIO(processed_bytes), allow_pickle=True)
    except Exception as exc:
        raise DynamicsValidationError(
            f"Unable to load processed data {source.processed.path}: {exc}"
        ) from exc
    with processed_context as loaded:
        _require_npz_keys(loaded, ("place_fields", "time_bin_edges"), source.processed.path)
        place_fields = np.asarray(loaded["place_fields"])
        raw_run_edges = loaded["time_bin_edges"]
    if place_fields.ndim != 2 or 0 in place_fields.shape:
        raise DynamicsValidationError(
            f"{source.processed.path}: place_fields must be a non-empty 2D array"
        )
    if not np.issubdtype(place_fields.dtype, np.number):
        raise DynamicsValidationError(
            f"{source.processed.path}: place_fields must be numeric"
        )
    run_epochs = _load_run_epochs(raw_run_edges, source.processed.path)

    events_bytes, events_hash = _read_snapshot_bytes(source.events)
    try:
        events_context = np.load(io.BytesIO(events_bytes), allow_pickle=False)
    except Exception as exc:
        raise DynamicsValidationError(
            f"Unable to load event data {source.events.path}: {exc}"
        ) from exc
    with events_context as loaded:
        required = ("time_bin_centers_replay", "start_ids", "end_ids", "mua_zscore")
        _require_npz_keys(loaded, required, source.events.path)
        centers = np.asarray(loaded["time_bin_centers_replay"], dtype=np.float64)
        raw_start_ids = np.asarray(loaded["start_ids"])
        raw_end_ids = np.asarray(loaded["end_ids"])
        mua_zscore = np.asarray(loaded["mua_zscore"], dtype=np.float64)

    if centers.ndim != 1 or centers.size == 0:
        raise DynamicsValidationError(
            f"{source.events.path}: replay time centers must be a non-empty 1D array"
        )
    if not np.all(np.isfinite(centers)) or np.any(np.diff(centers) <= 0.0):
        raise DynamicsValidationError(
            f"{source.events.path}: replay time centers must be finite and increasing"
        )
    if mua_zscore.shape != centers.shape or not np.all(np.isfinite(mua_zscore)):
        raise DynamicsValidationError(
            f"{source.events.path}: mua_zscore must be finite and align with the time grid"
        )
    if (
        raw_start_ids.ndim != 1
        or raw_end_ids.ndim != 1
        or not np.issubdtype(raw_start_ids.dtype, np.integer)
        or not np.issubdtype(raw_end_ids.dtype, np.integer)
    ):
        raise DynamicsValidationError(
            f"{source.events.path}: event indices must be one-dimensional integers"
        )
    start_ids = raw_start_ids.astype(np.int64, copy=False)
    end_ids = raw_end_ids.astype(np.int64, copy=False)
    if start_ids.shape != end_ids.shape:
        raise DynamicsValidationError(
            f"{source.events.path}: start_ids and end_ids have inconsistent lengths"
        )
    if start_ids.size and (
        np.any(start_ids < 0)
        or np.any(end_ids < start_ids)
        or np.any(end_ids >= centers.size)
    ):
        raise DynamicsValidationError(f"{source.events.path}: event indices are out of bounds")
    if start_ids.size > 1 and (
        np.any(np.diff(start_ids) <= 0) or np.any(start_ids[1:] <= end_ids[:-1])
    ):
        raise DynamicsValidationError(
            f"{source.events.path}: events must be ordered and non-overlapping"
        )

    peak_ids = np.empty(start_ids.size, dtype=np.int64)
    for event_index, (start_id, end_id) in enumerate(zip(start_ids, end_ids)):
        local_peak = int(np.argmax(mua_zscore[start_id : end_id + 1]))
        peak_ids[event_index] = int(start_id) + local_peak
    peak_timestamps = centers[peak_ids]
    brain_state_labels = assign_brain_states(peak_timestamps, run_epochs)
    return SessionMetadata(
        total_events=int(start_ids.size),
        event_time_bins=(end_ids - start_ids + 1).astype(np.int64, copy=False),
        peak_timestamps=peak_timestamps,
        brain_state_labels=brain_state_labels,
        run_epochs=run_epochs,
        position_bins=int(place_fields.shape[0]),
        source_files_json={
            "events": source.events.as_json(sha256=events_hash),
            "processed": source.processed.as_json(sha256=processed_hash),
        },
    )


def validate_acausal_posterior(
    posterior: Any,
    event_time_bins: int,
    position_bins: int,
    *,
    context: str = "acausal posterior",
) -> np.ndarray:
    """Validate the exact decoder posterior schema and per-bin normalization."""

    if not isinstance(posterior, np.ndarray):
        raise DynamicsValidationError(f"{context}: expected a NumPy array")
    expected_shape = (int(event_time_bins), DYNAMIC_LABEL_COUNT, int(position_bins), 1)
    if posterior.shape != expected_shape:
        raise DynamicsValidationError(
            f"{context}: expected shape {expected_shape}, got {posterior.shape}"
        )
    if posterior.dtype != np.dtype(np.float64):
        raise DynamicsValidationError(
            f"{context}: expected float64, got {posterior.dtype}"
        )
    if not np.all(np.isfinite(posterior)):
        raise DynamicsValidationError(f"{context}: contains non-finite probabilities")
    if np.any(posterior < -POSTERIOR_ATOL) or np.any(posterior > 1.0 + POSTERIOR_ATOL):
        raise DynamicsValidationError(f"{context}: probabilities fall outside [0, 1]")
    normalization = posterior.sum(axis=(1, 2, 3))
    if not np.allclose(
        normalization, 1.0, rtol=POSTERIOR_RTOL, atol=POSTERIOR_ATOL
    ):
        max_error = float(np.max(np.abs(normalization - 1.0)))
        raise DynamicsValidationError(
            f"{context}: timestep normalization error reaches {max_error:.3g}"
        )
    return posterior


def posterior_to_bin_labels(acausal_posterior: np.ndarray) -> np.ndarray:
    """Marginalize position and apply the original inclusive 0.7 rules."""

    posterior = np.asarray(acausal_posterior)
    if posterior.ndim < 2 or posterior.shape[1] != DYNAMIC_LABEL_COUNT:
        raise DynamicsValidationError(
            "posterior must have shape (time, 3, ...) with dynamics on axis 1; "
            f"got {posterior.shape}"
        )
    if posterior.ndim == 2:
        dynamics_marginal = posterior
    else:
        dynamics_marginal = posterior.sum(axis=tuple(range(2, posterior.ndim)))
    if dynamics_marginal.ndim != 2 or dynamics_marginal.shape[1] != DYNAMIC_LABEL_COUNT:
        raise DynamicsValidationError(
            f"expected dynamics marginal shape (time, 3), got {dynamics_marginal.shape}"
        )
    if not np.all(np.isfinite(dynamics_marginal)):
        raise DynamicsValidationError("posterior contains non-finite values")

    labels = np.full(dynamics_marginal.shape[0], UNCLASSIFIED_LABEL, dtype="<U2")
    dd_prob = dynamics_marginal[:, 0]
    uniform_prob = dynamics_marginal[:, 1]
    stationary_prob = dynamics_marginal[:, 2]
    labels[dd_prob >= CLASSIFICATION_THRESHOLD] = DD_LABEL
    labels[uniform_prob >= CLASSIFICATION_THRESHOLD] = UNIFORM_LABEL
    labels[stationary_prob >= CLASSIFICATION_THRESHOLD] = STATIONARY_LABEL
    unresolved = labels == UNCLASSIFIED_LABEL
    labels[
        unresolved & ((stationary_prob + dd_prob) >= CLASSIFICATION_THRESHOLD)
    ] = STATIONARY_LABEL
    return labels


def dynamic_labels_to_combo(
    labels: Sequence[Any],
    min_consecutive_bins: int = COMBO_MIN_CONSECUTIVE_BINS,
) -> set[str]:
    """Return every label that occurs in a sufficiently long contiguous run."""

    labels_array = np.asarray(labels, dtype="<U2")
    if labels_array.ndim != 1:
        raise DynamicsValidationError(
            f"dynamic labels must be one-dimensional, got {labels_array.shape}"
        )
    if min_consecutive_bins < 1:
        raise DynamicsValidationError("min_consecutive_bins must be positive")
    unknown = set(np.unique(labels_array)).difference(DYNAMIC_CODES)
    if unknown:
        raise DynamicsValidationError(f"Unknown dynamic labels: {sorted(unknown)}")
    combo: set[str] = set()
    if labels_array.size == 0:
        return combo
    run_start = 0
    for index in range(1, labels_array.size + 1):
        if index == labels_array.size or labels_array[index] != labels_array[run_start]:
            if index - run_start >= min_consecutive_bins:
                combo.add(str(labels_array[run_start]))
            run_start = index
    return combo


def combo_to_string(combo: Iterable[str]) -> str:
    values = set(combo)
    unknown = values.difference(DYNAMIC_CODES)
    if unknown:
        raise DynamicsValidationError(f"Unknown dynamic combo labels: {sorted(unknown)}")
    return "+".join(code for code in DYNAMIC_CODES if code in values) if values else "none"


def _validate_checkpoint_payload(
    payload: bytes,
    path: Path,
    session_id: str,
    start: int,
    end: int,
    total_events: int,
) -> CheckpointMetadata:
    try:
        loaded_context = np.load(io.BytesIO(payload), allow_pickle=False)
    except Exception as exc:
        raise DynamicsValidationError(f"Unable to load checkpoint {path}: {exc}") from exc
    with loaded_context as loaded:
        _require_npz_keys(loaded, CHECKPOINT_REQUIRED_KEYS, path)
        scalar_expectations = {
            "schema_version": DECODER_SCHEMA_VERSION,
            "session_id": session_id,
            "chunk_start": start,
            "chunk_end": end,
        }
        for key, expected in scalar_expectations.items():
            actual = _npz_scalar(loaded, key, path)
            if actual != expected:
                raise DynamicsValidationError(
                    f"{path}: incompatible {key}; expected {expected!r}, got {actual!r}"
                )
        chunk_size = _npz_scalar(loaded, "chunk_size", path)
        if not isinstance(chunk_size, (int, np.integer)) or int(chunk_size) < 1:
            raise DynamicsValidationError(f"{path}: chunk_size must be a positive integer")
        chunk_size = int(chunk_size)
        expected_end = min(start + chunk_size, total_events)
        if end != expected_end:
            raise DynamicsValidationError(
                f"{path}: incompatible checkpoint range [{start}, {end}); "
                f"expected [{start}, {expected_end})"
            )
        input_fingerprint = _npz_scalar(loaded, "input_fingerprint", path)
        configuration_fingerprint = _npz_scalar(
            loaded, "configuration_fingerprint", path
        )
        if not isinstance(input_fingerprint, str) or not input_fingerprint:
            raise DynamicsValidationError(f"{path}: input_fingerprint must be text")
        if not isinstance(configuration_fingerprint, str) or not configuration_fingerprint:
            raise DynamicsValidationError(
                f"{path}: configuration_fingerprint must be text"
            )

        count = end - start
        source_indices = np.asarray(loaded["source_event_indices"])
        expected_indices = np.arange(start, end, dtype=np.int64)
        if source_indices.dtype != np.dtype(np.int64) or not np.array_equal(
            source_indices, expected_indices
        ):
            raise DynamicsValidationError(f"{path}: source event indices are reordered")
        optim_results = np.asarray(loaded["optim_results"])
        if optim_results.shape != (count, 5) or optim_results.dtype != np.dtype(np.float64):
            raise DynamicsValidationError(
                f"{path}: optim_results must be float64 with shape {(count, 5)}"
            )
        if not np.all(np.isfinite(optim_results)):
            raise DynamicsValidationError(f"{path}: optim_results contains non-finite values")
        if count and (
            np.any(optim_results[:, 1:] < PARAMETER_BOUNDS[:, 0] - 1e-9)
            or np.any(optim_results[:, 1:] > PARAMETER_BOUNDS[:, 1] + 1e-9)
        ):
            raise DynamicsValidationError(f"{path}: fitted parameters violate bounds")
        for key in (
            "optimizer_success",
            "optimizer_status",
            "optimizer_message",
            "optimizer_objective",
            "optimizer_iterations",
            "optimizer_evaluations",
            "optimizer_gradient_evaluations",
        ):
            if np.asarray(loaded[key]).shape != (count,):
                raise DynamicsValidationError(f"{path}: {key} must have shape {(count,)}")
        if not np.all(np.isfinite(np.asarray(loaded["optimizer_objective"]))):
            raise DynamicsValidationError(
                f"{path}: optimizer objectives contain non-finite values"
            )
    return CheckpointMetadata(
        chunk_size=chunk_size,
        input_fingerprint=input_fingerprint,
        configuration_fingerprint=configuration_fingerprint,
    )


def _load_posterior_list(payload: bytes, path: Path, expected_count: int) -> list[Any]:
    try:
        posteriors = pickle.loads(payload)
    except Exception as exc:
        raise DynamicsValidationError(f"Unable to load posterior chunk {path}: {exc}") from exc
    if not isinstance(posteriors, list):
        raise DynamicsValidationError(f"{path}: posterior chunk must contain an ordered list")
    if len(posteriors) != expected_count:
        raise DynamicsValidationError(
            f"{path}: expected {expected_count} posteriors, got {len(posteriors)}"
        )
    return posteriors


def _validate_final_artifact(
    snapshot: FileSnapshot,
    session_id: str,
    metadata: SessionMetadata,
    decoded_events: int,
    input_fingerprint: str | None,
    configuration_fingerprint: str | None,
) -> dict[str, Any]:
    if decoded_events != metadata.total_events:
        raise DynamicsValidationError(
            f"{snapshot.path}: completed optim_results exists but the captured "
            f"chunk prefix contains {decoded_events}/{metadata.total_events} events"
        )
    payload, file_hash = _read_snapshot_bytes(snapshot)
    try:
        loaded_context = np.load(io.BytesIO(payload), allow_pickle=False)
    except Exception as exc:
        raise DynamicsValidationError(
            f"Unable to load final artifact {snapshot.path}: {exc}"
        ) from exc
    with loaded_context as loaded:
        required = (
            "session_id",
            "source_event_indices",
            "optim_results",
            "brain_state_labels",
            "input_fingerprint",
            "configuration_fingerprint",
        )
        _require_npz_keys(loaded, required, snapshot.path)
        if _npz_scalar(loaded, "session_id", snapshot.path) != session_id:
            raise DynamicsValidationError(f"{snapshot.path}: incompatible session_id")
        source_indices = np.asarray(loaded["source_event_indices"])
        if not np.array_equal(
            source_indices, np.arange(metadata.total_events, dtype=np.int64)
        ):
            raise DynamicsValidationError(
                f"{snapshot.path}: final source event indices are reordered"
            )
        optim_results = np.asarray(loaded["optim_results"])
        if optim_results.shape != (metadata.total_events, 5):
            raise DynamicsValidationError(
                f"{snapshot.path}: final optim_results has shape {optim_results.shape}"
            )
        stored_labels = np.asarray(loaded["brain_state_labels"])
        if not np.array_equal(stored_labels, metadata.brain_state_labels):
            raise DynamicsValidationError(
                f"{snapshot.path}: brain_state_labels disagree with peak-based assignment"
            )
        final_input_fingerprint = _npz_scalar(loaded, "input_fingerprint", snapshot.path)
        final_configuration_fingerprint = _npz_scalar(
            loaded, "configuration_fingerprint", snapshot.path
        )
        if input_fingerprint is not None and final_input_fingerprint != input_fingerprint:
            raise DynamicsValidationError(
                f"{snapshot.path}: inconsistent input_fingerprint"
            )
        if (
            configuration_fingerprint is not None
            and final_configuration_fingerprint != configuration_fingerprint
        ):
            raise DynamicsValidationError(
                f"{snapshot.path}: inconsistent configuration_fingerprint"
            )
    return snapshot.as_json(sha256=file_hash)


def process_session_snapshot(
    session_id: str,
    source_snapshot: SessionSourceSnapshot,
    artifact_snapshot: SessionArtifactSnapshot,
    state_aggregates: Mapping[str, StateAggregate],
) -> dict[str, Any]:
    """Validate and stream one captured session into global state counters."""

    metadata = load_session_metadata(source_snapshot)
    committed, ignored = select_committed_chunks(
        artifact_snapshot, metadata.total_events
    )
    chunk_entries: list[dict[str, Any]] = []
    expected_input_fingerprint: str | None = None
    expected_configuration_fingerprint: str | None = None
    expected_chunk_size: int | None = None
    decoded_state_counts: Counter[str] = Counter()
    decoded_state_time_bins: Counter[str] = Counter()
    decoded_events = 0

    for start, end, checkpoint_snapshot, posterior_snapshot in committed:
        checkpoint_payload, checkpoint_hash = _read_snapshot_bytes(checkpoint_snapshot)
        checkpoint_metadata = _validate_checkpoint_payload(
            checkpoint_payload,
            checkpoint_snapshot.path,
            session_id,
            start,
            end,
            metadata.total_events,
        )
        if expected_input_fingerprint is None:
            expected_input_fingerprint = checkpoint_metadata.input_fingerprint
            expected_configuration_fingerprint = (
                checkpoint_metadata.configuration_fingerprint
            )
            expected_chunk_size = checkpoint_metadata.chunk_size
        else:
            if checkpoint_metadata.input_fingerprint != expected_input_fingerprint:
                raise DynamicsValidationError(
                    f"{checkpoint_snapshot.path}: inconsistent input_fingerprint"
                )
            if (
                checkpoint_metadata.configuration_fingerprint
                != expected_configuration_fingerprint
            ):
                raise DynamicsValidationError(
                    f"{checkpoint_snapshot.path}: inconsistent configuration_fingerprint"
                )
            if checkpoint_metadata.chunk_size != expected_chunk_size:
                raise DynamicsValidationError(
                    f"{checkpoint_snapshot.path}: inconsistent chunk_size"
                )

        posterior_payload, posterior_hash = _read_snapshot_bytes(posterior_snapshot)
        posteriors = _load_posterior_list(
            posterior_payload, posterior_snapshot.path, end - start
        )
        for offset, posterior in enumerate(posteriors):
            event_index = start + offset
            context = f"{posterior_snapshot.path}: event {event_index}"
            validated = validate_acausal_posterior(
                posterior,
                int(metadata.event_time_bins[event_index]),
                metadata.position_bins,
                context=context,
            )
            labels = posterior_to_bin_labels(validated)
            state_name = str(metadata.brain_state_labels[event_index])
            if state_name not in state_aggregates:
                raise DynamicsValidationError(
                    f"{context}: unknown brain state {state_name!r}"
                )
            state_aggregates[state_name].add(labels)
            decoded_state_counts[state_name] += 1
            decoded_state_time_bins[state_name] += int(labels.size)
        decoded_events = end
        chunk_entries.append(
            {
                "start": start,
                "end": end,
                "event_count": end - start,
                "checkpoint": checkpoint_snapshot.as_json(sha256=checkpoint_hash),
                "posterior": posterior_snapshot.as_json(sha256=posterior_hash),
            }
        )
        # Ensure the large list and byte payload are eligible for collection
        # before the next chunk is opened.
        del posteriors, posterior_payload

    ignored_entries: list[dict[str, Any]] = []
    for orphan in ignored:
        _, orphan_hash = _read_snapshot_bytes(orphan)
        ignored_entries.append(orphan.as_json(sha256=orphan_hash))

    final_json = None
    if artifact_snapshot.final_artifact is not None:
        final_json = _validate_final_artifact(
            artifact_snapshot.final_artifact,
            session_id,
            metadata,
            decoded_events,
            expected_input_fingerprint,
            expected_configuration_fingerprint,
        )

    complete = decoded_events == metadata.total_events
    if complete:
        status = "complete"
    elif decoded_events:
        status = "partial"
    elif not artifact_snapshot.session_dir_present:
        status = "missing_session_directory"
    else:
        status = "no_committed_chunks"
    total_state_counts = Counter(metadata.brain_state_labels.tolist())
    return {
        "status": status,
        "complete": complete,
        "decoded_events": decoded_events,
        "total_events": metadata.total_events,
        "decode_directory_present": artifact_snapshot.session_dir_present,
        "chunk_ranges": [[entry["start"], entry["end"]] for entry in chunk_entries],
        "chunks": chunk_entries,
        "ignored_trailing_orphans": ignored_entries,
        "input_fingerprint": expected_input_fingerprint,
        "configuration_fingerprint": expected_configuration_fingerprint,
        "checkpoint_chunk_size": expected_chunk_size,
        "source_files": metadata.source_files_json,
        "source_brain_state_event_counts": {
            state_name: int(total_state_counts[state_name]) for state_name in STATE_ORDER
        },
        "decoded_brain_state_event_counts": {
            state_name: int(decoded_state_counts[state_name]) for state_name in STATE_ORDER
        },
        "decoded_brain_state_time_bin_counts": {
            state_name: int(decoded_state_time_bins[state_name]) for state_name in STATE_ORDER
        },
        "final_artifact": final_json,
    }


def _build_upset_counts(
    aggregate: StateAggregate,
    min_fraction: float = COMBO_MIN_FRACTION,
) -> tuple[list[str], np.ndarray, np.ndarray, np.ndarray]:
    if aggregate.event_count == 0:
        raise ValueError("No dynamic combo entries available for plotting")
    if sum(aggregate.ripple_combination_counts.values()) != aggregate.event_count:
        raise DynamicsValidationError("Ripple combination counters are inconsistent")
    filtered = [
        (label, count)
        for label, count in aggregate.ripple_combination_counts.items()
        if count / aggregate.event_count > min_fraction
    ]
    if not filtered:
        filtered = aggregate.ripple_combination_counts.most_common(1)
    filtered.sort(key=lambda item: (-item[1], item[0]))
    combo_labels = [label for label, _ in filtered]
    combo_percent = np.asarray(
        [count / aggregate.event_count * 100.0 for _, count in filtered],
        dtype=float,
    )
    presence = np.zeros((len(filtered), len(UPSET_ROWS)), dtype=bool)
    raw_to_row = {raw: index for index, (raw, _) in enumerate(UPSET_ROWS)}
    for combo_index, combo_label in enumerate(combo_labels):
        if combo_label == "none":
            continue
        for raw in combo_label.split("+"):
            if raw not in raw_to_row:
                raise DynamicsValidationError(f"Unknown dynamic combo label: {raw}")
            presence[combo_index, raw_to_row[raw]] = True
    marginal_percent = np.asarray(
        [
            aggregate.ripple_class_counts[raw] / aggregate.event_count * 100.0
            for raw, _ in UPSET_ROWS
        ],
        dtype=float,
    )
    return combo_labels, combo_percent, presence, marginal_percent


def _plot_upset(aggregate: StateAggregate, output_dir: Path) -> None:
    _, combo_percent, presence, marginal_percent = _build_upset_counts(aggregate)
    y = np.arange(len(UPSET_ROWS))
    x = np.arange(len(combo_percent))
    fig = plt.figure(figsize=(18, 7), constrained_layout=True)
    grid = fig.add_gridspec(
        2,
        2,
        width_ratios=[1, 3],
        height_ratios=[1, 3],
        wspace=0.02,
        hspace=0.05,
    )
    ax_left = fig.add_subplot(grid[1, 0])
    ax_left.barh(y, marginal_percent, color="black", alpha=BAR_ALPHA)
    ax_left.invert_yaxis()
    ax_left.invert_xaxis()
    ax_left.set_yticks(y)
    ax_left.set_yticklabels([label for _, label in UPSET_ROWS])
    ax_left.set_xlabel("% of Category")
    ax_left.tick_params(axis="y", which="both", left=False, labelleft=False)
    for spine in ("top", "right", "left"):
        ax_left.spines[spine].set_visible(False)

    ax_matrix = fig.add_subplot(grid[1, 1], sharey=ax_left)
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
    ax_matrix.tick_params(
        axis="y", left=False, right=False, labelleft=False, labelright=True
    )
    for spine in ("top", "bottom"):
        ax_matrix.spines[spine].set_visible(False)

    ax_top = fig.add_subplot(grid[0, 1], sharex=ax_matrix)
    ax_top.bar(x, combo_percent, color="black", alpha=BAR_ALPHA)
    ax_top.set_xticks([])
    ax_top.set_ylabel("% of Ripples")
    ymax = combo_percent.max() if combo_percent.size else 0.0
    ax_top.set_ylim(0, ymax * 1.1 if ymax > 0 else 1.0)
    for extension in ("png", "svg"):
        save_kwargs = {"dpi": 300} if extension == "png" else {}
        fig.savefig(output_dir / f"dynamic_category.{extension}", **save_kwargs)
    plt.close(fig)


def _plot_duration(aggregate: StateAggregate, output_dir: Path) -> None:
    if aggregate.time_bin_count == 0:
        raise ValueError("No dynamic label entries available for plotting")
    dynamics_fraction = np.asarray(
        [
            aggregate.time_bin_class_counts[code] / aggregate.time_bin_count
            for code in DYNAMIC_CODES
        ],
        dtype=float,
    )
    fig, axis = plt.subplots(1, 1, figsize=(6, 7), constrained_layout=True)
    axis.bar(
        np.arange(len(DYNAMIC_CODES)),
        dynamics_fraction,
        color="black",
        alpha=BAR_ALPHA,
    )
    axis.set_xticks(np.arange(len(DYNAMIC_CODES)))
    axis.set_xticklabels(
        [DISPLAY_LABELS[code] for code in DYNAMIC_CODES],
        rotation=45,
        ha="right",
        rotation_mode="anchor",
    )
    axis.set_ylabel("% of time")
    axis.set_aspect(1.0 / axis.get_data_ratio(), adjustable="box")
    for extension in ("png", "svg"):
        save_kwargs = {"dpi": 300} if extension == "png" else {}
        fig.savefig(output_dir / f"dynamic_duration.{extension}", **save_kwargs)
    plt.close(fig)


def _remove_owned_state_figures(output_dir: Path) -> list[str]:
    removed: list[str] = []
    for filename in FIGURE_FILENAMES:
        path = output_dir / filename
        if path.is_file():
            path.unlink()
            removed.append(filename)
    return removed


def _write_json_atomic(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        dir=path.parent, prefix=f".{path.name}.", suffix=".tmp"
    )
    temporary_path = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, sort_keys=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_path, path)
    except BaseException:
        temporary_path.unlink(missing_ok=True)
        raise


def run_analysis(
    dataset_root: Path,
    events_dir: Path,
    decode_dir: Path,
    output_dir: Path,
    sessions: Sequence[str],
) -> dict[str, Any]:
    """Run a frozen analysis snapshot and return the written coverage payload."""

    if len(sessions) != len(set(sessions)):
        raise DynamicsValidationError("sessions must not contain duplicates")
    unknown_sessions = sorted(set(sessions).difference(SESSION_IDS))
    if unknown_sessions:
        raise DynamicsValidationError(f"Unknown sessions: {unknown_sessions}")
    snapshot = capture_analysis_snapshot(dataset_root, events_dir, decode_dir, sessions)
    print(
        f"Captured decode snapshot for {len(sessions)} session(s) at "
        f"{snapshot.captured_at_utc}"
    )
    state_aggregates = {state: StateAggregate() for state in STATE_ORDER}
    session_coverage: dict[str, Any] = {}
    for session_id in snapshot.sessions:
        session_payload = process_session_snapshot(
            session_id,
            snapshot.sources[session_id],
            snapshot.artifacts[session_id],
            state_aggregates,
        )
        session_coverage[session_id] = session_payload
        for orphan in session_payload["ignored_trailing_orphans"]:
            print(f"{session_id}: ignoring unpaired trailing artifact {orphan['path']}")
        print(
            f"{session_id}: {session_payload['decoded_events']}/"
            f"{session_payload['total_events']} committed events "
            f"({session_payload['status']})"
        )

    output_dir = Path(output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    for state_name in STATE_ORDER:
        state_dir = output_dir / state_name
        state_dir.mkdir(parents=True, exist_ok=True)
        aggregate = state_aggregates[state_name]
        if aggregate.event_count == 0:
            removed = _remove_owned_state_figures(state_dir)
            removal_note = f"; removed {len(removed)} stale figure(s)" if removed else ""
            print(f"{state_name}: no committed events; skipped figures{removal_note}")
            continue
        _plot_upset(aggregate, state_dir)
        _plot_duration(aggregate, state_dir)
        print(
            f"{state_name}: saved {aggregate.event_count} ripples and "
            f"{aggregate.time_bin_count} time bins to {state_dir}"
        )

    coverage: dict[str, Any] = {
        "schema_version": FIGURE_COVERAGE_SCHEMA_VERSION,
        "generated_at_utc": _utc_now(),
        "input_snapshot": {
            "captured_at_utc": snapshot.captured_at_utc,
            "dataset_root": str(snapshot.dataset_root),
            "events_dir": str(snapshot.events_dir),
            "decode_dir": str(snapshot.decode_dir),
            "sessions": list(snapshot.sessions),
            "snapshot_policy": (
                "Only matching checkpoint/posterior pairs named at capture time "
                "in the contiguous prefix from event zero are included."
            ),
        },
        "classification_constants": {
            "posterior_dynamics_axis": list(DYNAMIC_AXIS_CODES),
            "output_class_order": list(DYNAMIC_CODES),
            "probability_threshold": CLASSIFICATION_THRESHOLD,
            "stationary_plus_drift_fallback_threshold": CLASSIFICATION_THRESHOLD,
            "ripple_min_consecutive_bins": COMBO_MIN_CONSECUTIVE_BINS,
            "upset_combination_min_fraction": COMBO_MIN_FRACTION,
            "upset_combination_filter": "strictly greater than",
            "posterior_normalization_atol": POSTERIOR_ATOL,
            "posterior_normalization_rtol": POSTERIOR_RTOL,
        },
        "sessions": session_coverage,
        "states": {
            state_name: state_aggregates[state_name].as_json()
            for state_name in STATE_ORDER
        },
    }
    coverage_path = output_dir / "coverage.json"
    _write_json_atomic(coverage_path, coverage)
    print(f"Wrote coverage manifest to {coverage_path}")
    return coverage


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    run_analysis(
        dataset_root=args.dataset_root,
        events_dir=args.events_dir,
        decode_dir=args.decode_dir,
        output_dir=args.output_dir,
        sessions=args.sessions,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
