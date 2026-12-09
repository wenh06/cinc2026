#!/usr/bin/env python
"""Extract per-epoch EEG and CAISR features for the E4 representation model.

Each 30-second epoch receives 84 EEG features from six standardized bipolar
derivations:

* relative power in five bands;
* theta/alpha, delta/alpha and delta/beta ratios;
* Hjorth activity, mobility and complexity;
* kurtosis, line length and spectral-edge 95.

The 21 CAISR epoch features and six derivation-availability indicators are
appended, giving a 111-dimensional sequence.  Raw signals are only read, never
modified.  One compressed NPZ is written per recording so extraction can
resume after interruption.

Usage::

    python scripts/extract_epoch_features.py \
        --data-root /Data1/wenh06/physionetchallenge2026data \
        --out-dir /Data1/wenh06/cinc2026_e4/features \
        --workers 8
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import pyedflib
from scipy.signal import welch
from scipy.stats import kurtosis

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(PROJECT_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from extract_spectral_features import (
    BANDS,
    EEG_TARGETS,
    MONO_PAIRS,
    TOTAL_BAND,
    load_caisr,
    read_raw_channels,
)

import helper_code
from dataset import build_epoch_features

EPOCH_SECONDS = 30.0
DEFAULT_WORKERS = 8


def feature_names() -> list[str]:
    names: list[str] = []
    for channel in EEG_TARGETS:
        names.extend(f"eeg_{channel}_{band}_relative" for band in BANDS)
        names.extend(
            [
                f"eeg_{channel}_ratio_theta_alpha",
                f"eeg_{channel}_ratio_delta_alpha",
                f"eeg_{channel}_ratio_delta_beta",
                f"eeg_{channel}_hjorth_activity",
                f"eeg_{channel}_hjorth_mobility",
                f"eeg_{channel}_hjorth_complexity",
                f"eeg_{channel}_kurtosis",
                f"eeg_{channel}_line_length",
                f"eeg_{channel}_spectral_edge95",
            ]
        )
    names.extend(f"eeg_{channel}_available" for channel in EEG_TARGETS)
    return names


EEG_FEATURE_NAMES = feature_names()
EEG_METRIC_DIM = len(EEG_TARGETS) * 14
TOTAL_FEATURE_DIM = len(EEG_FEATURE_NAMES) + 21
SUMMARY_STATS = ("mean", "std", "q10", "q50", "q90", "iqr", "drift")


def _summarize_values(values: np.ndarray, name: str) -> dict[str, float]:
    valid = np.isfinite(values)
    if not valid.any():
        return {f"{name}_{stat}": np.nan for stat in SUMMARY_STATS}
    x = np.asarray(values[valid], dtype=np.float64)
    q10, q50, q90 = np.quantile(x, [0.10, 0.50, 0.90])
    third = max(1, len(x) // 3)
    return {
        f"{name}_mean": float(np.mean(x)),
        f"{name}_std": float(np.std(x)),
        f"{name}_q10": float(q10),
        f"{name}_q50": float(q50),
        f"{name}_q90": float(q90),
        f"{name}_iqr": float(q90 - q10),
        f"{name}_drift": float(np.mean(x[-third:]) - np.mean(x[:third])),
    }


def summarize_sequence(
    sequence: np.ndarray,
    feature_names: list[str],
) -> dict[str, float]:
    """Create the exact distribution features used by the E4 GBDT models."""
    if sequence.ndim != 2 or sequence.shape[1] != len(feature_names):
        raise ValueError(f"invalid sequence shape: {sequence.shape} with {len(feature_names)} names")
    eeg_end = next(
        (i for i, name in enumerate(feature_names) if name.startswith("caisr_")),
        len(feature_names),
    )
    availability_start = next(
        (i for i, name in enumerate(feature_names) if name.endswith("_available")),
        eeg_end,
    )
    output: dict[str, float] = {"n_epochs": float(len(sequence))}
    for i in range(availability_start):
        output.update(_summarize_values(sequence[:, i], f"eegsum_{feature_names[i]}"))
    for i in range(availability_start, eeg_end):
        output[f"eegavail_{feature_names[i]}_mean"] = float(np.nanmean(sequence[:, i]))
    for i in range(eeg_end, len(feature_names)):
        output.update(_summarize_values(sequence[:, i], f"caisrsum_{feature_names[i]}"))
    return output


def _epoch_matrix(signal: np.ndarray, fs: float, n_epochs: int) -> np.ndarray | None:
    samples = int(round(EPOCH_SECONDS * fs))
    if samples < 8 or n_epochs <= 0 or len(signal) < samples:
        return None
    usable = min(n_epochs, len(signal) // samples)
    if usable <= 0:
        return None
    return np.asarray(signal[: usable * samples], dtype=np.float64).reshape(usable, samples)


def _eeg_features(signal: np.ndarray, fs: float, n_epochs: int) -> np.ndarray:
    """Return (n_epochs, 14) epoch features, with NaN for unusable rows."""
    output = np.full((n_epochs, 14), np.nan, dtype=np.float32)
    epochs = _epoch_matrix(signal, fs, n_epochs)
    if epochs is None:
        return output

    valid = np.isfinite(epochs).all(axis=1)
    if not valid.any():
        return output

    n = epochs.shape[1]
    nperseg = min(int(4 * fs), n)
    freqs, psd = welch(
        epochs,
        fs=fs,
        nperseg=nperseg,
        noverlap=nperseg // 2,
        detrend="constant",
        axis=-1,
    )
    total_mask = (freqs >= TOTAL_BAND[0]) & (freqs <= TOTAL_BAND[1])
    total = np.trapezoid(psd[:, total_mask], freqs[total_mask], axis=1)
    safe_total = np.where(total > 0, total, np.nan)

    powers: dict[str, np.ndarray] = {}
    for band, (low, high) in BANDS.items():
        mask = (freqs >= low) & (freqs <= high)
        powers[band] = np.trapezoid(psd[:, mask], freqs[mask], axis=1) / safe_total

    ordered = np.column_stack([powers[band] for band in BANDS])
    ratios = np.column_stack(
        [
            powers["theta"] / np.where(powers["alpha"] > 0, powers["alpha"], np.nan),
            powers["delta"] / np.where(powers["alpha"] > 0, powers["alpha"], np.nan),
            powers["delta"] / np.where(powers["beta"] > 0, powers["beta"], np.nan),
        ]
    )

    first_diff = np.diff(epochs, axis=1)
    second_diff = np.diff(first_diff, axis=1)
    activity = np.var(epochs, axis=1)
    mobility = np.sqrt(np.var(first_diff, axis=1) / np.where(activity > 0, activity, np.nan))
    complexity = np.sqrt(
        np.var(second_diff, axis=1) / np.where(np.var(first_diff, axis=1) > 0, np.var(first_diff, axis=1), np.nan)
    ) / np.where(mobility > 0, mobility, np.nan)
    hjorth = np.column_stack([activity, mobility, complexity])
    kurt = kurtosis(epochs, axis=1, fisher=False, bias=False)
    line_length = np.mean(np.abs(first_diff), axis=1)

    band_psd = psd[:, total_mask]
    cumulative = np.cumsum(band_psd, axis=1)
    threshold = 0.95 * cumulative[:, -1:]
    edge_idx = np.argmax(cumulative >= threshold, axis=1)
    edge95 = freqs[total_mask][edge_idx]

    features = np.column_stack(
        [
            ordered,
            ratios,
            hjorth,
            kurt,
            line_length,
            edge95,
        ]
    ).astype(np.float32)
    features[~valid] = np.nan
    output[: len(features)] = features
    return output


def _build_eeg_sequence(
    raw_path: str,
    n_epochs: int,
    rename_rules: dict,
) -> np.ndarray:
    output = np.full((n_epochs, len(EEG_FEATURE_NAMES)), np.nan, dtype=np.float32)
    try:
        with pyedflib.EdfReader(raw_path) as edf:
            raw_labels = edf.getSignalLabels()
    except Exception:
        return output

    rename_map, _ = helper_code.standardize_channel_names_rename_only(list(raw_labels), rename_rules)
    standard_to_original: dict[str, str] = {}
    for original, standard in rename_map.items():
        standard_to_original.setdefault(standard, original)

    wanted = {
        original
        for standard, original in standard_to_original.items()
        if standard in EEG_TARGETS or standard in {member for pair in MONO_PAIRS.values() for member in pair}
    }
    raw = read_raw_channels(raw_path, wanted)

    signals: dict[str, tuple[np.ndarray, float]] = {}
    for target in EEG_TARGETS:
        original = standard_to_original.get(target)
        if original is not None and original in raw:
            signals[target] = raw[original]
            continue
        active, reference = MONO_PAIRS[target]
        active_original = standard_to_original.get(active)
        reference_original = standard_to_original.get(reference)
        if not active_original or not reference_original:
            continue
        if active_original not in raw or reference_original not in raw:
            continue
        active_signal, active_fs = raw[active_original]
        reference_signal, reference_fs = raw[reference_original]
        if abs(active_fs - reference_fs) >= 1e-6:
            continue
        n = min(len(active_signal), len(reference_signal))
        signals[target] = (active_signal[:n] - reference_signal[:n], active_fs)

    for i, channel in enumerate(EEG_TARGETS):
        start = i * 14
        available_index = len(EEG_TARGETS) * 14 + i
        if channel not in signals:
            output[:, available_index] = 0.0
            continue
        signal, fs = signals[channel]
        output[:, start : start + 14] = _eeg_features(signal, fs, n_epochs)
        output[:, available_index] = 1.0
    return output


def extract_epoch_sequence(
    raw_path: str,
    ann_path: str,
    rename_rules: dict,
) -> tuple[np.ndarray, list[str]]:
    """Extract one E4 sequence directly from raw PSG and CAISR annotations."""
    annotations = load_caisr(ann_path)
    if annotations is None:
        raise ValueError(f"cannot read CAISR annotations: {ann_path}")
    caisr = build_epoch_features(annotations, dtype=np.float32)
    if caisr.size == 0:
        raise ValueError(f"empty CAISR sequence: {ann_path}")
    eeg = _build_eeg_sequence(raw_path, len(caisr), rename_rules)
    sequence = np.concatenate([eeg, caisr], axis=1).astype(np.float32)
    if sequence.shape[1] != TOTAL_FEATURE_DIM:
        raise AssertionError(f"expected {TOTAL_FEATURE_DIM} features, got {sequence.shape}")
    if not np.isfinite(sequence[:, :EEG_METRIC_DIM]).any():
        raise ValueError(f"no finite EEG features: {raw_path}")
    names = EEG_FEATURE_NAMES + [f"caisr_{i:02d}" for i in range(21)]
    return sequence, names


def extract_epoch_summary(
    raw_path: str,
    ann_path: str,
    rename_rules: dict,
) -> dict[str, float]:
    """Extract the on-the-fly E4 summary used at Challenge inference."""
    sequence, names = extract_epoch_sequence(raw_path, ann_path, rename_rules)
    return summarize_sequence(sequence, names)


def extract_one(task: tuple[dict, str, str, dict]) -> dict:
    row, raw_path, ann_path, rename_rules, output_path = task
    sequence, names = extract_epoch_sequence(raw_path, ann_path, rename_rules)
    eeg = sequence[:, : len(EEG_FEATURE_NAMES)]

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(".tmp.npz")
    np.savez_compressed(
        temporary,
        features=sequence,
        feature_names=np.asarray(names),
    )
    temporary.replace(output)
    return {
        "record": str(row["BidsFolder"]),
        "session": str(row["SessionID"]),
        "site": str(row["SiteID"]),
        "age": float(row["Age"]),
        "label": int(bool(row["Cognitive_Impairment"])),
        "rec_year": float(pd.to_datetime(row["CreationTime"], errors="coerce").year),
        "n_epochs": int(len(sequence)),
        "n_finite_eeg_rows": int(np.isfinite(eeg[:, :EEG_METRIC_DIM]).any(axis=1).sum()),
        "available_derivations": int(np.sum([eeg[0, len(EEG_TARGETS) * 14 + i] == 1 for i in range(6)])),
        "path": str(output),
    }


def build_tasks(data_root: Path, out_dir: Path, limit: int | None) -> list[tuple]:
    demographics = pd.read_csv(data_root / "demographics.csv")
    rules = helper_code.load_rename_rules(str(PROJECT_ROOT / "channel_table.csv"))
    tasks = []
    for _, row in demographics.iterrows():
        row_dict = row.to_dict()
        base = f"{row['BidsFolder']}_ses-{row['SessionID']}"
        raw_path = data_root / "physiological_data" / str(row["SiteID"]) / f"{base}.edf"
        ann_path = data_root / "algorithmic_annotations" / str(row["SiteID"]) / f"{base}_caisr_annotations.edf"
        if not raw_path.is_file() or not ann_path.is_file():
            continue
        output_path = out_dir / str(row["SiteID"]) / f"{row['BidsFolder']}__{row['SessionID']}.npz"
        if output_path.is_file():
            continue
        tasks.append((row_dict, str(raw_path), str(ann_path), rules, str(output_path)))
        if limit is not None and len(tasks) >= limit:
            break
    return tasks


def collect_existing_records(data_root: Path, out_dir: Path) -> list[dict]:
    """Rebuild metadata for cache hits so interrupted extraction can resume."""
    demographics = pd.read_csv(data_root / "demographics.csv")
    lookup = {(str(row["BidsFolder"]), str(row["SessionID"])): row.to_dict() for _, row in demographics.iterrows()}
    rows = []
    for path in sorted(out_dir.glob("*/*.npz")):
        record, session = path.stem.split("__", 1)
        row = lookup.get((record, session))
        if row is None:
            continue
        with np.load(path) as cache:
            sequence = cache["features"]
        eeg = sequence[:, :EEG_METRIC_DIM]
        availability = sequence[:, len(EEG_TARGETS) * 14 : len(EEG_FEATURE_NAMES)]
        rows.append(
            {
                "record": record,
                "session": session,
                "site": str(row["SiteID"]),
                "age": float(row["Age"]),
                "label": int(bool(row["Cognitive_Impairment"])),
                "rec_year": float(pd.to_datetime(row["CreationTime"], errors="coerce").year),
                "n_epochs": int(len(sequence)),
                "n_finite_eeg_rows": int(np.isfinite(eeg).any(axis=1).sum()),
                "available_derivations": int(np.count_nonzero(availability[0] == 1)),
                "path": str(path),
            }
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument(
        "--allow-workspace-output",
        action="store_true",
        help="Allow output under the repository tree; disabled by default to protect /home disk space.",
    )
    args = parser.parse_args()

    data_root = Path(args.data_root).expanduser().resolve()
    out_dir = Path(args.out_dir).expanduser().resolve()
    if out_dir.is_relative_to(PROJECT_ROOT) and not args.allow_workspace_output:
        parser.error(
            f"refusing to write per-record cache under the repository: {out_dir}\n"
            "use /Data1/wenh06/cinc2026_e4/features or pass --allow-workspace-output explicitly"
        )
    out_dir.mkdir(parents=True, exist_ok=True)
    existing_records = len(list(out_dir.glob("*/*.npz")))
    tasks = build_tasks(data_root, out_dir, args.limit)
    print(f"queued {len(tasks)} records from {data_root}", flush=True)

    rows: list[dict] = []
    failures: list[dict] = []
    with ProcessPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futures = {pool.submit(extract_one, task): task for task in tasks}
        for completed, future in enumerate(as_completed(futures), start=1):
            task = futures[future]
            record = str(task[0]["BidsFolder"])
            try:
                row = future.result()
                rows.append(row)
                print(
                    f"[{completed}/{len(tasks)}] {record}: "
                    f"{row['n_epochs']} epochs, {row['available_derivations']} derivations",
                    flush=True,
                )
            except Exception as exc:
                failures.append({"record": record, "error": f"{type(exc).__name__}: {exc}"})
                print(f"[{completed}/{len(tasks)}] {record}: FAILED {exc}", flush=True)

    completed_rows = collect_existing_records(data_root, out_dir)
    rows_by_key = {(str(row["record"]), str(row["session"])): row for row in completed_rows + rows}
    rows = sorted(rows_by_key.values(), key=lambda item: (item["record"], item["session"]))
    pd.DataFrame(rows).to_csv(out_dir / "record_meta.csv", index=False)
    with (out_dir / "failures.json").open("w", encoding="utf-8") as handle:
        json.dump(failures, handle, indent=2)
    with (out_dir / "manifest.json").open("w", encoding="utf-8") as handle:
        json.dump(
            {
                "data_root": str(data_root),
                "feature_dim": TOTAL_FEATURE_DIM,
                "eeg_feature_count": len(EEG_FEATURE_NAMES),
                "caisr_feature_count": 21,
                "successful_records": len(rows),
                "failed_records": len(failures),
                "skipped_existing_records": existing_records,
                "feature_names": EEG_FEATURE_NAMES + [f"caisr_{i:02d}" for i in range(21)],
            },
            handle,
            indent=2,
        )
    print(f"completed {len(rows)}, failed {len(failures)}", flush=True)


if __name__ == "__main__":
    main()
