#!/usr/bin/env python
"""Build E4 distribution summaries and evaluate them with the LOSO protocol.

The per-epoch cache contains six EEG derivations and CAISR channels.  This
script reduces each sequence to robust distribution descriptors, then compares
EEG-only, CAISR-only, combined E4 summaries, the registered 390-dimensional
spectral baseline, and the baseline plus E4 summaries.  Models use the same
ten-seed XGBoost configuration and leave-one-site-out record sets.

All generated features and results should live on the large data volume:

    python scripts/e4_epoch_summary_loso.py \
        --cache-dir /Data1/wenh06/cinc2026_e4/features \
        --out-dir /Data1/wenh06/cinc2026_e4/summary_loso
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(PROJECT_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from e4_gbdt_loso import age_conditioned_auroc

SPECTRAL_CSV = PROJECT_ROOT / "data" / "spectral_features" / "features.csv"
SEEDS = tuple(range(10))
SITE_WINDOWS = {
    "I0002": (2016, 2018),
    "I0006": (2011, 2016),
    "S0001": (2008, 2016),
}
XGB_PARAMS = {
    "n_estimators": 500,
    "learning_rate": 0.05,
    "max_depth": 6,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "tree_method": "hist",
    "eval_metric": "logloss",
    "n_jobs": 4,
}
STAT_BASES = ("mean", "std", "q10", "q50", "q90", "iqr", "drift")


def _summary(values: np.ndarray, name: str) -> dict[str, float]:
    valid = np.isfinite(values)
    if not valid.any():
        return {f"{name}_{stat}": np.nan for stat in STAT_BASES}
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


def summarize_record(path: str) -> dict[str, float]:
    with np.load(path) as cache:
        sequence = cache["features"]
        feature_names = [str(name) for name in cache["feature_names"]]
    if sequence.ndim != 2 or sequence.shape[1] != len(feature_names):
        raise ValueError(f"invalid sequence shape at {path}: {sequence.shape}")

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
        prefix = "eegsum" if i < eeg_end and not feature_names[i].endswith("_available") else "eegavail"
        output.update(_summary(sequence[:, i], f"{prefix}_{feature_names[i]}"))
    for i in range(availability_start, eeg_end):
        output[f"eegavail_{feature_names[i]}_mean"] = float(np.nanmean(sequence[:, i]))
    for i in range(eeg_end, len(feature_names)):
        output.update(_summary(sequence[:, i], f"caisrsum_{feature_names[i]}"))
    return output


def build_summary(cache_dir: Path, out_dir: Path) -> pd.DataFrame:
    meta = pd.read_csv(cache_dir / "record_meta.csv")
    rows = []
    for i, row in enumerate(meta.itertuples(index=False), start=1):
        summary = summarize_record(str(row.path))
        summary["record"] = str(row.record)
        summary["session"] = str(row.session)
        rows.append(summary)
        if i % 100 == 0 or i == len(meta):
            print(f"summarized {i}/{len(meta)}", flush=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(out_dir / "features.csv", index=False)
    return frame


def fit_predict(x_train: pd.DataFrame, y_train: np.ndarray, x_eval: pd.DataFrame) -> np.ndarray:
    probabilities = np.zeros(len(x_eval), dtype=np.float64)
    for seed in SEEDS:
        model = xgb.XGBClassifier(random_state=seed, **XGB_PARAMS)
        model.fit(x_train, y_train)
        probabilities += model.predict_proba(x_eval)[:, 1]
    return probabilities / len(SEEDS)


def site_score(
    probabilities: np.ndarray,
    labels: np.ndarray,
    ages: np.ndarray,
    sites: np.ndarray,
    years: np.ndarray,
    site: str,
) -> dict[str, float | int]:
    start, end = SITE_WINDOWS[site]
    mask = (sites == site) & np.isfinite(years) & (years >= start) & (years <= end)
    score, pairs = age_conditioned_auroc(probabilities[mask], labels[mask], ages[mask])
    return {
        "auroc_age_cond": score,
        "age_matched_pairs": pairs,
        "records": int(mask.sum()),
        "positives": int(labels[mask].sum()),
    }


def _age_conditioned_score(
    probabilities: np.ndarray,
    labels: np.ndarray,
    ages: np.ndarray,
) -> float:
    positive = np.flatnonzero(labels == 1)
    negative = np.flatnonzero(labels == 0)
    if len(positive) == 0 or len(negative) == 0:
        return float("nan")
    agree = 0.0
    pairs = 0
    for i in positive:
        valid = negative[np.abs(ages[negative] - ages[i]) <= 2.0]
        if len(valid) == 0:
            continue
        agree += float(np.sum(probabilities[i] > probabilities[valid]))
        agree += 0.5 * float(np.sum(probabilities[i] == probabilities[valid]))
        pairs += len(valid)
    return agree / pairs if pairs else float("nan")


def bootstrap_primary_delta(
    baseline: np.ndarray,
    candidate: np.ndarray,
    labels: np.ndarray,
    ages: np.ndarray,
    sites: np.ndarray,
    years: np.ndarray,
    replicates: int = 5000,
) -> dict[str, object]:
    """Bootstrap the I0006+S0001 site-mean delta by resampling records."""
    primary_sites = ("I0006", "S0001")
    indices = {}
    for site in primary_sites:
        start, end = SITE_WINDOWS[site]
        indices[site] = np.flatnonzero((sites == site) & np.isfinite(years) & (years >= start) & (years <= end))

    def site_mean(probabilities: np.ndarray, sampled: dict[str, np.ndarray]) -> float:
        scores = [
            _age_conditioned_score(
                probabilities[index],
                labels[index],
                ages[index],
            )
            for index in sampled.values()
        ]
        return float(np.nanmean(scores))

    observed_baseline = site_mean(baseline, indices)
    observed_candidate = site_mean(candidate, indices)
    rng = np.random.default_rng(20261209)
    deltas = np.full(replicates, np.nan)
    for replicate in range(replicates):
        sampled = {site: rng.choice(index, size=len(index), replace=True) for site, index in indices.items()}
        deltas[replicate] = site_mean(candidate, sampled) - site_mean(baseline, sampled)
    lower, upper = np.nanquantile(deltas, [0.025, 0.975])
    return {
        "comparison": "spec390_plus_eeg - spec390",
        "replicates": replicates,
        "observed_baseline": observed_baseline,
        "observed_candidate": observed_candidate,
        "observed_delta": observed_candidate - observed_baseline,
        "delta_ci95": [float(lower), float(upper)],
        "probability_delta_gt_zero": float(np.mean(deltas > 0)),
    }


def evaluate_variants(
    summary: pd.DataFrame,
    out_dir: Path,
    reuse_oof: bool,
) -> dict[str, object]:
    source_meta = pd.read_csv(Path(out_dir).parent / "features" / "record_meta.csv")
    source_meta = source_meta[["record", "session", "site", "age", "label", "rec_year"]]
    for frame in (summary, source_meta):
        frame["record"] = frame["record"].astype(str)
        frame["session"] = frame["session"].astype(str)
    data = summary.merge(source_meta, on=["record", "session"], validate="one_to_one")
    data = data.sort_values(["record", "session"]).reset_index(drop=True)

    spectral = pd.read_csv(SPECTRAL_CSV, index_col=0).sort_index()
    if not spectral.index.is_unique:
        raise ValueError("spectral feature cache has duplicate BidsFolder keys")
    spectral = spectral.loc[data["record"]]
    spectral_columns = [column for column in spectral.columns if column.startswith("spec_")]
    eeg_columns = [column for column in data.columns if column.startswith("eegsum_")]
    caisr_columns = [column for column in data.columns if column.startswith("caisrsum_")]
    availability_columns = [column for column in data.columns if column.startswith("eegavail_")]
    e4_columns = eeg_columns + caisr_columns + availability_columns + ["n_epochs"]

    variants = {
        "spec390": spectral[spectral_columns].reset_index(drop=True),
        "eeg_summary": data[eeg_columns],
        "caisr_summary": data[caisr_columns],
        "epoch_summary": data[e4_columns],
        "spec390_plus_eeg": pd.concat(
            [spectral[spectral_columns].reset_index(drop=True), data[eeg_columns]],
            axis=1,
        ),
        "spec390_plus_epoch": pd.concat(
            [spectral[spectral_columns].reset_index(drop=True), data[e4_columns]],
            axis=1,
        ),
    }

    labels = data["label"].astype(int).to_numpy()
    ages = data["age"].astype(float).to_numpy()
    sites = data["site"].astype(str).to_numpy()
    years = data["rec_year"].astype(float).to_numpy()
    results: dict[str, object] = {"variants": {}}
    oof_by_name: dict[str, np.ndarray] = {}
    for name, frame in variants.items():
        print(f"[{name}] {frame.shape[1]} features", flush=True)
        oof_path = out_dir / f"oof_{name}.csv"
        if reuse_oof and oof_path.is_file():
            cached = pd.read_csv(oof_path, dtype={"record": str, "session": str})
            if len(cached) != len(data):
                raise ValueError(f"OOF row count mismatch for {name}: {len(cached)} != {len(data)}")
            if not (cached["record"].eq(data["record"]).all() and cached["session"].eq(data["session"]).all()):
                raise ValueError(f"OOF record order mismatch for {name}")
            oof = cached["probability"].to_numpy(dtype=np.float64)
            print("  reused OOF", flush=True)
        else:
            oof = np.full(len(data), np.nan)
            for site in SITE_WINDOWS:
                train = sites != site
                evaluate = sites == site
                oof[evaluate] = fit_predict(frame.loc[train], labels[train], frame.loc[evaluate])
            pd.DataFrame(
                {
                    "record": data["record"],
                    "session": data["session"],
                    "site": sites,
                    "year": years,
                    "age": ages,
                    "label": labels,
                    "probability": oof,
                }
            ).to_csv(oof_path, index=False)
        oof_by_name[name] = oof
        per_site = {}
        for site in SITE_WINDOWS:
            per_site[site] = site_score(oof, labels, ages, sites, years, site)
        main_score = float((per_site["I0006"]["auroc_age_cond"] + per_site["S0001"]["auroc_age_cond"]) / 2)
        results["variants"][name] = {
            "feature_count": int(frame.shape[1]),
            "main_window": main_score,
            "sites": per_site,
        }
        print(f"  main={main_score:.4f}", flush=True)

    baseline = results["variants"]["spec390"]["main_window"]
    for name, payload in results["variants"].items():
        payload["delta_vs_spec390"] = float(payload["main_window"] - baseline)
    results["records"] = len(data)
    results["positive_records"] = int(labels.sum())
    results["seeds"] = list(SEEDS)
    results["site_windows"] = SITE_WINDOWS
    results["xgb_params"] = XGB_PARAMS
    results["paired_bootstrap_spec390_plus_eeg"] = bootstrap_primary_delta(
        oof_by_name["spec390"],
        oof_by_name["spec390_plus_eeg"],
        labels,
        ages,
        sites,
        years,
    )
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache-dir", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--reuse-summary", action="store_true")
    parser.add_argument("--reuse-oof", action="store_true")
    args = parser.parse_args()

    cache_dir = Path(args.cache_dir).expanduser().resolve()
    out_dir = Path(args.out_dir).expanduser().resolve()
    if out_dir.is_relative_to(PROJECT_ROOT):
        parser.error(f"refusing to write large E4 artifacts under the repository: {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / "features.csv"
    if args.reuse_summary and summary_path.is_file():
        summary = pd.read_csv(summary_path)
    else:
        summary = build_summary(cache_dir, out_dir)
    results = evaluate_variants(summary, out_dir, reuse_oof=args.reuse_oof)
    with (out_dir / "results.json").open("w", encoding="utf-8") as handle:
        json.dump(results, handle, indent=2)
    print(json.dumps(results["variants"], indent=2), flush=True)


if __name__ == "__main__":
    main()
