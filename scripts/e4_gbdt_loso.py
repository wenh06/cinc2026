#!/usr/bin/env python
"""Evaluate cached tabular feature blocks with the production LOSO protocol.

This is the first E4 gate: determine whether temporal distribution summaries
already present in the 641-column cache add information beyond the 390-column
spectral entry.  The comparison uses one fixed XGBoost configuration, ten
seeds, canonical row order, and leave-one-site-out prediction.  Site windows
and the I0006+S0001 aggregate follow the registered evaluation protocol; the
I0002 result is reported separately because it has very few age-matched pairs.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

PROJECT_ROOT = Path(__file__).resolve().parent.parent
FEATURES_CSV = PROJECT_ROOT / "data" / "spectral_features" / "features.csv"
META_CSV = PROJECT_ROOT / "data" / "spectral_features" / "record_meta.csv"
OUT_DIR = PROJECT_ROOT / "tmp" / "e4_gbdt_loso"

SEEDS = tuple(range(10))
SITE_WINDOWS = {
    "I0002": (2016, 2018),
    "I0006": (2011, 2016),
    "S0001": (2008, 2016),
}
VARIANTS = {
    "spec390": ("spec",),
    "spec390_tp63": ("spec", "tp"),
    "tp63": ("tp",),
    "full641": ("spec", "coh", "tp", "trans", "arch", "hrv", "spo2"),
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


def age_conditioned_auroc(
    probs: np.ndarray,
    labels: np.ndarray,
    ages: np.ndarray,
    tolerance: float = 2.0,
) -> tuple[float, int]:
    """Return age-conditioned AUROC and its positive-negative pair count."""
    pos = np.flatnonzero(labels == 1)
    neg = np.flatnonzero(labels == 0)
    if len(pos) == 0 or len(neg) == 0:
        return float("nan"), 0
    agree = 0.0
    pairs = 0
    for i in pos:
        valid = neg[np.abs(ages[neg] - ages[i]) <= tolerance]
        if len(valid) == 0:
            continue
        agree += float(np.sum(probs[i] > probs[valid]))
        agree += 0.5 * float(np.sum(probs[i] == probs[valid]))
        pairs += len(valid)
    return (agree / pairs if pairs else float("nan")), pairs


def load_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    features = pd.read_csv(FEATURES_CSV, index_col=0)
    meta = pd.read_csv(META_CSV, index_col=0)
    if not features.index.equals(meta.index):
        raise ValueError("feature and metadata row order differs")
    if not features.index.is_unique:
        raise ValueError("duplicate record keys in feature cache")
    return features.sort_index(), meta.reindex(features.sort_index().index)


def feature_columns(features: pd.DataFrame, groups: tuple[str, ...]) -> list[str]:
    allowed = set(groups)
    columns = [column for column in features.columns if column.split("_", 1)[0] in allowed]
    if not columns:
        raise ValueError(f"no columns matched feature groups {groups}")
    return columns


def fit_predict(
    x_train: pd.DataFrame,
    y_train: np.ndarray,
    x_eval: pd.DataFrame,
) -> np.ndarray:
    probabilities = np.zeros(len(x_eval), dtype=np.float64)
    for seed in SEEDS:
        model = xgb.XGBClassifier(random_state=seed, **XGB_PARAMS)
        model.fit(x_train, y_train)
        probabilities += model.predict_proba(x_eval)[:, 1]
    return probabilities / len(SEEDS)


def score_subset(
    probabilities: np.ndarray,
    labels: np.ndarray,
    ages: np.ndarray,
    sites: np.ndarray,
    years: np.ndarray,
    site: str,
) -> dict[str, float | int]:
    start, end = SITE_WINDOWS[site]
    mask = (sites == site) & np.isfinite(years) & (years >= start) & (years <= end)
    auroc, pairs = age_conditioned_auroc(
        probabilities[mask],
        labels[mask],
        ages[mask],
    )
    return {
        "auroc_age_cond": auroc,
        "age_matched_pairs": pairs,
        "records": int(mask.sum()),
        "positives": int(labels[mask].sum()),
    }


def main() -> None:
    features, meta = load_data()
    labels = meta["label"].astype(int).to_numpy()
    ages = meta["meta_age"].astype(float).to_numpy()
    sites = meta["meta_site"].astype(str).to_numpy()
    years = meta["meta_rec_year"].astype(float).to_numpy()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    results: dict[str, object] = {
        "protocol": {
            "row_order": "BidsFolder",
            "seeds": list(SEEDS),
            "site_windows": SITE_WINDOWS,
            "primary_window": ["I0006", "S0001"],
            "xgb_params": XGB_PARAMS,
        },
        "variants": {},
    }

    for variant, groups in VARIANTS.items():
        columns = feature_columns(features, groups)
        print(f"[{variant}] {len(columns)} features", flush=True)
        oof = np.full(len(features), np.nan, dtype=np.float64)
        per_site: dict[str, dict[str, float | int]] = {}

        for site in SITE_WINDOWS:
            train = sites != site
            evaluate = sites == site
            print(
                f"  hold out {site}: train {int(train.sum())} "
                f"(pos {int(labels[train].sum())}), "
                f"eval {int(evaluate.sum())} (pos {int(labels[evaluate].sum())})",
                flush=True,
            )
            oof[evaluate] = fit_predict(
                features.loc[train, columns],
                labels[train],
                features.loc[evaluate, columns],
            )
            per_site[site] = score_subset(
                oof,
                labels,
                ages,
                sites,
                years,
                site,
            )

        main_mask = np.zeros(len(features), dtype=bool)
        for site in ("I0006", "S0001"):
            start, end = SITE_WINDOWS[site]
            main_mask |= (sites == site) & np.isfinite(years) & (years >= start) & (years <= end)
        pooled_auroc, main_pairs = age_conditioned_auroc(
            oof[main_mask],
            labels[main_mask],
            ages[main_mask],
        )
        main_auroc = float(
            np.mean(
                [
                    per_site["I0006"]["auroc_age_cond"],
                    per_site["S0001"]["auroc_age_cond"],
                ]
            )
        )
        results["variants"][variant] = {
            "feature_count": len(columns),
            "sites": per_site,
            "main_window": {
                "auroc_age_cond": main_auroc,
                "pooled_auroc_age_cond": pooled_auroc,
                "age_matched_pairs": main_pairs,
                "records": int(main_mask.sum()),
                "positives": int(labels[main_mask].sum()),
            },
        }
        pd.DataFrame(
            {
                "record": features.index,
                "site": sites,
                "year": years,
                "age": ages,
                "label": labels,
                "probability": oof,
            }
        ).to_csv(OUT_DIR / f"oof_{variant}.csv", index=False)
        print(
            f"  main window: {main_auroc:.4f} ({main_pairs} pairs); "
            + "; ".join(f"{site}={per_site[site]['auroc_age_cond']:.4f}" for site in SITE_WINDOWS),
            flush=True,
        )

    baseline = results["variants"]["spec390"]
    for variant, payload in results["variants"].items():
        payload["delta_vs_spec390"] = {
            "main_window": payload["main_window"]["auroc_age_cond"] - baseline["main_window"]["auroc_age_cond"],
            **{
                site: payload["sites"][site]["auroc_age_cond"] - baseline["sites"][site]["auroc_age_cond"]
                for site in SITE_WINDOWS
            },
        }

    output = OUT_DIR / "results.json"
    with output.open("w", encoding="utf-8") as handle:
        json.dump(results, handle, indent=2)
    print(f"saved {output}", flush=True)


if __name__ == "__main__":
    main()
