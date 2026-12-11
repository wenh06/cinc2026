#!/usr/bin/env python
"""Screen torch-ecg CNN backbones in a shared CRNN on the E4 epoch cache.

The held-out site is never used for model selection.  Each LOSO fold creates a
deterministic, label-balanced inner validation split from the two training
sites, early-stops on inner validation loss, then predicts the held-out site.
Record probabilities are averaged across seeds before scoring.

Example smoke run::

    python scripts/e4_crnn_loso.py \
        --cache-dir /Data1/wenh06/cinc2026_e4/features \
        --out-dir /Data1/wenh06/cinc2026_e4/crnn_smoke \
        --backbones resnetN_M \
        --sites I0006 \
        --seeds 0 \
        --max-epochs 1 \
        --limit-per-site 24
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from copy import deepcopy
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(PROJECT_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from e4_gbdt_loso import age_conditioned_auroc  # noqa: E402

from cfg import E4_CRNN_PRESETS, E4_SCREEN_PRESETS, ModelCfg, TrainCfg  # noqa: E402
from dataset import E4SequenceDataset, e4_collate_fn  # noqa: E402
from models import EpochCRNN  # noqa: E402

SITE_WINDOWS = {
    "I0002": (2016, 2018),
    "I0006": (2011, 2016),
    "S0001": (2008, 2016),
}
PRIMARY_SITES = ("I0006", "S0001")
SPLIT_DIR = PROJECT_ROOT / "scripts" / "splits" / "loso"
BASELINE_MAIN_WINDOW = 0.6703524445956806


def seed_everything(seed: int) -> None:
    """Seed all random sources used by this runner."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def balanced_limit(
    metadata: pd.DataFrame,
    limit_per_site: int,
    records: Optional[Sequence[str]] = None,
) -> pd.DataFrame:
    """Return a class-balanced smoke subset with at most N records per site."""
    if limit_per_site <= 0:
        raise ValueError("limit_per_site must be positive")
    frame = metadata
    if records is not None:
        frame = frame.loc[frame["record"].astype(str).isin(set(map(str, records)))].copy()
    selected: List[str] = []
    for _, site_frame in frame.groupby("site", sort=True):
        positives = sorted(site_frame.loc[site_frame["label"] == 1, "record"].astype(str).tolist())
        negatives = sorted(site_frame.loc[site_frame["label"] == 0, "record"].astype(str).tolist())
        n_positive = min(len(positives), max(1, limit_per_site // 2))
        n_negative = min(len(negatives), limit_per_site - n_positive)
        if n_negative < limit_per_site - n_positive:
            n_positive = min(len(positives), limit_per_site - n_negative)
        selected.extend(positives[:n_positive])
        selected.extend(negatives[:n_negative])
    return frame.loc[frame["record"].astype(str).isin(selected)].copy().reset_index(drop=True)


def inner_validation_split(
    metadata: pd.DataFrame,
    train_records: Sequence[str],
    fraction: float,
    seed: int,
) -> Tuple[List[str], List[str]]:
    """Create a deterministic site/label-stratified inner validation split."""
    if not 0.0 < fraction < 1.0:
        raise ValueError("inner validation fraction must be in (0, 1)")
    train_set = set(map(str, train_records))
    frame = metadata.loc[metadata["record"].astype(str).isin(train_set)].copy()
    if set(frame["record"]) != train_set:
        raise ValueError("inner split metadata does not cover the requested training records")

    rng = np.random.default_rng(seed)
    inner_train: List[str] = []
    inner_val: List[str] = []
    for _, group in frame.groupby(["site", "label"], sort=True):
        records = sorted(group["record"].astype(str).tolist())
        rng.shuffle(records)
        n_val = min(len(records) - 1, max(1, int(round(len(records) * fraction))))
        if len(records) == 1:
            inner_train.extend(records)
        else:
            inner_val.extend(records[:n_val])
            inner_train.extend(records[n_val:])
    if not inner_train or not inner_val:
        raise ValueError("inner validation split is empty")
    return sorted(inner_train), sorted(inner_val)


def load_loso_records(cache_dir: Path, held_out_site: str) -> Tuple[List[str], List[str]]:
    """Intersect a committed LOSO split with the audited E4 cache."""
    split_path = SPLIT_DIR / f"split_{held_out_site}.json"
    if not split_path.is_file():
        raise FileNotFoundError(f"missing LOSO split: {split_path}")
    split = json.loads(split_path.read_text(encoding="utf-8"))
    metadata = pd.read_csv(cache_dir / "record_meta.csv")
    cache_records = set(metadata["record"].astype(str))
    train_records = sorted(cache_records.intersection(map(str, split["train"])))
    eval_records = sorted(cache_records.intersection(map(str, split["val"])))
    if not train_records or not eval_records:
        raise ValueError(f"{held_out_site}: empty E4 train/eval split")
    eval_sites = metadata.loc[metadata["record"].astype(str).isin(eval_records), "site"].unique().tolist()
    if eval_sites != [held_out_site]:
        raise ValueError(f"{held_out_site}: E4 evaluation split contains sites {eval_sites}")
    return train_records, eval_records


def make_dataset(
    cache_dir: Path,
    records: Sequence[str],
    training: bool,
    seed: int,
    feature_mode: str,
    max_seq_len: int,
    modality_dropout: float,
) -> E4SequenceDataset:
    """Build one E4 dataset with shared preprocessing options."""
    config = deepcopy(TrainCfg.e4_sequence)
    config.feature_mode = feature_mode
    config.modality_dropout = modality_dropout
    config.max_seq_len = max_seq_len
    config.seed = seed
    config.static_features_csv = None
    return E4SequenceDataset(
        cache_dir=cache_dir,
        records=records,
        config=config,
        training=training,
    )


def make_loader(
    dataset: E4SequenceDataset,
    batch_size: int,
    shuffle: bool,
    num_workers: int,
    seed: int,
) -> DataLoader:
    """Create a deterministic loader for the E4 collate contract."""
    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        collate_fn=e4_collate_fn,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=num_workers > 0,
        generator=generator,
    )


def build_model(backbone: str, feature_dim: int, device: torch.device) -> EpochCRNN:
    """Instantiate the shared CRNN with one registered CNN backbone."""
    if backbone not in E4_CRNN_PRESETS:
        raise ValueError(f"unknown E4 backbone {backbone!r}; choose from {sorted(E4_CRNN_PRESETS)}")
    config = deepcopy(getattr(ModelCfg, E4_CRNN_PRESETS[backbone]))
    config.caisr_feat_dim = feature_dim
    model = EpochCRNN(config=config)
    return model.to(device)


def move_batch(batch: Dict, device: torch.device) -> Dict:
    """Move tensor values to a device while preserving metadata values."""
    return {key: value.to(device) if isinstance(value, torch.Tensor) else value for key, value in batch.items()}


@torch.no_grad()
def evaluate(
    model: EpochCRNN,
    loader: DataLoader,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray, List[str], float]:
    """Return probabilities, labels, record keys and mean BCE loss."""
    model.eval()
    probabilities: List[np.ndarray] = []
    labels: List[np.ndarray] = []
    records: List[str] = []
    losses: List[float] = []
    for batch in loader:
        batch = move_batch(batch, device)
        input_tensors = {
            "epoch_features": batch["epoch_features"],
            "demographics": batch["demographics"],
            "labels": batch["label"].to(dtype=torch.float32),
        }
        output = model(input_tensors)
        probabilities.append(output["ci_prob"][:, 1].detach().cpu().numpy())
        labels.append(batch["label"].detach().cpu().numpy())
        records.extend(map(str, batch["record_id"]))
        losses.append(float(output["ci_loss"].detach().cpu()))
    probability = np.concatenate(probabilities).astype(np.float64)
    label = np.concatenate(labels).astype(np.int64)
    if not np.isfinite(probability).all():
        raise RuntimeError("model produced non-finite probabilities")
    return probability, label, records, float(np.mean(losses))


def train_one_fold(
    backbone: str,
    cache_dir: Path,
    held_out_site: str,
    train_records: Sequence[str],
    eval_records: Sequence[str],
    args: argparse.Namespace,
    seed: int,
    device: torch.device,
) -> Tuple[pd.DataFrame, Dict]:
    """Train one inner-split CRNN and predict one held-out site."""
    metadata = pd.read_csv(cache_dir / "record_meta.csv")
    inner_train, inner_val = inner_validation_split(
        metadata,
        train_records,
        args.inner_val_fraction,
        seed + sum(map(ord, held_out_site)),
    )
    train_dataset = make_dataset(
        cache_dir,
        inner_train,
        True,
        seed,
        args.feature_mode,
        args.max_seq_len,
        args.modality_dropout,
    )
    val_dataset = make_dataset(
        cache_dir,
        inner_val,
        False,
        seed,
        args.feature_mode,
        args.max_seq_len,
        0.0,
    )
    eval_dataset = make_dataset(
        cache_dir,
        eval_records,
        False,
        seed,
        args.feature_mode,
        args.max_seq_len,
        0.0,
    )
    train_loader = make_loader(train_dataset, args.batch_size, True, args.num_workers, seed)
    val_loader = make_loader(val_dataset, args.batch_size, False, args.num_workers, seed)
    eval_loader = make_loader(eval_dataset, args.batch_size, False, args.num_workers, seed)

    model = build_model(backbone, train_dataset.feature_dim, device)
    train_labels = train_dataset.metadata["label"].astype(int).to_numpy()
    positives = int(train_labels.sum())
    negatives = int(len(train_labels) - positives)
    if positives == 0 or negatives == 0:
        raise ValueError(f"{held_out_site}: inner training split lacks a class")
    model.criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(negatives / positives, dtype=torch.float32, device=device))
    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = CosineAnnealingLR(optimizer, T_max=args.max_epochs)

    best_loss = float("inf")
    best_state = None
    best_epoch = -1
    stale_epochs = 0
    history: List[Dict] = []
    started = time.perf_counter()
    for epoch in range(1, args.max_epochs + 1):
        model.train()
        train_losses: List[float] = []
        for batch in train_loader:
            batch = move_batch(batch, device)
            optimizer.zero_grad(set_to_none=True)
            output = model(
                {
                    "epoch_features": batch["epoch_features"],
                    "demographics": batch["demographics"],
                    "labels": batch["label"].to(dtype=torch.float32),
                }
            )
            loss = output["ci_loss"]
            if loss is None or not torch.isfinite(loss):
                raise RuntimeError(f"{backbone} produced a non-finite training loss")
            loss.backward()
            if args.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()
            train_losses.append(float(loss.detach().cpu()))
        scheduler.step()

        _, _, _, val_loss = evaluate(model, val_loader, device)
        train_loss = float(np.mean(train_losses))
        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss})
        print(
            f"[{backbone} {held_out_site} seed={seed}] " f"epoch={epoch} train_loss={train_loss:.5f} val_loss={val_loss:.5f}",
            flush=True,
        )
        if val_loss < best_loss - args.min_delta:
            best_loss = val_loss
            best_epoch = epoch
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            stale_epochs = 0
        else:
            stale_epochs += 1
            if stale_epochs >= args.patience:
                break

    if best_state is None:
        raise RuntimeError(f"{backbone}: training did not produce a finite validation loss")
    model.load_state_dict(best_state)
    probabilities, labels, records, eval_loss = evaluate(model, eval_loader, device)
    prediction = pd.DataFrame(
        {
            "record": records,
            "probability": probabilities,
            "label": labels,
            "held_out_site": held_out_site,
            "seed": seed,
            "backbone": backbone,
        }
    )
    prediction["session"] = prediction["record"].map(metadata.set_index("record")["session"].astype(str).to_dict())
    prediction["site"] = prediction["record"].map(metadata.set_index("record")["site"].to_dict())
    prediction["age"] = prediction["record"].map(metadata.set_index("record")["age"].to_dict())
    prediction["year"] = prediction["record"].map(metadata.set_index("record")["rec_year"].to_dict())

    if args.save_checkpoints:
        checkpoint_dir = args.out_dir / "checkpoints" / backbone / held_out_site
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "model": best_state,
                "backbone": backbone,
                "held_out_site": held_out_site,
                "seed": seed,
                "epoch": best_epoch,
                "feature_mode": args.feature_mode,
                "model_config": model.config,
            },
            checkpoint_dir / f"seed-{seed}.pt",
        )

    summary = {
        "held_out_site": held_out_site,
        "seed": seed,
        "best_epoch": best_epoch,
        "best_val_loss": best_loss,
        "eval_loss": eval_loss,
        "inner_train_records": len(inner_train),
        "inner_val_records": len(inner_val),
        "eval_records": len(eval_records),
        "positive_weight": negatives / positives,
        "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
        "elapsed_seconds": time.perf_counter() - started,
        "history": history,
    }
    return prediction, summary


def score_predictions(predictions: pd.DataFrame) -> Dict:
    """Compute the registered site-window age-conditioned AUROC."""
    sites = predictions["site"].astype(str).to_numpy()
    years = predictions["year"].astype(float).to_numpy()
    labels = predictions["label"].astype(int).to_numpy()
    ages = predictions["age"].astype(float).to_numpy()
    probabilities = predictions["probability"].astype(float).to_numpy()
    site_results = {}
    for site, (start, end) in SITE_WINDOWS.items():
        mask = (sites == site) & np.isfinite(years) & (years >= start) & (years <= end)
        if not mask.any():
            continue
        score, pairs = age_conditioned_auroc(probabilities[mask], labels[mask], ages[mask])
        site_results[site] = {
            "auroc_age_cond": float(score),
            "age_matched_pairs": int(pairs),
            "records": int(mask.sum()),
            "positives": int(labels[mask].sum()),
        }
    available_primary = [site for site in PRIMARY_SITES if site in site_results]
    partial_primary_site_mean = (
        float(np.mean([site_results[site]["auroc_age_cond"] for site in available_primary])) if available_primary else None
    )
    main_window = partial_primary_site_mean if set(available_primary) == set(PRIMARY_SITES) else None
    main_mask = np.zeros(len(predictions), dtype=bool)
    for site in available_primary:
        start, end = SITE_WINDOWS[site]
        main_mask |= (sites == site) & np.isfinite(years) & (years >= start) & (years <= end)
    if main_mask.any():
        pooled, pooled_pairs = age_conditioned_auroc(
            probabilities[main_mask],
            labels[main_mask],
            ages[main_mask],
        )
        pooled_value = float(pooled) if np.isfinite(pooled) else None
    else:
        pooled_pairs = 0
        pooled_value = None
    return {
        "main_window": main_window,
        "delta_vs_spec390_plus_eeg": (main_window - BASELINE_MAIN_WINDOW if main_window is not None else None),
        "partial_primary_site_mean": partial_primary_site_mean,
        "pooled_auroc_age_cond": pooled_value,
        "pooled_age_matched_pairs": int(pooled_pairs),
        "sites": site_results,
    }


def run_backbone(
    backbone: str,
    cache_dir: Path,
    metadata: pd.DataFrame,
    args: argparse.Namespace,
    device: torch.device,
) -> Dict:
    """Run all requested LOSO folds and seed-average their predictions."""
    seed_predictions: List[pd.DataFrame] = []
    fold_summaries: List[Dict] = []
    for seed in args.seeds:
        seed_everything(seed)
        current: List[pd.DataFrame] = []
        for held_out_site in args.sites:
            train_records, eval_records = load_loso_records(cache_dir, held_out_site)
            if args.limit_per_site:
                limited_records = set(
                    balanced_limit(
                        metadata,
                        args.limit_per_site,
                        records=train_records + eval_records,
                    )[
                        "record"
                    ].astype(str)
                )
                train_records = sorted(set(train_records).intersection(limited_records))
                eval_records = sorted(set(eval_records).intersection(limited_records))
            prediction, summary = train_one_fold(
                backbone,
                cache_dir,
                held_out_site,
                train_records,
                eval_records,
                args,
                seed,
                device,
            )
            current.append(prediction)
            fold_summaries.append(summary)
        seed_frame = pd.concat(current, ignore_index=True)
        if seed_frame["record"].duplicated().any():
            raise ValueError(f"{backbone} seed={seed}: duplicate OOF records across folds")
        seed_frame.to_csv(args.out_dir / f"oof_{backbone}_seed-{seed}.csv", index=False)
        seed_predictions.append(seed_frame)

    base = seed_predictions[0][["record"]].copy()
    probability_columns = []
    for seed, frame in zip(args.seeds, seed_predictions):
        if not frame["record"].equals(base["record"]):
            raise ValueError(f"{backbone}: seed {seed} OOF record order differs")
        column = f"probability_seed_{seed}"
        base[column] = frame["probability"].to_numpy(dtype=np.float64)
        probability_columns.append(column)
    base["probability"] = base[probability_columns].mean(axis=1)
    base = base.merge(
        seed_predictions[0].drop(columns=["probability", "seed"]),
        on="record",
        how="left",
        validate="one_to_one",
    )
    base.to_csv(args.out_dir / f"oof_{backbone}.csv", index=False)
    scores = score_predictions(base)
    scores.update(
        {
            "backbone": backbone,
            "seeds": list(args.seeds),
            "records": len(base),
            "positive_records": int(base["label"].sum()),
            "folds": fold_summaries,
            "protocol": {
                "feature_mode": args.feature_mode,
                "max_seq_len": args.max_seq_len,
                "inner_val_fraction": args.inner_val_fraction,
                "modality_dropout": args.modality_dropout,
                "site_windows": SITE_WINDOWS,
                "primary_sites": list(PRIMARY_SITES),
                "baseline_main_window": BASELINE_MAIN_WINDOW,
            },
        }
    )
    return scores


def parse_args(argv: Iterable[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument(
        "--backbones",
        nargs="+",
        default=list(E4_SCREEN_PRESETS),
        choices=list(E4_CRNN_PRESETS),
    )
    parser.add_argument("--sites", nargs="+", default=list(SITE_WINDOWS), choices=list(SITE_WINDOWS))
    parser.add_argument("--seeds", nargs="+", type=int, default=[0])
    parser.add_argument("--feature-mode", choices=["eeg", "eeg_caisr"], default="eeg")
    parser.add_argument("--max-seq-len", type=int, default=768)
    parser.add_argument("--modality-dropout", type=float, default=0.1)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--max-epochs", type=int, default=30)
    parser.add_argument("--patience", type=int, default=7)
    parser.add_argument("--min-delta", type=float, default=1e-5)
    parser.add_argument("--inner-val-fraction", type=float, default=0.2)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--limit-per-site", type=int, default=0, help="class-balanced smoke subset per site")
    parser.add_argument("--save-checkpoints", action="store_true")
    args = parser.parse_args(argv)

    args.cache_dir = args.cache_dir.expanduser().resolve()
    args.out_dir = args.out_dir.expanduser().resolve()
    if args.out_dir.is_relative_to(PROJECT_ROOT):
        parser.error(f"refusing to write E4 sequence artifacts under the repository: {args.out_dir}")
    if args.max_seq_len <= 0:
        parser.error("--max-seq-len must be positive")
    if not 0.0 <= args.modality_dropout < 1.0:
        parser.error("--modality-dropout must be in [0, 1)")
    if args.batch_size <= 0 or args.max_epochs <= 0 or args.patience <= 0:
        parser.error("batch size, epochs and patience must be positive")
    if args.device == "auto":
        args.device = "cuda" if torch.cuda.is_available() else "cpu"
    args.out_dir.mkdir(parents=True, exist_ok=True)
    return args


def main(argv: Iterable[str] | None = None) -> None:
    args = parse_args(argv)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA requested but unavailable")
    metadata = pd.read_csv(args.cache_dir / "record_meta.csv")
    results = {
        "cache_dir": str(args.cache_dir),
        "device": str(device),
        "backbones": {},
    }
    for backbone in args.backbones:
        print(f"\n=== {backbone} ===", flush=True)
        results["backbones"][backbone] = run_backbone(
            backbone,
            args.cache_dir,
            metadata,
            args,
            device,
        )
        with (args.out_dir / "results.json").open("w", encoding="utf-8") as handle:
            json.dump(results, handle, indent=2)
    print(json.dumps({name: score["main_window"] for name, score in results["backbones"].items()}, indent=2))


if __name__ == "__main__":
    main()
