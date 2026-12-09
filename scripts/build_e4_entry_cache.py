#!/usr/bin/env python
"""Build the 978-feature `spec390 + EEG-distribution` candidate cache.

The base cache contributes the audited 390 spectral columns.  The E4 summary
cache contributes 588 EEG distribution columns derived from six derivations.
CAISR summaries are deliberately excluded.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
BASE_CACHE = PROJECT_ROOT / "data" / "spectral_features" / "features.csv"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--e4-summary", required=True)
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args()

    out_dir = Path(args.out_dir).expanduser().resolve()
    if out_dir.is_relative_to(PROJECT_ROOT):
        parser.error(f"refusing to write the candidate cache under the repository: {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)

    base = pd.read_csv(BASE_CACHE, index_col=0)
    if not base.index.is_unique:
        raise ValueError("base feature cache has duplicate BidsFolder keys")
    spec_columns = [column for column in base.columns if column.startswith("spec_")]
    if len(spec_columns) != 390:
        raise ValueError(f"expected 390 spectral columns, found {len(spec_columns)}")

    summary = pd.read_csv(
        args.e4_summary,
        dtype={"record": str, "session": str},
    )
    eeg_columns = [column for column in summary.columns if column.startswith("eegsum_")]
    if len(eeg_columns) != 588:
        raise ValueError(f"expected 588 EEG summary columns, found {len(eeg_columns)}")
    if not summary["record"].is_unique:
        raise ValueError("E4 summary cache has duplicate BidsFolder keys")

    summary = summary.set_index("record")
    missing = summary.index.difference(base.index)
    if len(missing):
        raise ValueError(f"{len(missing)} E4 records are absent from the base cache")
    combined = base.loc[summary.index, spec_columns].join(summary[eeg_columns])
    if combined.shape != (len(summary), 978):
        raise AssertionError(f"unexpected combined shape {combined.shape}")

    output = out_dir / "features.csv"
    combined.to_csv(output)
    manifest = {
        "source_base_cache": str(BASE_CACHE),
        "source_e4_summary": str(Path(args.e4_summary).expanduser().resolve()),
        "output": str(output),
        "records": len(combined),
        "base_feature_count": 390,
        "e4_eeg_summary_count": 588,
        "total_feature_count": 978,
        "base_cache_sha256": sha256(BASE_CACHE),
        "e4_summary_sha256": sha256(Path(args.e4_summary).expanduser().resolve()),
        "output_sha256": sha256(output),
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
