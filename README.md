# CinC2026

[![docker-ci-and-test](https://github.com/wenh06/cinc2026/actions/workflows/docker-test.yml/badge.svg?branch=docker-test)](https://github.com/wenh06/cinc2026/actions/workflows/docker-test.yml)
[![format-check](https://github.com/wenh06/cinc2026/actions/workflows/check-formatting.yml/badge.svg)](https://github.com/wenh06/cinc2026/actions/workflows/check-formatting.yml)

<p align="left">
  <img src="images/cinc2026-banner.svg" width="40%" />
</p>

Screening for Cognitive Impairment During Sleep Studies: The George B. Moody PhysioNet Challenge 2026

[Challenge Website](https://moody-challenge.physionet.org/2026/)

<!-- toc -->

- [The Conference](#the-conference)
- [Submission Status](#submission-status)
- [Description of the files/folders(modules)](#description-of-the-filesfoldersmodules)
- [Post-Conference Thoughts](#post-conference-thoughts)

<!-- tocstop -->

## The Conference

[Conference Website](https://cinc2026.org/) |
[Unofficial Phase Leaderboard](https://docs.google.com/spreadsheets/d/e/2PACX-1vSseLxrUufQX34SPCjF1rN_0Zaew6Jvvree2KYxZ17AF0BqPpEGAtvEPcdmCpLhn3j3neDFhRrhCXWE/pubhtml) |
[Official Phase Leaderboard](https://docs.google.com/spreadsheets/d/e/2PACX-1vQPPM17Qj6d1JCzn3fPhGE1CE0QI45z-KYkNVs5mainy7nQNEQV2FAfYNsvGq0y2P5aMVZ_Y7rNs070/pubhtml) |
[Final Test Results (official)](https://moody-challenge.physionet.org/2026/results/challenge_2026_results.tsv) |
[Final Test Results (repo copy)](results/challenge_2026_results.tsv)

<p align="middle">
  <img src="images/AttendanceBadge1.png" width="40%" />
  &nbsp; &nbsp; &nbsp;
  <img src="images/AttendanceBadge2.png" width="40%" />
</p>

### The Conference Poster

<details>
<summary>Click to view the details</summary>

<div style="text-align:center; margin:20px 0; position:relative;">
  <img src="images/cinc2026-poster.svg"
       alt="The Conference Poster"
       style="width:80%; max-width:800px; border:1px solid #eee; box-shadow:0 2px 8px rgba(0,0,0,0.1);"
       onerror="this.style.display='none';">
  <div style="display:none; width:80%; max-width:800px; margin:0 auto; padding:40px; border:1px solid #eee; background:#f9f9f9; text-align:center;"
       id="fallback-text">
    The Conference Poster
  </div>
</div>

</details>

:point_right: [Back to TOC](#cinc2026)

## Submission Status

The official phase is **closed** (final submission deadline 2026-08-20 23:59 GMT).  Nine of the ten
entries were evaluated successfully; the best age-conditioned AUROC on the official validation set is
**0.627**, achieved by the sub5 tabular XGBoost entry (**#2693**) on the 390-dim spectral block.  Our
final entry, the fusion ranker (**#2877** — PCA-64 Philosopher's Stone latent concatenated with the
390-dim spectral block, single XGBoost, with the sub5 tabular XGB as the per-record fallback), scored
0.600; the frozen-embedding variants all scored below the pure tabular baseline (0.583 / 0.557 / 0.600
vs 0.627).  One entry (#2750) failed to evaluate and did not count toward the ten.

The **final results on the hidden test set** are now available
([results page](https://moody-challenge.physionet.org/2026/results/)): our selected entry
(**#2693**, the sub5 tabular XGBoost on the 390-dim spectral block) scored an
age-conditioned AUROC of **0.632** and ranks **20th of the 42 teams** eligible for rankings and prizes
(129 entries were scored in total, of which 87 are listed unranked; the official ranking excludes the
Python and MATLAB example entries and any entry that did not satisfy all of the Challenge rules).  The
validation score of the same entry was 0.627, so our validation and test scores differed by only 0.005,
while across the ranked teams the test score was on average 0.021 lower than the validation score.  The
table was corrected on 1 October 2026: one team (OUS_IVS, test 0.664) was promoted from unranked to 16th,
which moved every entry below 15th down by one and took us from 19th of 41 to 20th of 42.

CinC 2026 took place in Madrid on 20-23 September 2026, where we presented this work as a poster; the
challenge 4-page preprint (test-set algorithm: **#2693**) has been submitted as the final preprint
submission, and the final 4-page paper, now including the official test-set score and ranking, is due in
early October 2026.  The full submission history — configs, scores and commit hashes — lives in
[submissions](submissions).

## Description of the files/folders(modules)

### Files

<details>
<summary>Click to view the details</summary>

- [README.md](README.md): this file, serves as the documentation of the project.
- [cfg.py](cfg.py): the configuration file for the whole project, including the D2 tabular entry
  (`TrainCfg.tabular`) and the model-component registry (`TrainCfg.components`; the default is the
  `e4_spec_xgb_10seed` probability ensemble, followed by the original `spec_xgb_10seed` and
  single-booster `sub5_tabular_xgb` per-record fallbacks). Official tabular training is cache-only:
  the E4 primary uses 1,090 audited rows with 978 features, while the spectral fallbacks retain the
  1,103-row / 390-feature contract. The Phi configuration remains available for explicit experiments
  but is not part of the default submission chain.
- [const.py](const.py): constant definitions.
- [Dockerfile](Dockerfile): docker file for building the docker image for submissions.  The image bakes the
  vendored Philosopher's Stone source (`third_party/philosophers-stone/src`), the D1 spectral feature cache
  (`data/spectral_features`) and the E4 entry cache (`data/e4_entry_features`) directly from the
  repository — the build needs no `.git`, no MEGA and no HuggingFace access for the default entry. The 2.4 GB Phi checkpoint is downloaded only when
  `PHI_MODEL_DOWNLOAD=1`, from huggingface.co → hf-mirror.com → the baked MEGA link
  (`PHI_MEGA_URL`), with size + SHA-256 verification.
- The official runtime may expose only the model and output directories as writable. Imports and
  cache discovery therefore treat unavailable cache locations as non-fatal: they may attempt a
  temporary or default cache path, but failure is absorbed and the entry continues. This is a
  fail-soft contract rather than a guarantee of zero filesystem writes during import.
- [requirements.txt](requirements.txt), [requirements-docker.txt](requirements-docker.txt), [requirements-no-torch.txt](requirements-no-torch.txt):
  requirements files for different purposes.
- [create_labels.py](create_labels.py), [evaluate_model.py](evaluate_model.py), [helper_code.py](helper_code.py),
  [run_model.py](run_model.py), [train_model.py](train_model.py): scripts inherited from the
  [official baseline](https://github.com/physionetchallenges/python-example-2026.git).
  Modifications on these files are invalid and are immediately overwritten after being pulled by the organizers (or the submission system).
- [sync_official.py](sync_official.py): script for synchronizing data from the official baseline and official scoring code.
- [team_code.py](team_code.py): entry file for the submissions — `train_model` / `load_model` / `run_model`, including the
  5-fold CV ensemble mode (`TrainCfg.folds = [0..4]`: one model per fold, equal-weight probability averaging at inference),
  and the routing to the D2 tabular path when `TrainCfg.tabular.enable` is set.  With `TrainCfg.components` configured,
  each component trains into `model_folder/components/<name>/`, a manifest (`model_manifest.json`) drives loading, and
  `run_model` walks the components in priority order with per-record fallback (default:
  10-seed E4 spec+EEG XGB → 10-seed spectral XGB → single-booster sub5 tabular XGB).
- [component_registry.py](component_registry.py): model-component registry — manifest format, per-type artifact names,
  component enumeration (priority-ordered) and the baked spectral-feature-cache resolution
  (`data/spectral_features`, vendored in the repository, no network at runtime).
- [phi_component.py](phi_component.py): the Phi primary component — frozen Philosopher's Stone 1024-d
  latents (cache-first from the vendored `data/phi_cache`, on-the-fly extraction for misses) → PCA-64,
  optionally fused with the 390-dim spectral block (`TrainCfg.phi.features="fusion"`), ranked by
  XGBoost / logistic regression / their probability-averaged ensemble.  Records without a usable C4-M1
  fall through to the next component at run time.
- [tabular_pipeline.py](tabular_pipeline.py): the D2 tabular submission path — 641-dim
  spectral/physiological feature bank, configurable multi-seed XGBoost/LightGBM artifacts and
  probability averaging at inference. E4 summaries are computed on demand and cache-miss features
  are batch-prefetched once at inference. Official training is cache-only; on-the-fly extraction is
  reserved for explicit experiments or inference cache misses. Training rows are canonically
  sorted by `(BidsFolder, SessionID)`, because XGBoost row/column subsampling makes the fitted
  model depend on input order. The preflight and saved model config record the exact training
  record/label SHA-256, feature-cache SHA-256, selected feature count and mounted data root.
- [trainer.py](trainer.py): training loop (`CINC2026Trainer`) with AUROC monitoring, per-site evaluation, and early stopping.
- [dataset.py](dataset.py): dataset classes (`CINC2026Dataset`, `FastDataReader`) and CAISR epoch-feature construction
  (`build_epoch_features`).  Supports 5-fold CV via `train_config.fold`; train/val splits use multi-factor stratification
  (label × site × sex × age band) via torch_ecg's `stratified_train_test_split`.
- [data_reader.py](data_reader.py): database reader (`CINC2026`) for loading PSG recordings, CAISR and human-expert annotations.
- [outputs.py](outputs.py): model output dataclass (`CINC2026Outputs`) handling logits → probability → binary prediction conversion.
- [test_docker.py](test_docker.py): tests for the Docker submission pipeline (dataset, models,
  trainer, entry), including the 10/1 booster component chain, multi-seed tabular artifacts and the
  per-record fallback chain.
- [post_docker_build.py](post_docker_build.py): post-Docker-build setup script — environment sanity check,
  Philosopher's Stone checkpoint download (default on; huggingface.co → hf-mirror.com → optional MEGA via
  megadl, every attempt size + SHA-256 pinned), and verification of the vendored Phi source and the D1
  spectral feature cache (`data/spectral_features`).
- [channel_table.csv](channel_table.csv): channel name standardization mapping across recording sites.
- [submissions](submissions): log file for the submissions, including the key hyperparameters, the scores received,
  commit hash, etc. The log file is updated after each submission.

</details>

### Folders(Modules)

<details>
<summary>Click to view the details</summary>

- [data](data): the only exception to the "no data in git" rule.  Two precomputed caches are tracked and must
  ship with the build context (the official image build has no `.git` and no guaranteed MEGA/HF access):
  `data/spectral_features` (features.csv, record_meta.csv, manifest.json; ~12 MB) — the D1 641-dim spectral
  cache used cache-first by the tabular path; and `data/phi_cache` (1,090 npz, ~8.6 MB) — the frozen
  Philosopher's Stone 1024-d latents used cache-first by the Phi component.  All other `data/` contents
  (local dataset staging) stay ignored.
- [official_baseline](official_baseline): the official baseline code, included as a submodule.
- [model_configs](model_configs): modular per-model configurations (separate config files for `EpochTransformer`, `EpochCRNN`).
- [models](models): model definitions (`EpochTransformer`, `EpochCRNN` with multiple CNN backbone variants, `ChannelTransformer`, `MultiBranchNet`).
- [utils](utils): utility scripts, including [custom scoring metrics](utils/scoring_metrics.py), [hyperparameter search](utils/run_search.py),
  [log analysis](utils/analyze_logs.py), [feature shift analysis](utils/analyze_feature_shift.py),
  the [Phi latent cache loader + on-the-fly fallback](utils/phi_cache.py), the [hybrid low-memory wavelet stage](utils/phi_preprocess.py),
  the [fixed train/val split](utils/cinc2026-data-split.json) (alias of the 5-fold split's fold_0),
  the [5-fold split generator](utils/make_5fold_split.py) + [5-fold split](utils/cinc2026-5fold-split.json),
  and [out-of-fold evaluation](utils/evaluate_oof.py) for the ensemble.
- [results](results): experiment log files and analysis notes.
- [scripts](scripts): validation and submission-release scripts — the [LOSO split generator](scripts/make_loso_splits.py)
  and [verifier](scripts/verify_loso_splits.py) (including CAISR-availability in the data digest),
  [entry preflight](scripts/preflight_entry.py) (the same config/resolver as the official entry;
  component-specific 1,090/978 and 1,103/390 contracts apply only to release components, plus
  data/cache hashes),
  [runtime-version audit](scripts/audit_runtime_versions.py) (records the torch-ecg and bib-lookup
  versions, resolved torch-ecg commit, CUDA visibility and build provenance),
  [host/container replay comparison](scripts/compare_entry_replay.py) (explicit labelled or
  unlabeled-drift mode; submission scope requires n>=1,000 and paired runtime manifests; LOSO is
  report-only unless an explicit probability cap is supplied; submission calibration runs are
  non-release, while release runs require an explicit
  calibration artifact, matching input hashes, a recomputed residual and a measured
  max-probability cap (<=0.5); torch-ecg commit differences fail closed; known manifest differences
  are declared by leaf key or prefix; p99 and AUROC remain diagnostics),
  [host replay producer](scripts/host_replay_predict.py) (direct model-entry path when host
  pandas 3.x cannot call the organiser's output-table helper),
  [spectral feature extraction](scripts/extract_spectral_features.py),
  [Phi latent cache extraction](scripts/phi_cache_extract.py), [D2 tabular baselines](scripts/d2_tabular_baseline.py) /
  [robustness](scripts/d2_tabular_robustness.py) / [large-pool gate](scripts/d2_tabular_large.py), and the
  [Phi PCA-rankers](scripts/phi_pca_ranker.py) (per-site `--holdout-site`).
- [third_party](third_party): vendored third-party code — the [Philosopher's Stone](third_party/philosophers-stone)
  brain-health model, pinned to commit `0b1b49a8` (CC BY-NC 4.0); only `src/` and `LICENSE` are tracked.  It is
  no longer a git submodule because the official build context has no `.git`.
- [.github/workflows](.github/workflows): CI pipelines — the [docker test](.github/workflows/docker-test.yml) builds
  from a `git archive` context without `.git` (mimicking the official harness) and runs the full pipeline suite
  with `--network none`.

</details>

:point_right: [Back to TOC](#cinc2026)

## Post-Conference Thoughts

After CinC 2026 we read the four-page papers of the 20 highest-ranked teams in the final
test-set results and compared their feature families, architectures and training-set choices
with the experiments logged in [ROADMAP.md](ROADMAP.md).  The full study, including a
team-by-team comparison and the hypotheses for the score differences, is in
[POST_CHALLENGE_STUDY.md](POST_CHALLENGE_STUDY.md).

Headline findings:

- **Representation and the time axis explain most of the spread.**  Aggregated features with tree
  models (our 390-dim spectral XGBoost, bashlab, REMedy, Koalalition, MeDSP, Biosignal Pilots)
  cluster at 0.63-0.68 on the test set, while entries that keep a per-epoch time axis over rich EEG
  representations reach 0.70+ (CLECLINIC 0.708, Matcha 0.727, SIREN 0.749).  Our CRNN did keep the
  time axis, but consumed only CAISR event rates, the feature family that drifts most across sites.
- **Our richest features were never given a time axis.**  The 641-dim spectral bank exists only for
  the 1,103-record small set (the large raw set is 1.2 TB), and our own ablation shows the small
  pool costs 0.092 on the I0006 holdout.
- **Optimistic proxies are the norm.**  Matcha 0.804 → 0.727, NeuroAI 0.823 → 0.704, Better Call
  Sandman 0.870 → 0.703, ours 0.645-0.749 → 0.632; cross-site validation substantially overstates
  test performance for every family.
- **Frozen foundation models did not transfer.**  UPV (SleepFM) and our Philosopher's Stone entry
  both sit far below non-frozen approaches, and the one self-supervised success, SIREN, pretrained
  on this year's data before rank-averaging rather than freezing an external checkpoint.
- **Date leakage cost one team 0.22 AUROC** when the organizers removed sleep-study dates
  (bashlab, 0.751 → 0.528 on validation).  We never used date-like features.

:point_right: [Back to TOC](#cinc2026)

### Miscellaneous

[CinC2020](https://github.com/DeepPSP/cinc2020) | [CinC2021](https://github.com/DeepPSP/cinc2021) | [CinC2022](https://github.com/DeepPSP/cinc2022) | [CinC2023](https://github.com/wenh06/cinc2023) | [CinC2024](https://github.com/wenh06/cinc2024) | [CinC2025](https://github.com/wenh06/cinc2025)
