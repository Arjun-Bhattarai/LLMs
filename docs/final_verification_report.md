# Final Verification Report — Nepali-first Bilingual GPT-2 SFT

> 🕐 **Supersession note (2026-12-30):** This report is a historical snapshot from 2026-12-13 (when the human-approved build was 9 train / 0 validation and no training had run). It has been superseded by the automated-validation policy, the automated/balanced dataset builds, and training through 1M cumulative steps documented in the README (see its Audit Report, Evidence Map, and bilingual Known Limitations). Test counts cited below (128 root / 72 bundle) are superseded by the 2026-12-30 re-runs: **140 root passed (138 CPU + 2 external), 72 bundle passed**. Preserve this file as history; do not cite its headline status as current.

Generated: 2026-12-13
Branch: `main` · Python 3.13.7 · pytest 9.1.1

## Headline status

- **Engineering / sync / Git: verified and publishable** (see §4–5).
- **DATASET NOT READY for training.** Approved build is 9 train / 0 validation
  records; 121,874 source records remain unresolved. No training was started
  locally or on Kaggle, and the guarded pilot notebook remains launch-disabled
  (`RUN_PILOT = False`).

Prior task outputs `task-510`, `task-519`, `task-520`, `task-545` were not
found in this machine's OpenCode session store (only the current session
exists there) or in the repository. This report therefore relies on the
in-repository reports under `results/final_training_readiness/` (2026-12-07),
re-validated this run by re-hashing every input they cite. All cited inputs
are hash-identical to those reports, so their detailed findings are reused
rather than recomputed; every count below was also re-derived independently.

## 1. Verification results

| Check | Result |
|---|---|
| Root test suite (`python -m pytest -q -p no:cacheprovider --basetemp <tmp> tests`) | **128 passed**, 14 warnings (unverified-HTTPS warnings from `tests/weights/test_gpt2_loader.py`) |
| Kaggle bundle suite (same flags, in `kaggle_upload/`) | **72 passed** |
| Python syntax (AST parse, all 129 tracked `.py`) | **129 ok, 0 failures**; `py_compile` on edited scripts also passes |
| CLI `--help`, root SFT scripts | `train_sft.py`, `inference.py`, `compare_checkpoints.py`, `dataset_review_d2.py`, `audit_bilingual_sft.py`, `audit_sft_markers.py`, `review_dataset_d3_1.py`, `triage_dataset_d3_2.py`, `prepare_bilingual_sft.py` — all exit 0 |
| CLI `--help`, Kaggle bundle scripts (run inside `kaggle_upload/`) | `train_sft.py`, `inference.py`, `compare_checkpoints.py`, `dataset_review_d2.py`, `audit_bilingual_sft.py`, `audit_sft_markers.py` — all exit 0 |
| CLI `--help`, legacy `scripts/train.py`, `scripts/evaluate.py` | **Defect found and fixed** (see below) |
| Notebooks | All tracked notebooks are valid nbformat-4 JSON. Both Kaggle notebooks (root and bundle copies) have 0 code-cell parse errors. Parse failures in legacy educational notebooks are IPython magics/shell lines (`!pip`, `%run`, bare `pip install`) — valid in Jupyter, not defects. No notebook cell was executed. |
| Kaggle pilot gate | `RUN_PILOT = False` in both copies of `kaggle_sft_train.ipynb`; no `--auto-resume`/`--resume-checkpoint` in the pilot notebook |
| Secrets scan (tracked files) | No credentials found (only false positives: the word "secret" in `data/the-verdict.txt`, `token=` variables) |
| Root `requirements.txt` encoding | UTF-16LE with BOM; pip's own parser reads it fine (182 requirements) — not a functional defect, left unchanged |

### Defect found and fixed: legacy scripts lacked a `--help` guard

`scripts/train.py` and `scripts/evaluate.py` are legacy top-level scripts
with no `argparse`. Probing `train.py --help` therefore began loading the
WikiText training corpus instead of printing usage. The probe was terminated
before any training step or file write: no checkpoint or results file was
created/modified (mtimes unchanged), and both protected checkpoint hashes
were re-verified after the incident (see §2). No training occurred.

Fix (minimal, behavior otherwise unchanged): an early `--help`/`-h` check
that prints usage and exits 0, inserted before any dataset loading:

- `593d993` — `fix(scripts): guard legacy train.py against accidental --help training launch`
- `0672026` — `fix(scripts): guard legacy evaluate.py against accidental --help evaluation launch`

Both guards verified: `--help` exits 0 immediately. Root suite re-run after
the edits: **128 passed**. These two scripts are not part of the Kaggle
bundle, so no bundle sync was required for them. Do not probe legacy
top-level scripts with `--help` beyond these two guarded entry points.

Note on `kaggle_sft_100k_train.ipynb`: this preserved upstream PR #14
reference notebook patches the trainer at runtime and is configured for a
100K-step run. It is a reference artifact, **not** the guarded pilot, and
must not be run while the dataset is NOT READY.

## 2. Checkpoint headers and hashes

All checkpoints are valid PyTorch ZIP archives (809 entries, `data.pkl`
present). Hashes checked without loading tensors into a training process:

| File | SHA-256 | Matches recorded baseline |
|---|---|---|
| `checkpoints/gpt2_bilingual_sft_10k.pt` | `0E7AD523…C5B5` (full: `0E7AD52397036DF6F96573E4AEBE905FF7F65123705BE59A89A5997A71FBC5B5`) | Yes |
| `checkpoints/gpt2_bilingual_sft_100k.pt` | `7E6126CE641180EA5044A3501FF9267891EC7A8160102895009149F4427EDDEA` | Yes |
| `kaggle_upload/checkpoints/gpt2_wikitext_1M.pt` | `FDFA5618404A196F171C9DAA5962E222754007750B50DFAEEA4093EE18716AF7` | Yes |
| `kaggle_upload/checkpoints/gpt2_bilingual_sft_10k.pt` / `…_100k.pt` | Identical to root counterparts | Yes |

## 3. Root / Kaggle synchronization report

- Tracked bundle files: 41. Same-relative-path SHA-256 comparison
  root ↔ `kaggle_upload/`: **39/41 match**. The 2 differences are intentional
  Kaggle-specific files and were preserved unchanged:
  - `kaggle_upload/README.md` — bundle-specific instructions (root `README.md`
    is the full project README).
  - `kaggle_upload/requirements.txt` — minimal non-PyTorch pins
    (`numpy`, `tiktoken==0.12.0`, `matplotlib`); root `requirements.txt` is
    the full 182-package local environment. The bundle must not replace
    Kaggle's CUDA PyTorch.
- The previous 56-file hash manifest
  (`results/final_training_readiness/KAGGLE_SYNC_HASHES.json`, git-ignored)
  was re-checked: **56/56 pairs still match each other**. Two files changed
  since that manifest was generated (`scripts/compare_checkpoints.py`,
  `tests/inference/test_pipeline.py`) — identically on both sides, so sync
  is intact; only the recorded expected hashes in that old manifest are stale.
- Git-ignored local bundle assets are present and hash-match their root
  counterparts: `kaggle_upload/data/…` (source splits, approved build,
  manifests, audits), `kaggle_upload/checkpoints/…` (above), and
  `kaggle_upload/tokenizer_cache/` (`encoder.json`/`vocab.bpe` match
  `gpt2/124M/`).
- Root files intentionally **not** in the bundle: legacy/non-SFT scripts
  (`train.py`, `evaluate.py`, `prepare_*.py`, `benchmark_gpt2.py`,
  `verify_training_setup.py`, …), the local human-review CLIs
  (`review_dataset_d3_1.py`, `triage_dataset_d3_2.py`), non-SFT `src/llm`
  modules (finetuning, instruction_tuning, weights, parts of preprocessing/
  training), and the non-SFT test modules. The bundle is the focused SFT
  subset (72 tests vs 128 root); its suite passes standalone.
- **No synchronization edits were needed or made this run.**

## 4. Dataset readiness report

**Status: DATASET NOT READY** (unchanged from 2026-12-07 reports; all inputs
hash-identical, counts re-derived this run).

| Item | Value |
|---|---|
| Source splits | `data/bilingual_sft/train.jsonl` 118,014 records, SHA-256 `3939BEE6…BCB9`; `validation.jsonl` 4,377 records, SHA-256 `C3170051…AC49` — both unchanged |
| Approved train | **9 records**, SHA-256 `11D957785E27C96E0B4854C80C2929D897D7983B56FABEB70E9BC0E850D161D3` |
| Approved validation | **0 records** (empty file), SHA-256 `E3B0C442…B855` (empty-file hash) |
| Manifest decisions | include 9 (train) / 0 (validation); exclude 486 / 22; needs_review 51,200 / 2,100; unreviewed 66,319 / 2,255 |
| Unresolved total | **121,874** (`needs_review` + unreviewed) |
| Human decision history | 9 append-only events preserved verbatim with reasons: 8 `include`, 1 `needs_review`, 0 `exclude`. Of the 9 manifest includes, 8 are human decisions and 1 is inherited from the D3 AI baseline — **not** a human approval, and not converted into one |
| Screening packet | `results/final_training_readiness/screening_sample_200.jsonl` — 200 records, reviewer fields still blank; no AI/heuristic signal was converted into a human decision |
| Train/validation isolation | 0 exact-content overlap and 0 ID overlap between approved train and source validation; no validation record was moved into training; approved train has 0 duplicate IDs and 0 duplicate contents |
| Approved-train language tokens (B1 heuristic, assistant content + closing EOT) | Nepali Devanagari 162 (14.35%), English 967 (85.65%), mixed 0, Romanized 0; total 1,129 supervised tokens |
| D3.1 review progress | Active mismatch batch at position 9/50; next key `d2|train|180|6ae8b28e-c5bd-499c-b24b-0d5fa1adb1d4` (per 2026-12-07 readiness report; session files unchanged since) |

No human decision was added, changed, or overwritten. No examples were
auto-included, and no data was fabricated. Training remains blocked until
explicit, reasoned human approvals produce non-empty train **and**
validation builds.

## 5. Git commit and push report

Starting state on 2026-12-13 (supersedes the earlier "1 ahead / 4 behind"
note): branch `main` at `69d92d7`, **65 ahead / 0 behind** `origin/main`
after `git fetch`. The divergence had already been reconciled by merges
`03dd1b5` and `aea627c` (the latter preserving the upstream PR #14 notebook
as `kaggle_sft_100k_train.ipynb`); commit `3b1610d` ("Ignore generated
screening artifacts") is an ancestor. Remote:
`https://github.com/Arjun-Bhattarai/LLMs.git`. No reset, clean, force
checkout, or force-push was used; remote and local notebook changes are
both preserved.

`.gitignore` was reviewed in full: it already covers checkpoints (`*.pt`),
`/results/`, derived `data/` datasets and `data/experiments/…` builds,
Kaggle local assets (`/kaggle_upload/checkpoints|data|tokenizer_cache|results/`),
`*.zip`, pytest temp/cache dirs, and `__pycache__/`. It does not ignore any
source, test, documentation, or reproducibility-critical configuration.
**No `.gitignore` change was needed.**

Commits made this session, one publishable file per commit:

1. `593d993` — `fix(scripts): guard legacy train.py against accidental --help training launch`
2. `0672026` — `fix(scripts): guard legacy evaluate.py against accidental --help evaluation launch`
3. This report (`docs/final_verification_report.md`) — `docs: add final verification, Kaggle sync, and dataset readiness report`

Not committed (deliberately): checkpoints, datasets, derived/screening
artifacts under `results/` and `data/experiments/`, `kaggle_upload.zip`,
pytest temp dirs, and three untracked local diagnostic scripts
(`inspect_checkpoint.py`, `inspect_sft_data.py`, `test_next_token.py` —
hardcoded-path one-offs never tracked on `main`; the root
`inspect_sft_data.py` is an early draft superseded by the tracked
`scripts/inspect_sft_data.py`). They were preserved untouched; committing,
moving, or deleting them is an owner decision (see blockers).

Push: `main` (65 pre-existing commits + the 3 commits above = 68 ahead)
is pushed to `origin/main` immediately after this report commit. The push
outcome is reported in the session's final summary; if the push were to
fail, that summary — not this file — is the authoritative record.

## 6. Remaining blockers (exact list)

1. **DATASET NOT READY.** 121,874 records remain `needs_review`/unreviewed;
   approved validation is empty (0 records); approved train has only
   9 records (8 human + 1 inherited AI-baseline include).
2. **Human review incomplete.** D3.1 batch is at 9/50; resume with
   `python scripts/review_dataset_d3_1.py resume`. Approvals require
   explicit, reasoned decisions per record — AI suggestions and heuristic
   flags must not be converted into approvals.
3. **Screening packet unassessed.** The 200-record packet's reviewer fields
   are blank; false-positive/false-negative rates are unmeasured.
4. **Language supply inadequate.** Approved supervised tokens are
   85.65% English / 14.35% Nepali Devanagari; mixed and Romanized Nepali
   supply is zero in the approved sample.
5. **Near-duplicate review unresolved.** B1 flagged 1,770 possible
   near-duplicate pairs in the source corpus; not yet adjudicated.
6. **Kaggle runtime unverified.** Notebooks/tests were not executed on
   Kaggle; GPU memory and cloud storage behavior remain untested.
   `kaggle_sft_100k_train.ipynb` (upstream reference, 100K-step trainer
   patch) must not be run until a separate dataset-approval phase
   explicitly authorizes it.
7. **Three untracked local diagnostics** (`inspect_checkpoint.py`,
   `inspect_sft_data.py`, `test_next_token.py`) remain in the working tree
   by design; owner to commit, relocate under `scripts/`, or remove.
8. **Prior task outputs unavailable.** `task-510/519/520/545` records are
   not present in the local session store or repository; this phase relied
   on in-repo reports re-validated by hash.
9. **Legacy scripts are env-configured, not argparse CLIs** (beyond the
   `--help` guard added here). `scripts/train.py` / `scripts/evaluate.py`
   start work immediately when run without `--help` — do not run them
   casually.

**Training is blocked. Do not launch local or Kaggle training until a
separate dataset-approval phase produces non-empty, leak-free,
human-approved train and validation builds and updates the readiness
status deliberately.**
