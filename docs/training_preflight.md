# Training Preflight — Bilingual GPT-2 SFT

> 🕐 **Supersession note (2026-12-30):** The "Current status (2026-12-14): FAIL" gate below is a historical record. Since then the owner explicitly adopted the automated-validation policy, built automated v2 / balanced v1 / balanced highq datasets, and trained through 1M cumulative phase steps (experimental checkpoints — see the README bilingual status note, known limitations, and Evidence Map). The human-mode gate described here remains not-ready (13 train / 0 validation approvals). Do not treat either status as launch authorization: the pending 1M → 1.25M notebook stays launch-disabled until the README's Immediate Engineering Fixes pass.

Gate for any local or Kaggle SFT training run. **Current status (2026-12-14):
FAIL — training is blocked.** Do not train locally or on Kaggle until every
item below passes and the responsible human records an explicit launch
decision. Dataset detail: `docs/bilingual_dataset_readiness.md`.

Two provenance modes may satisfy the dataset items (#1–2), never mixed in
one build: **human mode** (`build_final_dataset.py`, latest human
`include` events only) or **automated mode** (`build_automated_dataset.py`,
owner-approved 2026-12-14; provenance `automated_validation_v1`, never
labelled human; requires the CLI acknowledgment flag). The mode used for a
run must be recorded in the launch decision.

## Gate checklist

| # | Precondition | How verified | Current |
|---|---|---|---|
| 1 | ≥2,000 approved train records in ONE mode: human (latest D3.1 `include` events) **or** automated (`automated_validation_v1`) | human: `build_final_dataset.py` exit 0 · automated: `build_automated_dataset.py --i-understand-this-is-automated-not-human` exit 0 | ❌ human 13 · ✅ automated 69,167 |
| 2 | ≥250 approved validation records in the same mode, isolated from train | builder `validation.jsonl` count + cross-split checks | ❌ human 0 · ✅ automated 2,855 |
| 3 | No provenance mixing or mislabelling: AI-baseline/heuristic decisions never counted as human; automated records never labelled human | builder provenance filters; `exclusion_report.json`, `automated_approval_manifest.jsonl` | ✅ enforced in both builders |
| 4 | Language distribution measured (Nepali / English / mixed / Romanized / uncertain, record + token level) and acceptable for a Nepali-first model | `language_distribution.json`, `token_distribution.json` | ⚠️ human: 100% English-heuristic · automated train tokens 79.8% Nepali / 18.9% English / 1.1% mixed / 0.2% Romanized |
| 5 | No duplicate/cross-split-leaked approved content; encoding clean (UTF-8, no replacement chars) | builder hard-fail checks | ✅ enforced by builder |
| 6 | Protected sources/checkpoints unchanged | SHA-256 vs recorded baselines (sources `3939BEE6…` / `C3170051…`; checkpoints `0E7AD523…`, `7E6126CE…`, `FDFA5618…`) | ✅ verified 2026-12-13 |
| 7 | Root + Kaggle test suites pass | `pytest tests` and `pytest kaggle_upload/tests` | ✅ 128 / 72 passed (2026-12-13) |
| 8 | Final dataset build is reproducible: inputs/outputs hash-manifested | `sha256_manifest.json`, approval manifest in build dir | ⚠️ automated build produced 2026-12-14 (`data/experiments/final_dataset_automated/`); human READY build not produced |
| 9 | Kaggle bundle synced with the READY build (data + builder reports), hashes re-verified | root↔`kaggle_upload/` SHA-256 comparison incl. final-dataset payload | ⚠️ automated v2 payload copied into `kaggle_upload/data/experiments/final_dataset_automated_v2/` (11/11 files hash-match; train `28F5CEC9…`, validation `C3825DCA…`); tracked-code sync 39/41 (2 intentional bundle-specific files); Kaggle tests 72 passed. Cloud upload to Kaggle still a manual owner step |
| 10 | Pilot notebook launch gate flipped deliberately (`RUN_PILOT = True`) **only** after #1–9, in a separate reviewed change | `kaggle_sft_train.ipynb` review; never flip silently | ❌ still `False` (correct) |
| 11 | The preserved 100K reference notebook (`kaggle_sft_100k_train.ipynb`) is **not** used as the pilot | operator instruction recorded here | ✅ noted — do not run |

## Launch sequence once the gate passes

1. Produce the READY build into a fresh dated directory; archive its
   `sha256_manifest.json` outside the build dir.
2. Sync only the READY final-dataset payload into the Kaggle bundle/data
   mount; re-verify hashes; re-run both test suites.
3. Flip `RUN_PILOT` in a dedicated, reviewed commit naming the build hash.
4. Continuation run (current notebook configuration): 200,000 additional
   optimizer updates initialized from the verified 100K SFT checkpoint
   weights via `--init-checkpoint` (fresh optimizer/scheduler state —
   that checkpoint predates current resume metadata, so true resume is
   rejected by design), on the automated v2 dataset with batch-size 1 /
   grad-accum 1, i.e. 300,000 cumulative updates across both phases. The
   saved checkpoint's `global_step` counts this phase only (200,000).
   Outputs only under the Kaggle working directory. Never resume from an
   incompatible checkpoint silently; never copy validation records into
   training. Note: 200K steps will not fit one ~12h Kaggle session —
   the notebook wraps training in an 11-hour budget (SIGINT + grace,
   progress preserved in periodic checkpoints every 5,000 steps) and
   resumes the phase cross-session via `--resume-checkpoint` with the
   same `--max-steps`, dataset, and batch settings, which the current
   trainer validates strictly. Do not cap sessions by changing
   `--max-steps`: the trainer rejects resume when scheduler total
   steps differ from the checkpoint.
5. Evaluate with `scripts/compare_checkpoints.py` on the approved
   validation split before any longer run is considered.

## Failure handling

- Builder exit 2 / status NOT READY → stop; return to human review
  (`docs/bilingual_dataset_readiness.md` §6). A NOT READY build directory is
  an inspection artifact, not a training input.
- Any hash mismatch on protected sources/checkpoints → stop and investigate;
  do not rebuild baselines to make mismatches pass.
- Legacy scripts `scripts/train.py` / `scripts/evaluate.py` are guarded
  against accidental `--help` launches but start work immediately when run
  bare — they are not part of this preflight and must not be used to bypass
  the gate.
