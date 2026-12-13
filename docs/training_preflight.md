# Training Preflight — Bilingual GPT-2 SFT

Gate for any local or Kaggle SFT training run. **Current status (2026-12-13):
FAIL — training is blocked.** Do not train locally or on Kaggle until every
item below passes and the responsible human records an explicit launch
decision. Dataset detail: `docs/bilingual_dataset_readiness.md`.

## Gate checklist

| # | Precondition | How verified | Current |
|---|---|---|---|
| 1 | ≥2,000 **human-approved** train records (latest D3.1 `include` events only) | `scripts/build_final_dataset.py` exit 0; `readiness_report.json` | ❌ 8 |
| 2 | ≥250 **human-approved** validation records, isolated from train | builder `validation.jsonl` count + cross-split checks | ❌ 0 |
| 3 | No AI-baseline/heuristic decision counted as approval | builder provenance filter; `exclusion_report.json` | ✅ enforced (1 AI include excluded) |
| 4 | Language distribution measured (Nepali / English / mixed / Romanized / uncertain, record + token level) and acceptable for a Nepali-first model | `language_distribution.json`, `token_distribution.json` | ❌ 100% English-heuristic today; mixed = 0 |
| 5 | No duplicate/cross-split-leaked approved content; encoding clean (UTF-8, no replacement chars) | builder hard-fail checks | ✅ enforced by builder |
| 6 | Protected sources/checkpoints unchanged | SHA-256 vs recorded baselines (sources `3939BEE6…` / `C3170051…`; checkpoints `0E7AD523…`, `7E6126CE…`, `FDFA5618…`) | ✅ verified 2026-12-13 |
| 7 | Root + Kaggle test suites pass | `pytest tests` and `pytest kaggle_upload/tests` | ✅ 128 / 72 passed (2026-12-13) |
| 8 | Final dataset build is reproducible: inputs/outputs hash-manifested | `sha256_manifest.json`, `approval_manifest.jsonl` in build dir | ⚠️ builder ready; READY build not yet produced |
| 9 | Kaggle bundle synced with the READY build (data + builder reports), hashes re-verified | root↔`kaggle_upload/` SHA-256 comparison incl. `data/experiments/final_dataset…` payload | ❌ blocked by #1–2 |
| 10 | Pilot notebook launch gate flipped deliberately (`RUN_PILOT = True`) **only** after #1–9, in a separate reviewed change | `kaggle_sft_train.ipynb` review; never flip silently | ❌ still `False` (correct) |
| 11 | The preserved 100K reference notebook (`kaggle_sft_100k_train.ipynb`) is **not** used as the pilot | operator instruction recorded here | ✅ noted — do not run |

## Launch sequence once the gate passes

1. Produce the READY build into a fresh dated directory; archive its
   `sha256_manifest.json` outside the build dir.
2. Sync only the READY final-dataset payload into the Kaggle bundle/data
   mount; re-verify hashes; re-run both test suites.
3. Flip `RUN_PILOT` in a dedicated, reviewed commit naming the build hash.
4. Pilot: 300 successful optimizer updates from the approved checkpoint
   with `--init-checkpoint` (fresh optimizer/scheduler state), outputs only
   under the Kaggle working directory. Never resume from an incompatible
   checkpoint silently; never copy validation records into training.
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
