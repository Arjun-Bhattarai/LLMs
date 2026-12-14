# Bilingual Dataset Readiness — D3 Human Review Acceleration

Status date: 2026-12-14 (updated) · Companion: `docs/training_preflight.md`
Builder: `scripts/build_final_dataset.py` · Review CLI: `scripts/review_dataset_d3_1.py`

## Current status: DATASET NOT READY

No training is authorized. The final builder (human-approval-only, §5) run on
2026-12-13 produced 8 train / 0 validation records and exited 2 (NOT READY)
against its thresholds (≥2,000 train, ≥250 validation). Its inspection
outputs are in `data/experiments/final_dataset/` (git-ignored). Since that
build, human review appended 22 more events (31 total below); the builder
is deliberately not rerun until the ~500-decision checkpoint (§6), so its
output directory still shows the older 8-record snapshot.

| Measure | Count |
|---|---:|
| Source train records | 118,014 |
| Source validation records | 4,377 |
| Human-approved train (latest human events) | **13** (8 in last builder run; 5 more since) |
| Human-approved validation | **0** |
| Manifest includes (incl. AI baseline, packaged overlay snapshot) | 9 train / 0 validation |
| Manifest unresolved (`needs_review` + unreviewed, packaged overlay) | 121,874 |
| Human decision events (append-only session history) | 31 — 13 include, 16 exclude, 2 needs_review |
| Mixed-language approved records | **0** |

All 31 historical decision events and their reasons/timestamps are preserved
verbatim in the D3.1 session history (`results/stage_d3_1_human_review/decision_history.jsonl`);
the packaged copy under `data/experiments/final_training_readiness/` is the
2026-12-07 snapshot (first 9 events) pending the export/rebuild checkpoint.
Nothing restarted review, overwrote a manifest, or changed a decision. The
one inherited AI-baseline include (a Spanish-translation example) is
**excluded** by the final builder until a human explicitly approves it. Note
the consequence: of the 13 human includes, 8 are English-heuristic and 5 are
Romanized Nepali (seq 22–25, 31); Devanagari and mixed approved records are
still **0**, and the only Nepali-token record in the old 9-record build was
that AI-baseline example. Nepali-first reviewing (§2) is therefore not
optional — the human queue so far reviewed almost only mismatch cases.

## 1. Recovered review state (Phase 1)

- **D3.1 session** (`results/stage_d3_1_human_review/`): active mismatch
  batch, position **31/50** as of 2026-12-14. Next record key:
  `d2|train|582|20783f4a-694c-401e-9493-4b71f3a53426`.
  Resume with `python scripts/review_dataset_d3_1.py resume` — it continues
  the saved batch; decisions already saved are never re-asked
  (`_recover_active_position`), and each decision is appended + fsynced
  immediately (`save_decision`). A Markdown review packet for the 19
  remaining records was generated at
  `results/stage_d3_1_human_review/packets/packet_remaining19.md`
  (git-ignored, local); fill its DECISION lines in order and import with
  `import-packet` (§2).
- **Final-training-readiness overlay**
  (`data/experiments/final_training_readiness/`): `review_manifest.jsonl`
  (D3 baseline overlaid with the 9 human events), `baseline_review_manifest.jsonl`,
  `decision_provenance.json`, `curation_report.*`, `dataset_integrity.json`,
  and the superseded 9-record `approved_build/`.
- **D3.2 triage** (`results/stage_d3_2_triage_review_ready/`): 53,781
  remaining-queue records (53,681 flagged + 100 sampled unflagged),
  assessments/signals only — zero decisions made by triage.
- **200-record screening packet**
  (`results/final_training_readiness/screening_sample_200.jsonl`): every
  record carries an `ai_systematic_screening` assessment (reviewer field
  names it explicitly). AI recommendations: 94 include-candidate,
  58 unresolved, 48 exclude-candidate. These are **not** human approvals
  and were correctly never merged into human history. Stratified outcomes
  worth knowing (AI signal only): Nepali-Devanagari 18/40 include-candidate;
  English 17/40; mixed 3/40 include-candidate with 29/40 unresolved
  (mostly long English `<think>` blocks — a human policy decision is
  required before any such record is approved); Romanized Nepali 34/40;
  uncertain 22/40.
- **Review queues** (`results/dataset_review_d2/`): mismatch 8,444;
  broken-translation 37; structural/quality 45,448; unique flagged 53,681.
  Unflagged source pool: ~68,710 records.

## 2. Review workflow improvements (Phases 2–3)

The existing D3.1 workflow already provided: resumable batches, complete
conversation display, heuristic language labels + audit flags, required
reasons, duplicate/replacement protection (an existing decision cannot be
overwritten without explicit confirmation; event IDs and the decision
chain are validated on load), incremental fsynced saves, and separate
`--split train|validation` filtering. Two gaps were fixed in
`scripts/review_dataset_d3_1.py`:

1. **Provenance labeling.** The record view now prints
   `Decision source: D3.1 HUMAN decision (reviewer=…, timestamp_utc=…)` or
   `D3 BASELINE (AI/heuristic suggestion, NOT a human decision)`, and the
   replacement confirmation repeats that source. A reviewer can no longer
   mistake a baseline AI suggestion for a prior human approval.
2. **`--order nepali-first`** for `review`: deterministic batch ordering —
   Nepali Devanagari assistant heuristic first, then mixed, Romanized,
   English, uncertain; records with hard corruption/structure flags
   (`standalone_nan_marker`, replacement/control characters,
   `possible_broken_translation`, truncated/adjacent-turn structures,
   nonsensical/corrupted-text candidates) are deferred +10 tiers; within a
   tier, more assistant turns first; stable-key tiebreak. Selection streams
   with a bounded heap (top 50–100), so it is fast on the full corpus
   (~5–7 s/batch with split+language filters). Default `--order file`
   preserves previous behavior exactly. **Ordering is presentation only —
   it is not a quality score and creates no decisions.**
3. **Review packets** (`packet` / `import-packet`): generate an editable
   Markdown packet for the next batch, decide offline in order, then import.
   Import validates the packet against the live session (history hash,
   position, exact keys, no prior human decisions, non-empty reasons)
   before appending the filled contiguous prefix through the same
   `save_decision` path as the interactive UI. Generating a packet saves
   nothing; a `pending` line stops the import there. This removes
   prompt-by-prompt friction without weakening any approval rule.

Recommended batch sequence (finish the active batch first; validation is
reviewed in its own batches and never enters training):

```powershell
# 0. Finish the active mismatch batch (position 31/50; 19 remain)
#    Either interactively:
python scripts/review_dataset_d3_1.py resume
#    ...or offline via the generated packet (fill DECISION lines in order):
python scripts/review_dataset_d3_1.py import-packet `
  results\stage_d3_1_human_review\packets\packet_remaining19.md --reviewer <your-name>

# 1. Validation first (small source: 4,377) — Nepali unflagged
python scripts/review_dataset_d3_1.py review --group unflagged --split validation `
  --language nepali_devanagari --order nepali-first --limit 50 --status pending

# 2. Train Nepali unflagged (highest expected yield)
python scripts/review_dataset_d3_1.py review --group unflagged --split train `
  --language nepali_devanagari --order nepali-first --limit 50 --status pending

# 3. Genuine code-switching candidates (expect many needs_review; see §4)
python scripts/review_dataset_d3_1.py review --group unflagged --split train `
  --language nepali_english_mixed --order nepali-first --limit 50 --status pending

# 4. English train, then Romanized Nepali (tracked separately)
python scripts/review_dataset_d3_1.py review --group unflagged --split train `
  --language english --order nepali-first --limit 50 --status pending
python scripts/review_dataset_d3_1.py review --group unflagged --split train `
  --language romanized_nepali --order nepali-first --limit 50 --status pending

# 5. Translation candidates (small, senior review; §4)
python scripts/review_dataset_d3_1.py review --group translations `
  --limit 50 --status remaining

# After every batch:
python scripts/review_dataset_d3_1.py progress --write
```

Use `--preview-only` to inspect a would-be batch without deciding. Record
the include yield per batch (language/split) — it is the input to the
capacity re-estimate in §6. Do not batch-approve from previews, flags, or
screening scores.

## 3. Translation and language quality (Phase 4)

- Broken-translation candidate queue: **37** records. Audit also flags
  **25,707** conversations containing translation-task messages; the D3 AI
  baseline already excluded 21 translation defects (AI judgment, not human).
- Screening observed recurrent defects: translated programming keywords,
  system/language mismatches, trailing `nan` noise, MT-styled Nepali.
- Rules for every translation/language-instruction candidate:
  1. Review only in translation-focused batches (`--group translations`,
     or `--audit-flag translation_task_candidate` in the quality queue).
  2. The human reviewer confirms **semantic correctness, requested target
     language/script, and natural Nepali phrasing** from the full
     conversation; the recorded reason must say so explicitly.
  3. Never approve a machine translation as-is, and never convert an AI
     translation/suggestion into training data. Fabricated translations are
     prohibited; legitimately commissioned human translations need
     provenance (translator, date, consent/license) recorded before review.
  4. Optionally record human assistant-language labels on the overlay
     manifest copy via `dataset_review_d2.py set-language-review`
     (reason required); the final builder reports these tokens separately
     from heuristic counts.
- Language accounting is kept separate throughout: Nepali Devanagari,
  English, Nepali-English mixed, Romanized Nepali, uncertain — at record
  level (heuristic) and at supervised-token level (B1), in
  `language_distribution.json` / `token_distribution.json` of each build.

## 4. Source capacity (Phase 5)

Counts below are from the B1 audit of the hash-verified sources
(`results/dataset_audit_v2/dataset_audit.json`). Conversation-level and
token-level shares measure different things — most "mixed" conversations
contain only a short foreign-language turn, so sustained code-switching
supply is much smaller than the mixed conversation count suggests.

| Class (B1 heuristic) | Train conversations | Validation conversations | Train supervised-token share |
|---|---:|---:|---:|
| Nepali Devanagari | 52,473 | 1,951 | 73.5% |
| English | 34,185 | 1,387 | 22.1% |
| Nepali-English mixed | 30,329 | 1,016 | 3.1% |
| Romanized Nepali | 413 | 4 | 0.34% |
| Uncertain | 614 | 19 | 0.93% |

Structurally usable for SFT: 117,547 train + 4,357 validation. B1 metadata
categories (preparation sampling, **not** ground truth) are 45% Nepali /
35% English / 20% mixed by design.

**Can the source support 10,000–20,000 approved training conversations?**
By raw count, yes for Nepali and English (52k / 34k conversation-level
candidates); by genuine code-switching and Romanized Nepali supply, no —
those need targeted human verification and probably new commissioned data.
The binding constraint is **human review capacity and yield**, not source
count:

- Observed human pace (hard mismatch queue, 2026-12-07): 9 decisions in
  ~36 min ≈ 4 min/record. Clean unflagged batches should be faster but
  are unmeasured; plan with 1.5–4 min/record.
- AI screening include-candidate rate was 47% on a stratified packet
  (oversamples rare classes; **not** a human yield estimate). Planning
  range only: assume 40–60% human include yield until the first 500 human
  decisions say otherwise, then re-estimate from `progress --write` data.
- Pilot-ready target (builder defaults): **2,000 train + 250 validation**
  human-approved → roughly 3,750–5,600 reviews → **~95–375 reviewer-hours**.
- 10,000–20,000 train approvals → ~17,000–50,000 reviews →
  **~425–3,300 reviewer-hours**: unrealistic for one reviewer. Options, in
  order: (a) phased target 2,000 → 5,000 with yield re-estimation;
  (b) add trained reviewers with spot double-review for agreement checks;
  (c) commission native-speaker-written Nepali/code-switching
  conversations with recorded consent/license and full human review —
  never machine-translated filler presented as approved data.

## 5. Final dataset pipeline (Phase 6)

`scripts/build_final_dataset.py` (new) builds from the overlay manifest +
append-only human history + baseline manifest and the protected sources:

- Verifies protected source SHA-256, full manifest coverage, history
  sequence/reasons/reviewers, the baseline→human decision chain, and
  manifest↔latest-human-event agreement. Any failure aborts before writing.
- Accepts **only** records whose latest human event is `include`. Output:
  `train.jsonl`, `validation.jsonl` (original lines, byte-preserved, split
  isolated), `approval_manifest.jsonl`, `sha256_manifest.json`,
  `language_distribution.json`, `token_distribution.json`,
  `exclusion_report.json`, `build_report.json`, `readiness_report.json/.md`.
- Fails safely: duplicate approved content across/within splits or
  Unicode replacement characters abort the build; below-threshold builds are
  written only as NOT READY inspection artifacts and the CLI exits 2.
  Existing output files are never overwritten without `--overwrite`
  (prefer a fresh dated output directory per rebuild).

Rebuild procedure after each review/export cycle:

```powershell
python scripts/review_dataset_d3_1.py export
# copy baseline manifest to a NEW overlay path, apply the _d2 export with
# --replace-existing (see docs/dataset_review_d3_1.md), then:
python scripts/build_final_dataset.py `
  --manifest data/experiments/<new-overlay>/review_manifest.jsonl `
  --human-history data/experiments/<new-overlay>/human_decision_history.jsonl `
  --baseline-manifest data/experiments/final_training_readiness/baseline_review_manifest.jsonl `
  --output-dir data/experiments/final_dataset_<date>
```

## 6. Exact next human-review actions

1. Finish the active mismatch batch (**19 records remain**, position
   31/50, next key `d2|train|582|20783f4a-694c-401e-9493-4b71f3a53426`):
   either `python scripts/review_dataset_d3_1.py resume`, or fill the
   generated packet (`packet_remaining19.md`) in order and run
   `import-packet` (§2.3). The UI/packet labels every existing decision as
   HUMAN vs AI-baseline.
2. Run validation batches first (`--split validation`, Nepali unflagged,
   `--order nepali-first`) until ≥250 validation includes exist. Validation
   source is only 4,377 records; do not borrow train records into it.
3. Run train batches in the §2 order (Nepali unflagged → mixed →
   Romanized → English → translations), recording yield per batch.
4. Decide the `<think>`-block policy explicitly (the mixed stratum's main
   blocker) and record it in reviewer reasons; until then mark them
   `needs_review`, not include.
5. After each ~500 new human decisions: `progress --write`, re-estimate
   yield/capacity (§4), export, rebuild overlay, rerun the final builder
   into a fresh directory, and update the counts in §"Current status".
6. Training stays blocked until the builder reports READY (exit 0) and
   `docs/training_preflight.md` passes in full.

## 7. Automated policy mode (owner decision, 2026-12-14)

The project owner explicitly replaced per-record human approval with an
automated-only policy (`scripts/build_automated_dataset.py`,
provenance `automated_validation_v1`). This mode is separate from the
human mode (§5–6, unchanged): records it emits are **automated-approved,
never human-approved**, and the two builders must never be mixed in one
output directory. The CLI refuses to run without
`--i-understand-this-is-automated-not-human`.

Deterministic eligibility (all must pass): SFT-structurally usable;
no replacement/control characters or standalone `nan` markers; no
`<think>` blocks; not a translation-task candidate; B1 language-pair
consistent (system target / user language vs assistant) with no broken
translation; assistant language certain (not `uncertain`); no B1 quality
flags (incomplete/repetitive/prompt-echo/nonsensical candidates);
≤1,024 content tokens; not an exact duplicate within or across splits.

Run on the full protected sources on 2026-12-14 (exit 0,
`AUTOMATED_READY` vs the same ≥2,000 / ≥250 thresholds), output in
`data/experiments/final_dataset_automated/` (git-ignored):

| Split | Eligible | Nepali Devanagari | English | Mixed | Romanized |
|---|---:|---:|---:|---:|---:|
| Train | 69,167 | 48,692 records / 79.8% tokens | 18,742 / 18.9% | 767 / 1.1% | 966 / 0.2% |
| Validation | 2,855 | 1,793 / 73.0% | 1,013 / 26.1% | 24 / 0.9% | 25 / 0.1% |

Largest train exclusions: translation-task 24,834; uncertain assistant
language 10,251; language mismatch 8,290; repetitive pattern 2,946;
standalone `nan` 2,406; incomplete answer 2,194; `<think>` blocks 1,239;
not structurally usable 467. Exact-duplicate eligible content: 0.

**Limitations (read before training):** deterministic passing does not
prove factual correctness, natural Nepali phrasing, or translation
adequacy, and B1 heuristics can misclassify code-switching/Romanized
Nepali. The automated pool is a rule-screened corpus, not a
human-verified corpus. Kaggle synchronization of this payload and the
`RUN_PILOT` flip remain separate preflight steps
(`docs/training_preflight.md`).
