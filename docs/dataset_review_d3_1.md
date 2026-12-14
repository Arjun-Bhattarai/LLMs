# Stage D3.1 human review workflow

This workflow adds an interactive, resumable reviewer on top of the existing
D2 queues and the D3 manifest. It never edits the original datasets, D2 queues,
D3 manifest, validation split, or checkpoints. Session decisions are stored in
a new D3.1 session directory and exported separately.

Language labels and audit flags are review aids only. Review the system
instruction, the complete user/assistant exchange, and the answer together.
Do not approve an example because it merely passes structural checks. Do not
reject Romanized Nepali or mixed-script content based only on a heuristic.

## Start a session

From the repository root in PowerShell:

```powershell
python .\scripts\review_dataset_d3_1.py init
```

By default this creates `results\stage_d3_1_human_review\`. It reads and
hash-checks the D2 queue files, D3 review manifest, and original train and
validation files. It refuses to overwrite an existing session. Initialization
creates no review decisions; it writes an initial progress snapshot.

## Review batches

Interactive batches contain 50–100 records. The default priority is:

1. Language mismatch queue.
2. Translation candidates still marked `needs_review` in D3.
3. Structural and quality queue.
4. A deterministic sample of unflagged records if earlier groups do not fill
   the batch.

The default status is `pending`: no D3.1 human decision yet, with the D3
baseline decision either undecided or `needs_review`. Previously included or
excluded D3 records are not presented by default.

```powershell
python .\scripts\review_dataset_d3_1.py review --group priority --limit 50
```

Filters can be combined:

```powershell
python .\scripts\review_dataset_d3_1.py review `
  --group mismatch --limit 50 --split train `
  --language nepali_devanagari `
  --audit-flag language_mismatch_candidate `
  --status pending --source-dataset sft_clean
```

Available groups are `mismatch`, `translations`, `quality`, `unflagged`,
`priority`, and `all`. `--split` accepts `train` or `validation`;
`--language` accepts an existing B1 heuristic label; `--audit-flag` may be
specified more than once; and `--source-dataset` matches the source metadata
value case-insensitively. A language filter is based on assistant-message
heuristics and is not ground truth.

For each record the interface prints its composite key, source dataset, split,
system instructions, all messages, language labels, audit flags, and current
decision/reason. It also prints the decision **source**: `D3.1 HUMAN decision`
(with reviewer and timestamp) versus `D3 BASELINE (AI/heuristic suggestion,
NOT a human decision)` — baseline suggestions must never be mistaken for
prior human approval. Enter `i`, `e`, or `n` for `include`, `exclude`, or
`needs_review`; enter a non-empty reason. `s` skips the record, and `q` pauses
the batch. If a record already has a decision, the interface requires an
explicit confirmation before changing it. Validation decisions remain
validation-only; they are never copied into training.

Batch ordering (`--order`, default `file`) can prioritize the records most
likely to yield a Nepali-first dataset:

```powershell
python .\scripts\review_dataset_d3_1.py review --group unflagged --split train `
  --language nepali_devanagari --order nepali-first --limit 50 --status pending
```

`nepali-first` orders by assistant-language heuristic (Nepali Devanagari,
then mixed, Romanized, English, uncertain), defers records with hard
corruption/structure flags, and prefers more assistant turns within a tier.
Ordering is presentation only — never a quality score or a decision. See
`docs/bilingual_dataset_readiness.md` for the recommended batch sequence.

### Example review interaction

```text
Key: d2|train|123|...
Split: TRAIN
System instructions:
...
Complete conversation:
...
Decision [i=include/e=exclude/n=needs_review/s=skip/q=quit]: n
Reason (required): Check whether this code-switch is natural Nepali.
```

The example is illustrative; it does not record a decision.

## Resume, progress, and export

If interrupted with `q` or by closing the terminal, the active batch is saved.
Resume it with:

```powershell
python .\scripts\review_dataset_d3_1.py resume
```

Show progress, or save a timestamped progress JSON:

```powershell
python .\scripts\review_dataset_d3_1.py progress
python .\scripts\review_dataset_d3_1.py progress --write
```

Progress distinguishes the D3 baseline decisions from D3.1 human decisions.
It reports unique flagged candidates plus the saved unflagged sample, counts
by source/split/language/audit flag, exclusion reasons, and assistant-token
counts for human-included **training** records only. Validation includes are
reported separately and never contribute to training token counts.

Export the latest human decisions as two new, non-overwriting files:

```powershell
python .\scripts\review_dataset_d3_1.py export
```

The `*_review.jsonl` export contains timestamps, reviewer, reason, and the
previous decision. The `*_d2.jsonl` projection has the exact three-field
schema accepted by D2 `apply-decisions`. The append-only
`decision_history.jsonl` remains the source audit trail, including every
change. To merge decisions, first copy the D3 manifest to a new path and apply
the D2 projection to that copy; do not overwrite the original D3 manifest:

```powershell
Copy-Item .\data\experiments\stage_d3\review_manifest.jsonl `
  .\data\experiments\stage_d3\human_review_manifest.jsonl
python .\scripts\dataset_review_d2.py apply-decisions `
  .\data\experiments\stage_d3\human_review_manifest.jsonl `
  .\results\stage_d3_1_human_review\exports\<export-name>_d2.jsonl `
  --replace-existing
```

Use `--replace-existing` only after inspecting the exported decisions. The
separate D3.1 history file preserves the previous and replacement decisions.
The workflow does not build a derived training dataset.

## Review packets (offline batch reviewing)

For faster human review, generate a Markdown packet for the next batch
(the remaining active-batch records, or a newly selected batch when none is
active). Generating a packet saves **no** decisions:

```powershell
python .\scripts\review_dataset_d3_1.py packet `
  --output results\stage_d3_1_human_review\packets\packet_1.md
# Fresh batch selection also accepts --group/--split/--language/--order etc.
```

Each record in the packet shows the complete conversation, language labels,
flags, and decision provenance, followed by one editable line:

```text
DECISION: d2|train|123|... | decision: pending | reason:
```

Replace `pending` with `include`, `exclude`, or `needs_review` and write a
meaningful reason on the same line, working **in order from the first
record**. Then import through the official workflow:

```powershell
python .\scripts\review_dataset_d3_1.py import-packet `
  results\stage_d3_1_human_review\packets\packet_1.md --reviewer <your-name>
```

Import safety guarantees: the packet header carries the history hash, event
count, and start position at generation time; import refuses stale packets
(history changed since generation), out-of-order or mismatched records,
records that already have a human decision, invalid decisions, and empty
reasons — all validated before the first append. Filled decisions are
appended contiguously from the top via the same `save_decision` path as the
interactive UI (append-only, fsynced, chain-validated); the first
`pending`/blank line stops the import and later lines are ignored that
round, leaving those records pending. Importing advances the active-batch
position over the filled prefix exactly like interactive decisions.

## Session safety

- Session initialization fails if the destination already exists; use `resume`
  for an existing session.
- Source, queue, and baseline hashes are verified each time a session is
  loaded. A changed input blocks review rather than silently mixing versions.
- The append-only event log records the previous decision, new decision,
  timestamp, reviewer, and reason.
- Duplicate composite keys, malformed history, invalid decisions, missing
  reasons, and stale concurrent session state are rejected.
- `active_batch.json` makes a paused batch resumable. `sampled_unflagged.jsonl`
  records the deterministic unflagged sample so progress is reproducible.
- No review decision is made by batch selection, filtering, or progress
  reporting.
