# Stage D3.2 AI-assisted dataset triage

This stage organizes the existing D2 candidate queues and D3/D3.1 review state
for efficient human review. It does not create, change, or apply decisions.
Each assessment record retains the full original conversation and stable
composite key.

## Generate local reports

From the repository root in PowerShell:

```powershell
python .\scripts\triage_dataset_d3_2.py
```

By default, the command creates a new directory at
`results\stage_d3_2_triage_review_ready\` and refuses to overwrite an existing one. The
default unflagged sample is 100 conversations without a D3.1 human decision,
selected by a deterministic SHA-256 rank with seed `1729`. Change it explicitly
with `--unflagged-sample-size` and `--unflagged-seed`.

Do not use the earlier exploratory bundle at
`results\stage_d3_2_triage\`: its remaining-review queue omitted records with
unverified Stage D3 baseline `include`/`exclude` statuses. It is retained
unchanged; the `stage_d3_2_triage_review_ready` bundle includes every candidate
without a D3.1 human decision.

The reports include:

- `triage_assessments.jsonl`: complete source record, system/user/assistant
  messages, original metadata, stable key, flags, D3 baseline decision,
  D3.1 human state, triage prompt, signal confidence, and review priority for
  the unique flagged union plus the unflagged sample.
- `remaining_human_review_queue.jsonl`: records still eligible for human
  review under the current D3 baseline, plus the sampled unflagged records.
- `review_groups.jsonl`: shared signal/source/split/system/language patterns
  with representative examples. Groups are organizational only; every
  record requires an independent decision.
- `repeated_response_groups.jsonl`: repeated-response hash groups and sample
  stable keys.
- `review_coverage.json`, `decision_statistics.json`,
  `language_quality_report.json`, and `review_progress.json`.
- `triage_summary.md`, `triage_config.json`, `integrity_report.json`, and
  `training_readiness_report.json`.

The triage assessment is a conservative checklist synthesized from B1 audit
signals, metadata, existing D3 notes, and heuristic language labels. Confidence
describes the presence of a review signal only; semantic quality, factual
correctness, Nepali grammar, translation accuracy, and safety are **not**
verified. No model checkpoint is loaded and no model inference, training, or
evaluation is performed. A triage signal is never an include/exclude decision.

## Human review

The existing D3.1 CLI remains the decision interface. It displays the full
conversation and requires an explicit decision and non-empty reason:

```powershell
python .\scripts\review_dataset_d3_1.py review `
  --group mismatch --limit 50 --status remaining
```

Other useful batches:

```powershell
# The 15 translation cases still marked needs_review by D3
python .\scripts\review_dataset_d3_1.py review `
  --group translations --limit 50 --status remaining

# Repetition and marker candidates
python .\scripts\review_dataset_d3_1.py review `
  --group quality --limit 50 --status remaining --audit-flag repeated_assistant_response_candidate
python .\scripts\review_dataset_d3_1.py review `
  --group quality --limit 50 --status remaining --audit-flag standalone_nan_marker

# Deterministic unflagged sample
python .\scripts\review_dataset_d3_1.py review `
  --group unflagged --limit 50 --status remaining --seed 1729
```

To filter by split, heuristic language, or source dataset, add `--split`,
`--language`, or `--source-dataset`. Use `--status remaining` to include records
whose Stage D3 baseline says `include` or `exclude` but which have no D3.1 human
decision yet; `pending` intentionally omits those baseline decisions. These
labels and filters are not ground truth. Use `resume` after interruption and
`progress --write` to save a timestamped progress report.

Batch selection, grouping, and triage output do not change D3 decisions.
Changes require a reviewer to choose `include`, `exclude`, or `needs_review`,
provide a reason, and explicitly confirm replacement of an existing decision.
Validation decisions remain isolated and cannot enter a training dataset.

## Approval boundary

No final curated training dataset is built by D3.2. The D3.1 export produces
an append-only history and a D2-compatible decision projection; it does not
apply either to the existing D3 manifest automatically. Dataset construction
must wait for explicit user approval after review.

The `training_readiness_report.json` is intentionally blocked. Checkpoint
loading, GPU/storage preflight, optimizer/AMP verification, and experiment
launch commands are deferred until the dataset is reviewed and approved. The
two planned 300-successful-update arms are recorded for planning only; neither
was started.
