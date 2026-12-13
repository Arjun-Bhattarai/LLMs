# Stage D2 dataset review

This workflow creates review-only queues and, after explicit decisions, a
separate derived training file. It does not edit the source JSONL files,
checkpoints, or existing reports, and it does not start training.

## Generate the review artifacts

From the repository root in PowerShell:

```powershell
python .\scripts\dataset_review_d2.py generate
```

By default this reads `data\bilingual_sft\train.jsonl` and
`data\bilingual_sft\validation.jsonl`, checks their SHA-256 values against the
B1 report at `results\dataset_audit_v2\`, and writes to the new directory
`results\dataset_review_d2\`.

The outputs are:

- `language_mismatch_candidates.jsonl`
- `broken_translation_candidates.jsonl`
- `structural_quality_candidates.jsonl`
- `review_manifest.jsonl`
- `review_queue_report.json`
- `source_language_distribution.json`
- `integrity_report.json`

Every queue row contains the original record, metadata, source split and line,
the original conversation ID, source hash, B1 reasons, and the same B1
per-message language heuristic and evidence. Candidate flags are not verified
errors. The manifest contains every source record with `decision: null`; no
record is approved by default.
Repeated-response candidate rows also carry normalized assistant-response
hashes using B1's existing normalizer, so rows belonging to the same repeated
response can be grouped without treating the flag as a verified defect.

Original conversation IDs repeat in the source files, including across splits.
For that reason the manifest key is `stable_conversation_id`, formed from the
split, source line number, and original ID. The original ID remains unchanged
in `conversation_id`. The queue report counts duplicate original IDs; the
composite key ensures one record's decision cannot overwrite another's.

## Review decisions

Use the stable ID from a queue row or manifest row. Every decision requires a
reason:

```powershell
python .\scripts\dataset_review_d2.py set-decision `
  .\results\dataset_review_d2\review_manifest.jsonl `
  'd2|train|123|original-id' include `
  --reason "Reviewed the complete conversation and approved it."
```

The allowed decisions are `include`, `exclude`, and `needs_review`. A decision
can be changed only with `--replace-existing`; `needs_review`, null, and
unreviewed records are never included in the derived training data.
For multiple decisions, prepare a JSONL file with exactly these fields on each
line and apply it once; duplicate IDs, invalid decisions, missing reasons, and
previous decisions are rejected unless replacement is explicitly enabled:

```json
{"stable_conversation_id":"d2|train|123|original-id","decision":"include","reason":"Reviewed and approved."}
{"stable_conversation_id":"d2|validation|45|another-id","decision":"needs_review","reason":"Needs a second reviewer."}
```

```powershell
python .\scripts\dataset_review_d2.py apply-decisions `
  .\results\dataset_review_d2\review_manifest.jsonl `
  .\review_decisions.jsonl
```

Optional human-verified assistant-message labels can be recorded separately.
They require a reason and do not alter the original text or its existing
metadata:

```powershell
python .\scripts\dataset_review_d2.py set-language-review `
  .\results\dataset_review_d2\review_manifest.jsonl `
  'd2|train|123|original-id' 2 nepali_english_mixed `
  --reason "The assistant message intentionally uses both languages."
```

The message index is zero-based. Replacing an existing language review also
requires `--replace-existing`.

## Build the approved derived dataset

After review, run:

```powershell
python .\scripts\dataset_review_d2.py build-derived
```

The builder validates manifest uniqueness, decisions and reasons, complete
source coverage, source hashes, IDs, split and line references, and reviewed
message indexes. It writes only explicitly included **training** records to
`data\experiments\stage_d2_approved\train.jsonl`, preserving each selected
source line's original bytes and order. Validation records are never copied to
training; even an `include` decision for a validation record is counted but
not used for training. The output includes `build_report.json` and
`language_distribution.json`. The decision and language-review commands
require `--reason "..."` and require `--replace-existing` to explicitly change
a previous decision or language review.
The latter reports B1 assistant-token counts from actual assistant text and
separately counts tokens with reasoned, human-entered message labels. It does
not force target language ratios or use conversation metadata as language
ground truth. Heuristic counts are not semantic language identification or
proof of fluency.

If there are no explicitly included training records, no derived dataset is
written. Existing output files are protected by default. `--overwrite` only
replaces the known output files for that command; unrecognized files in the
output directory cause a refusal even with the option. Queue regeneration also
refuses to replace a manifest containing any decisions or language labels;
choose a new output directory to preserve that review progress.

## Limitations

- The B1 classifier is based on script and lexical cues. It can miss real
  code-switching and confuse Romanized Nepali, loanwords, or short messages.
- Language mismatch, broken translation, repeated response, corruption,
  incomplete answer, and similar flags are review candidates only.
- Human-reviewed labels are useful for token accounting but do not evaluate
  answer correctness, Nepali fluency, or translation quality.
- The derived dataset contains only included training records. Continue using
  the original validation file as validation; it is not part of this builder's
  output.
