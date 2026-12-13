# Bilingual conversational dataset preparation

## Dataset structure

`data/merged_dataset.jsonl` is a UTF-8 JSON Lines file. Each non-empty line
contains a record with a `conversations` array; each turn has `from` and
`value` fields. The pipeline maps `system` to `system`, `human` to `user`, and
`gpt` to `assistant`. Turn order and Nepali Unicode are preserved. Empty turns
are skipped, while records with malformed turns, unsupported speakers, invalid
JSON, or no assistant response are reported and omitted.

Exact duplicate conversations are removed before a seeded hash-based
train/validation split. The command writes records as it streams and keeps only
duplicate fingerprints in memory. If a small sample would leave one partition
empty, it moves one unique example so both partitions can be exercised. The
report includes counts, split sizes, malformed examples (first 20), and a check
that no conversation occurs in both splits. No WikiText data is included in
this conversational dataset.

## Local preparation (Windows PowerShell)

From the repository root, prepare a small sample first:

```powershell
python scripts/prepare_sft_data.py --max-examples 1000 --validation-split 0.02 --seed 42
```

Prepare the full input when ready:

```powershell
python scripts/prepare_sft_data.py --input data/merged_dataset.jsonl --output-dir data/sft --validation-split 0.02 --seed 42
```

Choose a different input or destination as needed:

```powershell
python scripts/prepare_sft_data.py --input D:\datasets\nepali_chat.jsonl --output-dir data\sft --max-examples 5000 --validation-split 0.05 --seed 123
```

The command writes:

- `data/sft/train.jsonl`
- `data/sft/validation.jsonl`
- `data/sft/dataset_report.json`

Each output conversation uses `{"messages":[{"role":"user"|"assistant"|"system","content":"..."}]}`.

## Existing model and tokenizer

The project already uses the `tiktoken` GPT-2 BPE through
`llm.preprocessing.bpe.GPT2Tokenizer`. Its 50,257 token IDs match both the
configured model vocabulary and the pretrained checkpoint embedding shape
`(50257, 768)`. English, Devanagari Nepali, and mixed text all round-trip
through encode/decode without loss. GPT-2 BPE has no unknown-token fallback;
unfamiliar scripts are represented by existing byte/subword pieces. The
tokenizer and `checkpoints/gpt2_wikitext_1M.pt` are not modified.

The existing plain-text WikiText `GPTDataset` and loader remain a separate
supported path. `SFTConversationDataset` provides token IDs and labels where
non-assistant content, role prefixes, and padding use `-100`, ready for a
future causal loss with `ignore_index=-100`. Role labels are ordinary text, so
there are no vocabulary or architecture changes. This module prepares data; it
does not implement or run training.

## Read-only bilingual SFT audit

The Stage B1 audit reports role-specific language heuristics, supervised
assistant-token counts, conversation structure, duplicates, and response
quality candidates without editing or relabeling the source JSONL files:

```powershell
python scripts/audit_bilingual_sft.py
```

By default, it reads `data/bilingual_sft/train.jsonl` and
`data/bilingual_sft/validation.jsonl`, then writes JSON, Markdown, and a
flagged-record JSONL review file under `results/dataset_audit_v2/`. To use
different copies or output location:

```powershell
python scripts/audit_bilingual_sft.py --train-path data/bilingual_sft/train.jsonl --validation-path data/bilingual_sft/validation.jsonl --output-dir results/dataset_audit_v2
```

The report's language classes are deterministic Unicode-script and lexical-cue
heuristics, not semantic language identification. Romanized Nepali and
translation tasks can be ambiguous, and mismatch, quality, and duplicate
findings are review candidates rather than verified errors. Existing dataset
metadata labels are shown separately and are not treated as ground truth. The
audit refuses to overwrite existing report files and never removes, modifies,
or relabels dataset records.

## Stage B2 inference and evaluation

Interactive inference uses the same `format_chat_prompt` serialization as SFT
training. An optional system instruction can be supplied without defining a
project-wide default:

```powershell
python scripts/inference.py --system-prompt "नेपालीमा उत्तर दिनुहोस्।"
```

The fixed Stage B2 prompt set and separate manual evaluation criteria are in
`data/evaluation/stage_b2_prompts.json`. Run the full validation evaluation by
default. The evaluator writes a new report set under
`results/stage_c_full_evaluation/` and refuses to overwrite a non-empty
results directory:

```powershell
python scripts/compare_checkpoints.py
```

For an explicit partial smoke test, choose a fresh output directory:

```powershell
python scripts/compare_checkpoints.py --eval-batches 2 --results-dir results/stage_b2_evaluation_smoke
```

The default comparison uses the pretrained checkpoint in
`kaggle_upload/checkpoints/` and both SFT checkpoints in `checkpoints/`.
Override all three together with `--checkpoints PRETRAINED SFT_10K SFT_100K`.
Results identify their full/partial validation scope, checkpoint and dataset
hashes, fixed prompt-set hash, seed, device, and runtime. Existing non-empty
evaluation directories are never overwritten.

## SFT training, evaluation, and current readiness

Supervised fine-tuning is implemented in `src/llm/training/sft_trainer.py` and
`scripts/train_sft.py` (with Kaggle execution workflows in `kaggle_sft_train.ipynb`).
The trainer preserves GPT-2 124M weights from `--init-checkpoint` with fresh
optimizer state when starting SFT, masks non-assistant tokens with `-100`, applies
single causal next-token shifting in `SFTBatchAdapter`, enforces the 1,024-token
context limit, and validates resume state integrity.

Evaluation in `scripts/compare_checkpoints.py` supports comparing any number of
arbitrarily named checkpoints (`--checkpoint LABEL=PATH` or `--checkpoints ...
--labels ...`) across identical validation batches and fixed prompts.

Dataset curation remains gated on human review: only explicitly approved
decisions in `data/experiments/final_training_readiness/approved_build/` enter
training or validation (`RUN_PILOT = False` until non-empty approved train and
validation sets exist).
