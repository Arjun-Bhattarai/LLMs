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

## What remains for SFT

A separately authored training stage will need to batch the SFT examples,
shift labels for next-token prediction consistently, compute cross-entropy
with `ignore_index=-100`, choose sequence truncation/padding policy, evaluate
validation loss, and save a new SFT checkpoint without replacing the original
WikiText checkpoint. No such training loop is part of this dataset integration.
