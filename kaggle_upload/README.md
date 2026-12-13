# GPT-2 Nepali-English SFT Kaggle bundle

This bundle contains the GPT-2 SFT code, tokenizer cache, original source
splits, the 10K SFT initialization checkpoint, and a separate approved-data
build under `data/experiments/final_training_readiness/`.

## Current readiness

The current approved training file contains 9 records. The approved validation
file is empty, and 121,874 source records remain unresolved or unreviewed (with a
200-record stratified screening packet completed under
`results/final_training_readiness/screening_sample_200.jsonl`, kept separate from
human approvals). The bundle is therefore **not ready for training**. The
notebook keeps `RUN_PILOT = False` and refuses to launch without non-empty
approved training and validation files.

## Kaggle input and outputs

Attach this bundle as a Kaggle dataset. The notebook expects it at
`/kaggle/input/datasets/arjunbhattarai123/gpt2-124m-bilingual-sft/kaggle_upload`.
Mounted inputs are read-only; checkpoints, metrics, and other outputs belong
under `/kaggle/working/final_training_readiness`.

The notebook is `kaggle_sft_train.ipynb`. It uses the approved data files:

```text
data/experiments/final_training_readiness/approved_build/train.jsonl
data/experiments/final_training_readiness/approved_build/validation.jsonl
```

The latter is intentionally empty until validation records receive explicit
approval. Do not copy original validation records into training.

## Pilot command (only after approval)

The notebook is set to `RUN_PILOT = False`. After approved train and validation
files have been rebuilt and synchronized, the guarded command is equivalent to:

```text
python scripts/train_sft.py \
  --train-path data/experiments/final_training_readiness/approved_build/train.jsonl \
  --val-path data/experiments/final_training_readiness/approved_build/validation.jsonl \
  --init-checkpoint checkpoints/gpt2_bilingual_sft_10k.pt \
  --max-steps 300 \
  --num-epochs 10000 \
  --checkpoint-path /kaggle/working/final_training_readiness/gpt2_bilingual_sft_pilot_latest.pt \
  --best-checkpoint-path /kaggle/working/final_training_readiness/gpt2_bilingual_sft_pilot_best.pt \
  --metrics-path /kaggle/working/final_training_readiness/sft_training_metrics.csv
```

`--init-checkpoint` loads model weights only and starts fresh optimizer,
scheduler, scaler, and update state. Do not add `--auto-resume` or
`--resume-checkpoint`; the training code refuses unsafe resume states and does
not silently fall back to a fresh run. `--max-steps` counts successful
optimizer updates.

Kaggle supplies CUDA-enabled PyTorch. Do not replace it using this bundle's
requirements. Install only missing non-PyTorch dependencies, such as
`tiktoken==0.12.0`.

## Contents and checks

- `scripts/train_sft.py`: SFT training CLI with checkpoint-resume safeguards.
- `scripts/inference.py`: interactive inference CLI with optional system prompt.
- `scripts/compare_checkpoints.py`: checkpoint comparison CLI supporting arbitrary
  checkpoint counts and labels (`--checkpoint LABEL=PATH` or `--checkpoints ...
  --labels ...`); requires a non-empty validation split and is not run by the
  training notebook.
- `scripts/audit_bilingual_sft.py` and `scripts/dataset_review_d2.py`:
  dataset audit and approved-only dataset preparation.
- `data/evaluation/stage_b2_prompts.json`: fixed prompts for the optional
  checkpoint comparison script.
- `src/llm/`: model, tokenizer, SFT serialization, training, decoding, and
  inference modules.
- `data/experiments/final_training_readiness/`: derived train/validation
  files, manifest, provenance, decision history, and curation reports.
- `tokenizer_cache/`: cached GPT-2 tokenizer assets.
- `checkpoints/`: existing pretrained, 10K SFT, and 100K SFT checkpoints.

Focused regression tests are under `tests/`. Run from this directory with:

```text
python -m pytest -q -p no:cacheprovider tests
```

The notebook and tests have not been run on Kaggle. Local checks do not verify
Kaggle runtime, GPU availability, or cloud storage behavior.
