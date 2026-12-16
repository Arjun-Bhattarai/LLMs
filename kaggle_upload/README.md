# GPT-2 Nepali-English SFT Kaggle bundle

This bundle contains the GPT-2 SFT code, tokenizer cache, original source
splits, the automated-validation dataset build under
`data/experiments/final_dataset_automated_v2/`, and the earlier human-review
snapshot under `data/experiments/final_training_readiness/`. No `.pt`
checkpoints are bundled (by design): upload checkpoint files such as
`gpt2_bilingual_sft_100k.pt` and `gpt2_bilingual_sft_step_*.pt` to Kaggle as
separate datasets outside this bundle; the notebook searches `/kaggle/input`
for them.

## Current readiness

The notebook now targets the **automated-validation** build
(`final_dataset_automated_v2`): 69,167 train / 2,855 validation records,
status `AUTOMATED_READY`, provenance `automated_validation_v1` (never
labelled human; deterministic passing does not prove semantic quality).
The separate human-mode snapshot in this bundle (9 train / 0 validation,
2026-12-07) is **not** training-ready. The notebook keeps
`RUN_PILOT = False` and refuses to launch unless the automated readiness,
count, provenance, and SHA-256 manifest guards all pass.

## Kaggle input and outputs

Attach this bundle as a Kaggle dataset. The notebook expects it at
`/kaggle/input/datasets/arjunbhattarai123/gpt2-124m-bilingual-sft/kaggle_upload`.
Mounted inputs are read-only; checkpoints, metrics, and other outputs belong
under `/kaggle/working/final_dataset_automated_v2`.

The notebook is `kaggle_sft_train.ipynb`. It uses the automated data files:

```text
data/experiments/final_dataset_automated_v2/train.jsonl
data/experiments/final_dataset_automated_v2/validation.jsonl
```

Validation records are isolated and never copied into training. The final
notebook cell leaves exactly one checkpoint output,
`gpt2_bilingual_sft_step_<cumulative>.pt`; upload that single file to Kaggle
as its own dataset (outside this bundle) for the next session.

## Pilot command (only after approval)

The notebook is set to `RUN_PILOT = False`. After approved train and validation
files have been rebuilt and synchronized, the guarded command is equivalent to:

```text
python scripts/train_sft.py \
  --train-path data/experiments/final_dataset_automated_v2/train.jsonl \
  --val-path data/experiments/final_dataset_automated_v2/validation.jsonl \
  --init-checkpoint <separate-dataset>/gpt2_bilingual_sft_100k.pt \
  --max-steps 200000 \
  --num-epochs 10000 \
  --batch-size 1 --grad-accum-steps 1 \
  --eval-freq 5000 --eval-iter 20 --periodic-checkpoint-steps 5000 \
  --checkpoint-path /kaggle/working/final_dataset_automated_v2/gpt2_bilingual_sft_continue_latest.pt \
  --best-checkpoint-path /kaggle/working/final_dataset_automated_v2/gpt2_bilingual_sft_continue_best.pt \
  --metrics-path /kaggle/working/final_dataset_automated_v2/sft_training_metrics.csv
```

`--init-checkpoint` loads model weights only and starts fresh optimizer,
scheduler, scaler, and update state (the 100K checkpoint predates current
resume metadata, so true resume from it is rejected by design). This phase
runs 200,000 additional updates (300K cumulative including the prior 100K)
under an 11-hour session budget with periodic checkpoints; a later session
resumes the phase checkpoint with `--resume-checkpoint` and the *same*
`--max-steps`, dataset, and batch settings, which the trainer validates
strictly. Never change those settings between resume sessions.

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
- `data/experiments/final_training_readiness/`: human-mode snapshot (derived
  train/validation files, manifest, provenance, decision history, curation
  reports); not the notebook's current data path.
- `data/experiments/final_dataset_automated_v2/`: automated-validation build
  used by the notebook (train/validation JSONL, manifests, reports).
- `tokenizer_cache/`: cached GPT-2 tokenizer assets.
- No `checkpoints/` folder is bundled: upload `.pt` files as separate Kaggle
  datasets outside this bundle (the notebook searches `/kaggle/input`).

Focused regression tests are under `tests/`. Run from this directory with:

```text
python -m pytest -q -p no:cacheprovider tests
```

The notebook setup/guard cells have been run on Kaggle successfully (pilot
gate held, no training launched). Local checks do not verify Kaggle runtime,
GPU availability, or cloud storage behavior for a full training run.
