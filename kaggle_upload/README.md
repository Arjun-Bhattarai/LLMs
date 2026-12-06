# GPT-2 124M bilingual SFT upload bundle

This bundle contains the GPT-2 124M model, the WikiText-pretrained
`gpt2_wikitext_1M.pt` checkpoint, GPT-2 BPE tokenizer cache, bilingual
train/validation JSONL, and a separate supervised fine-tuning (SFT) pipeline.
The original WikiText pretraining code is not used or modified by SFT training.

## Kaggle setup

Upload this folder as a Kaggle dataset and attach it to a GPU notebook. The
included script discovers the bundle root, adds `src/` to Python's import path,
and configures the bundled tokenizer cache. Run the following in a notebook
cell after adjusting the dataset mount path:

```python
from pathlib import Path
import subprocess
import sys

BUNDLE = Path("/kaggle/input/<your-upload-dataset>")
subprocess.run(
    [
        sys.executable,
        str(BUNDLE / "scripts" / "train_sft.py"),
        "--train-path", str(BUNDLE / "data" / "bilingual_sft" / "train.jsonl"),
        "--val-path", str(BUNDLE / "data" / "bilingual_sft" / "validation.jsonl"),
        "--init-checkpoint", str(BUNDLE / "checkpoints" / "gpt2_wikitext_1M.pt"),
        "--checkpoint-path", "/kaggle/working/gpt2_bilingual_sft_latest.pt",
        "--best-checkpoint-path", "/kaggle/working/gpt2_bilingual_sft_best.pt",
        "--metrics-path", "/kaggle/working/sft_training_metrics.csv",
    ],
    check=True,
)
```

Install the direct dependencies from this directory's `requirements.txt` if
they are not already available in the Kaggle environment. The checkpoint and
training outputs should be written to `/kaggle/working`, not the read-only
input dataset mount.

## Training and resuming

The CLI defaults to the included bilingual dataset and pretrained checkpoint.
It tokenizes English, Nepali, and mixed-language conversations with the
50,257-token GPT-2 BPE vocabulary. System/user text and role markers are masked
from loss; assistant response tokens and the final end-of-text token are
supervised. Padding is excluded with attention masks, and examples are limited
to the GPT-2 1,024-token context (oversized complete turns are rejected rather
than truncated).

Tune training with options such as `--batch-size`, `--grad-accum-steps`,
`--num-epochs`, `--max-steps`, `--lr`, `--eval-freq`, and `--grad-clip`.
Training saves the latest and best validation checkpoints, metrics, optimizer
and scheduler states, and RNG state. To continue from an SFT checkpoint, use:

```text
--resume-checkpoint /kaggle/working/gpt2_bilingual_sft_latest.pt
```

Alternatively, `--auto-resume` resumes from `--checkpoint-path` when that file
exists. `--init-checkpoint` is used only to initialize a new SFT run; it must
not point at an SFT resume checkpoint.

For a quick smoke test, restrict the run using `--max-train-examples`,
`--max-val-examples`, and `--max-steps`. The included test suite uses small
synthetic GPT-2 models and does not load or train the full 124M checkpoint.

## Bundle contents

The SFT entrypoint is `scripts/train_sft.py`; dataset serialization and
assistant-only labels are in `src/llm/preprocessing/sft_dataset.py`; the
standalone training loop is `src/llm/training/sft_trainer.py`. The model,
attention, and transformer modules support padding masks while preserving the
existing no-mask WikiText behavior. Only the files needed by this workflow,
the requested dataset, checkpoint, dependencies, and tokenizer assets are
included; raw source corpora and unrelated training artifacts are omitted.
