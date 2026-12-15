# 🦾 GPT-Style LLM from Scratch — GPT-2 Architecture, Weight Loading & Continued Pretraining

A complete end-to-end implementation of a **GPT-style decoder-only Large Language Model (LLM)** built with PyTorch from first principles.

This project focuses on understanding the internal mechanics of modern LLMs rather than treating them as black-box APIs. It implements the Transformer architecture, GPT-style tokenization and generation, GPT-2 weight loading, checkpointing, continued pretraining, supervised fine-tuning, instruction fine-tuning, and automated evaluation.

The project ultimately takes the custom GPT-2-compatible architecture, loads **OpenAI GPT-2 124M pretrained weights**, and performs **continued pretraining on WikiText-103**.

> This repository is an educational GPT-2 implementation and experimentation
> project. It is designed to make the training pipeline understandable and
> reproducible, not to compete with production-scale foundation models.

## 📚 Contents:

* [Highlights](#-highlights)
* [Quick Start](#-quick-start)
* [Architecture](#-architecture)
* [Training Experiments](#-training-experiments)
* [Kaggle GPU Training](#-kaggle-gpu-continued-training)
* [Text Generation](#-text-generation)
* [Fine-Tuning](#-fine-tuning-sms-spam-classification)
* [Testing](#-testing)
* [Project Structure](#-project-structure)
* [Project Status](#-project-status)

## 🚀 Quick Start

### Requirements

* Python 3.11 or newer
* PyTorch 2.0 or newer
* A CUDA-capable GPU is recommended for GPT-2 training
* `tiktoken` for GPT-2 BPE tokenization

Install the project dependencies from the repository environment, or install
the packages required by the specific workflow you want to run. The complete
training environment is substantially larger than the minimal inference
requirements.

### Choose a Workflow

| Goal | Recommended entry point |
| --- | --- |
| Learn the components | `notebooks/` |
| Run continued pretraining locally | `scripts/train.py` |
| Continue a Kaggle WikiText checkpoint | `continue_gpt2_training.ipynb` |
| Run bilingual SFT locally | `scripts/train_sft.py` |
| Prepare/review bilingual SFT data | `scripts/dataset_review_d2.py` & `scripts/review_dataset_d3_1.py` |
| Compare SFT/pretrained checkpoints | `scripts/compare_checkpoints.py` |
| Run guarded Kaggle SFT pilot | `kaggle_sft_train.ipynb` (bundle in `kaggle_upload/`) |
| Generate text / chat | `src/llm/inference/` and `scripts/inference.py` |
| Run the test suite | `tests/` |

The repository includes both instructional notebooks and reusable Python
modules. The notebooks explain the concepts step by step; the modules and
scripts provide the repeatable implementation.

---

## 🚀 Highlights

* 🧠 GPT-style decoder-only Transformer implemented from scratch in PyTorch
* 🔢 GPT-2 BPE tokenization using `tiktoken`
* ⚡ Scaled dot-product self-attention
* 🔒 Causal attention masking
* 🧩 Multi-head attention
* 📐 Custom LayerNorm implementation
* 🔥 GELU activation
* 🏗️ GPT-style Feed-Forward Networks
* 🔁 Residual connections
* 📍 Learned positional embeddings
* 🎯 Next-token prediction
* 📦 GPT-2 pretrained weight loading
* 🔄 Continued pretraining on WikiText-103
* 💾 Full model + optimizer checkpointing and training resumption
* 🎲 Temperature, Top-k and multinomial sampling
* 📊 Loss and perplexity evaluation
* 📨 SMS spam classification fine-tuning
* 🎓 Instruction fine-tuning with supervised learning
* 🧮 Padding-aware `ignore_index` loss masking
* 🤖 Automated response evaluation using a local Ollama model
* 🧪 Deterministic baseline-vs-trained model evaluation
* 🧱 Modular PyTorch architecture with tests

---

# 🧪 Training Experiments

This project contains two related experiments:

| Experiment | Initialization | Dataset | Status |
| --- | --- | --- | --- |
| Original baseline | Pretrained GPT-2 124M | WikiText-103 | Completed at 10K steps |
| Kaggle continuation | Original 10K checkpoint | WikiText-103 | Verified at 100K total steps |

The model is not trained from random initialization in the main experiment.
It starts from pretrained GPT-2 weights and adapts them to the WikiText-103
corpus through continued pretraining.

The reported results are intentionally separated by experiment. The original
10K run provides the documented baseline comparison, while the Kaggle section
records the later continuation checkpoint and its validation loss.

---

# 🧠 Architecture

The model follows a **decoder-only Transformer architecture inspired by GPT-2**.

```text
Input Text
    │
    ▼
GPT-2 BPE Tokenization
    │
    ▼
Token IDs
    │
    ├───────────────┐
    ▼               ▼
Token Embedding   Positional Embedding
    │               │
    └───────┬───────┘
            ▼
      Embedding Sum
            │
            ▼
    ┌──────────────────────┐
    │ Transformer Block ×12 │
    │                      │
    │ LayerNorm            │
    │    ↓                 │
    │ Causal Multi-Head    │
    │ Self-Attention       │
    │    ↓                 │
    │ Residual Connection  │
    │    ↓                 │
    │ LayerNorm            │
    │    ↓                 │
    │ Feed-Forward Network │
    │    ↓                 │
    │ Residual Connection  │
    └──────────────────────┘
            │
            ▼
       Final LayerNorm
            │
            ▼
      Output Projection
            │
            ▼
      Vocabulary Logits
            │
            ▼
       Next Token
```

### GPT-2 124M Configuration

| Component           | Configuration |
| ------------------- | ------------: |
| Parameters          |   163,037,184 |
| Transformer Layers  |            12 |
| Attention Heads     |            12 |
| Embedding Dimension |           768 |
| Head Dimension      |            64 |
| Context Length      |          1024 |
| Vocabulary Size     |        50,257 |
| FFN Dimension       |         3,072 |
| Dropout             |           0.1 |
| QKV Bias            |       Enabled |

---

# ⚙️ Tokenization & Preprocessing

The project initially explores the fundamentals of language-model preprocessing using a custom tokenizer.

### Basic Tokenization

```python
import re

tokens = re.findall(
    r"\b\w+\b",
    raw_text.lower()
)
```

The project then progresses to the **GPT-2 BPE tokenizer** using `tiktoken` for GPT-2-compatible training, evaluation, and generation.

```python
import tiktoken

tokenizer = tiktoken.get_encoding("gpt2")
```

The GPT-2 tokenizer provides:

* 50,257 vocabulary tokens
* Subword-level tokenization
* GPT-2-compatible token IDs
* Consistent encoding across training and inference

---

# 🏗️ Transformer Implementation

The Transformer is implemented modularly using PyTorch.

## Self-Attention

The implementation computes scaled dot-product attention:

```text
Q = Query
K = Key
V = Value

Attention(Q,K,V)
        │
        ▼
   QKᵀ / √d
        │
        ▼
   Causal Mask
        │
        ▼
      Softmax
        │
        ▼
        × V
```

## Causal Attention

A lower-triangular mask prevents a token from attending to future tokens.

```text
Token 1 → ✓
Token 2 → ✓ ✓
Token 3 → ✓ ✓ ✓
Token 4 → ✓ ✓ ✓ ✓
```

This allows the model to perform autoregressive next-token prediction.

## Multi-Head Attention

The model uses multiple attention heads in parallel:

```text
Input
  │
  ├── Head 1
  ├── Head 2
  ├── Head 3
  ├── ...
  └── Head 12
       │
       ▼
   Concatenate
       │
       ▼
   Projection
```

Different heads can learn different relationships between tokens.

---

# 🔄 GPT-2 Weight Loading

One of the major components of this project is loading **official pretrained GPT-2 weights into the custom PyTorch implementation**.

The loader maps the original GPT-2 checkpoint tensors into the custom architecture.

```text
Official GPT-2 Checkpoint
          │
          ▼
   Weight Conversion
          │
          ▼
Custom PyTorch GPT Model
```

The loader handles:

* Token embeddings
* Positional embeddings
* Attention Q/K/V projections
* Attention output projections
* Feed-forward layers
* LayerNorm scale and bias
* Output projection

The project also validates tensor shapes during weight assignment.

### Supported GPT-2 Configurations

| Model        | Parameters |
| ------------ | ---------: |
| GPT-2 Small  |       124M |
| GPT-2 Medium |       355M |
| GPT-2 Large  |       774M |
| GPT-2 XL     |       1.5B |

The primary experiment in this repository uses **GPT-2 124M**.

---

# 🏋️ Continued Pretraining on WikiText-103

The main training experiment performs **continued pretraining**, rather than training a 124M-parameter language model from random initialization.

The training lineage is:

```text
Official OpenAI GPT-2 124M
          │
          ▼
Pretrained GPT-2 Weights
          │
          ▼
WikiText-103 Continued Pretraining
          │
          ▼
Checkpoint Resume
          │
          ▼
10,000 Optimization Steps
```

### Dataset

WikiText-103 was used as the continued-pretraining corpus.

```text
Training tokens:   119,085,168
Validation tokens:     249,749
Context length:           1,024
```

### Training Objective

The model is trained using autoregressive next-token prediction:

```text
Input:
The history of

Target:
history of the world
```

The training objective is standard cross-entropy language-model loss.

### Training Configuration

* Model: GPT-2 124M
* Optimizer: AdamW
* Learning rate: `1e-5`
* Context length: 1024
* Batch size: 1
* Mixed precision: FP16 AMP
* Dataset: WikiText-103
* Maximum training steps: 10,000

The final checkpoint contains:

* Model state
* Optimizer state
* Training metadata
* Validation loss
* Training loss
* Configuration

---

# ☁️ Kaggle GPU Continued Training

The 10K-step checkpoint was continued on Kaggle using a Tesla T4 GPU. The
Kaggle notebook uses the same GPT-2 tokenizer, model configuration, dataset
preprocessing, and optimizer settings as the original experiment.

## Kaggle Dataset Contents

The project dataset contains the source code, prepared WikiText training and
validation files, GPT-2 124M files, the original checkpoint, and the project
configuration files.

The continued-training checkpoints are stored separately because PyTorch
checkpoint files are large and are ignored by Git. The final local checkpoint
is `gpt2_wikitext_100k.pt`; earlier checkpoints remain available through the
project's Kaggle Datasets.

Checkpoints should be attached to Kaggle notebooks as Kaggle Datasets, not
committed to GitHub. If an earlier trained model is ever needed, retrieve its
checkpoint from the corresponding Kaggle Dataset.

## Kaggle Environment

Enable a GPU in the Kaggle notebook settings and install `tiktoken`. The
project and checkpoint are mounted read-only under `/kaggle/input`, while
training outputs must be written to `/kaggle/working`. If Kaggle assigns a
different dataset slug, locate the mounted previous checkpoint and use that
path as the resume checkpoint.

## Resuming Training

The 100K checkpoint was created by repeatedly resuming earlier checkpoints,
starting with the original 10K checkpoint. Its verified comparison results
are:

| Metric | Value |
| --- | ---: |
| Model | GPT-2 124M |
| Global step | 99,999 |
| Completed steps | 100,000 |
| Training loss | 2.4845 |
| Validation loss | 2.6695 |
| Context length | 1,024 |
| Batch size | 1 |
| Learning rate | `1e-5` |
| Weight decay | `0.1` |
| Precision | FP16 AMP on CUDA |

To continue training, attach the latest checkpoint from Kaggle Datasets,
recreate the model and optimizer with the same configuration, and pass the
checkpoint to the existing training loop.

The target is a total global step, not the number of additional steps. Keep
the previous Kaggle checkpoint available until a later run has loaded its
replacement successfully.

## Tokens Processed

With a batch size of 1 and a context length of 1,024, each optimization step
processes approximately 1,024 token positions. This corresponds to
approximately 102.4 million processed token positions at 100,000 steps.

These are processed token positions, not necessarily unique tokens. The
training corpus is reused across optimization steps.

## Saving Checkpoints

Checkpoint files must be saved under `/kaggle/working`, such as
`gpt2_wikitext_100k.pt`. After a run finishes, verify the saved global step
and validation loss before closing the session.

Publish the resulting `.pt` file as a Kaggle Dataset or store it locally.
Do not commit it to GitHub; the repository `.gitignore` excludes `*.pt`, and
GitHub's regular file limit is much smaller than these checkpoints.

## Generating Text from a Trained Checkpoint

After training, load the saved model state with the GPT-2 tokenizer and use
the repository's generation utilities to generate text from a prompt. A
temperature of 0.8 and top-k sampling of 50 are suitable starting settings.
The model is trained for autoregressive continuation. It is not an
instruction-following chatbot unless it is additionally fine-tuned on
instruction-response data.

---

# 📊 Continued Pretraining Results

The strongest experiment compares the original pretrained GPT-2 against the **10K-step WikiText-103 continued-pretrained model** on the same deterministic validation batches.

### WikiText-103 Validation

| Metric             | Original GPT-2 | 10K Continued Pretraining |
| ------------------ | -------------: | ------------------------: |
| Cross-Entropy Loss |         3.2210 |                **2.7844** |
| Perplexity         |        25.0531 |               **16.1897** |
| PPL Improvement    |              — |                **35.38%** |
| Loss Improvement   |              — |                **13.56%** |

### Key Result

> **WikiText-103 validation perplexity decreased from 25.05 to 16.19 — a 35.38% improvement after 10K continued-pretraining steps.**

This provides a direct quantitative comparison between the original GPT-2 weights and the continued-pretrained model.

---

# 🔬 Domain-Shift Evaluation

The model was also evaluated on **The Verdict**, a separate text corpus that was not the continued-pretraining target.

| Metric     | Original GPT-2 | 10K WikiText GPT-2 |
| ---------- | -------------: | -----------------: |
| Loss       |         3.5328 |             4.3719 |
| Perplexity |        34.2201 |            79.1920 |

The increase in perplexity demonstrates an important property of continued pretraining:

**Improving performance on a target corpus does not necessarily improve performance on every other domain.**

The model became more adapted to WikiText-style text while becoming less suited to this separate evaluation corpus.

This result is retained as part of the evaluation rather than hidden, providing a more complete picture of the experiment.

---

# 🎲 Text Generation

The project supports autoregressive text generation.

### Generation Pipeline

```text
Prompt
  │
  ▼
GPT-2 Tokenizer
  │
  ▼
Token IDs
  │
  ▼
GPT Model
  │
  ▼
Next-Token Logits
  │
  ▼
Temperature Scaling
  │
  ▼
Top-k Filtering
  │
  ▼
Multinomial Sampling
  │
  ▼
Generated Token
  │
  └──────────► Repeat
```

### Temperature

Controls randomness during generation:

```text
Low temperature
      ↓
More deterministic

High temperature
      ↓
More diverse
```

### Top-k Sampling

Restricts sampling to the `k` most probable tokens before sampling.

The project also supports:

* Multinomial sampling
* Autoregressive decoding
* Context-window management
* EOS handling where applicable

---

# 💾 Checkpointing

Training checkpoints store the complete training state.

```text
Checkpoint
    │
    ├── Model State
    ├── Optimizer State
    ├── Training Step
    ├── Epoch
    ├── Training Loss
    ├── Validation Loss
    └── Configuration
```

This allows training to resume without restarting from the beginning.

The original 10K WikiText checkpoint was:

```text
Available from the project's Kaggle Datasets
```

Original baseline checkpoint:

```text
Global step: 9999
Epoch:       4
```

The verified Kaggle continuation checkpoint reached 100,000 completed steps
and is stored locally as `gpt2_wikitext_100k.pt`. Earlier trained checkpoints
are available in Kaggle Datasets if they are needed for comparison or
resuming. Large PyTorch checkpoint files are ignored by Git and should be
stored in Kaggle Datasets, local storage, or another model-artifact registry
rather than committed to GitHub.

---

# 📱 Fine-Tuning: SMS Spam Classification

The pretrained GPT model is also fine-tuned for binary SMS classification using the SMS Spam Collection dataset.

### Labels

```text
ham  → 0
spam → 1
```

### Pipeline

```text
Raw SMS
   │
   ▼
Tokenization
   │
   ▼
Padding / Truncation
   │
   ▼
SpamDataset
   │
   ▼
DataLoader
   │
   ▼
GPT Fine-Tuning
   │
   ▼
Spam / Ham Prediction
```

### Dataset Processing

The pipeline includes:

* Pandas-based dataset loading
* Class balancing
* Random shuffling
* Train / validation / test splitting
* Custom `SpamDataset`
* Sequence truncation
* Sequence padding
* GPT-based classification

### Classification Results

| Epoch | Train Accuracy | Validation Accuracy |
| ----: | -------------: | ------------------: |
|     1 |          70.0% |               72.5% |
|     2 |          82.5% |               85.0% |
|     3 |          90.0% |               90.0% |
|     4 |         100.0% |               97.5% |
|     5 |         100.0% |               97.5% |

**Training time:** 15.82 minutes

---

# 🎓 Instruction Fine-Tuning

The project also implements supervised instruction fine-tuning (SFT).

The instruction dataset contains approximately 1,100 instruction-response examples.

Each sample contains:

```text
Instruction
Input
Response
```

### Prompt Format

```text
Below is an instruction that describes a task.

Write a response that appropriately completes the request.

### Instruction:
<instruction>

### Input:
<input>

### Response:
<output>
```

### Dataset Split

```text
85% Training
10% Test
5% Validation
```

### Custom Collation

The instruction fine-tuning pipeline implements:

* GPT-2 tokenization
* End-of-sequence token handling
* Variable-length sequence padding
* Input/target next-token shifting
* `ignore_index=-100` masking
* Padding exclusion from loss calculation
* Maximum context length of 1024

The resulting training objective focuses the model on learning the response sequence while ignoring padded positions.

### Pipeline

```text
Instruction Dataset
        │
        ▼
Prompt Formatting
        │
        ▼
GPT-2 Tokenization
        │
        ▼
InstructionDataset
        │
        ▼
Custom Collate Function
        │
        ├── Padding
        ├── Next-token shifting
        └── ignore_index masking
        │
        ▼
DataLoader
        │
        ▼
Supervised Fine-Tuning
        │
        ▼
Instruction-Following Generation
```

---

# 🏃 Training & Evaluation Infrastructure

The repository contains reusable training and evaluation utilities.

### Training Loop

The training infrastructure supports:

* Reproducibility seeds
* GPU/CPU device selection
* Automatic mixed precision
* Gradient scaling
* Training loss tracking
* Validation loss tracking
* Tokens-seen tracking
* Periodic evaluation
* Checkpoint saving
* Checkpoint resumption
* Wall-clock timing

### Evaluation

The evaluation framework supports:

* Cross-entropy loss
* Perplexity
* Deterministic validation batches
* Baseline-vs-trained comparisons
* Text generation comparisons
* Dataset-specific evaluation
* JSON result storage
* Generation sample storage

Evaluation results are stored in:

```text
results/
├── evaluation.json
└── generation_samples.txt
```

---

# 🤖 Automated Response Evaluation with Ollama

Instruction-following responses can be evaluated automatically using a locally running Ollama model.

### Evaluation Pipeline

```text
Test Dataset
     │
     ▼
Ollama Process Check
     │
     ▼
Prompt Construction
     │
     ▼
Local Ollama API
     │
     ▼
Response
     │
     ▼
Integer Score Extraction
     │
     ▼
Aggregated Evaluation
```

The implementation uses:

* `psutil` for process monitoring
* `urllib.request` for local API communication
* Fixed generation settings for reproducibility
* Integer-only score extraction
* Graceful conversion error handling
* Batch evaluation

No external hosted LLM API is required for this evaluation pipeline.

---

# 🧪 Testing

The repository contains tests covering major project components:

```text
tests/
├── attention/
├── decoding/
├── finetuning/
├── gpt/
├── inference/
├── instruction_tuning/
├── preprocessing/
├── training/
├── transformer/
└── weights/
```

The project is structured so that individual components can be tested independently.

Run the focused test suites cleanly (use `--basetemp` and isolated cache flags on restricted environments):

```bash
python -m pytest -q -p no:cacheprovider tests
python -m pytest -q -p no:cacheprovider kaggle_upload/tests
```

---

# 📁 Project Structure

```text
LLMs/
│
├── checkpoints/
│   └── gpt2_wikitext_100k.pt
│
├── data/
│   ├── the-verdict.txt
│   └── wikitext-103/
│       ├── train.txt
│       └── validation.txt
│
├── docs/
│   ├── LLM_From_Scratch_Documentation.pdf
│   └── LLM_From_Scratch_workflow.png
│
├── gpt2/
│   ├── 124M/
│   └── 355M/
│
├── notebooks/
│   ├── attention/
│   ├── decoding/
│   ├── finetuning/
│   ├── gpt/
│   ├── instruction_tuning/
│   ├── preprocessing/
│   ├── training/
│   ├── transformer/
│   └── weights/
│
├── scripts/
│   ├── benchmark_gpt2.py
│   ├── evaluate.py
│   ├── inference.py
│   ├── prepare_wikitext.py
│   ├── train.py
│   └── verify_training_setup.py
│
├── src/
│   └── llm/
│       ├── attention/
│       ├── decoding/
│       ├── finetuning/
│       ├── gpt/
│       ├── inference/
│       ├── instruction_tuning/
│       ├── preprocessing/
│       ├── training/
│       ├── transformer/
│       └── weights/
│
├── tests/
│   ├── attention/
│   ├── decoding/
│   ├── finetuning/
│   ├── gpt/
│   ├── inference/
│   ├── instruction_tuning/
│   ├── preprocessing/
│   ├── training/
│   ├── transformer/
│   └── weights/
│
├── results/
│   ├── evaluation.json
│   └── generation_samples.txt
│
└── workflow/
    └── LLM_From_Scratch_workflow.png
```

---

# 🧰 Tech Stack

### Programming

* Python

### Deep Learning

* PyTorch
* CUDA
* Automatic Mixed Precision

### NLP

* tiktoken
* GPT-2 BPE tokenizer

### Data Processing

* NumPy
* Pandas
* Regular Expressions

### Visualization

* Matplotlib

### Local AI

* Ollama

### System / Utilities

* psutil
* urllib
* JSON
* PyTorch checkpointing

---

# 🔄 Complete Project Pipeline

```text
                    ┌──────────────────────┐
                    │    Raw Text/Data     │
                    └──────────┬───────────┘
                               │
                               ▼
                    ┌──────────────────────┐
                    │ Tokenization &       │
                    │ Preprocessing        │
                    └──────────┬───────────┘
                               │
                               ▼
                    ┌──────────────────────┐
                    │ GPT-Style Transformer│
                    │ Implemented in PyTorch│
                    └──────────┬───────────┘
                               │
                               ▼
                    ┌──────────────────────┐
                    │ Official GPT-2       │
                    │ Weight Loading       │
                    └──────────┬───────────┘
                               │
                               ▼
                    ┌──────────────────────┐
                    │ Continued Pretraining│
                    │ on WikiText-103      │
                    └──────────┬───────────┘
                               │
                               ▼
                    ┌──────────────────────┐
                    │ Checkpointing &      │
                    │ Training Resumption  │
                    └──────────┬───────────┘
                               │
                ┌──────────────┴──────────────┐
                ▼                             ▼
       ┌─────────────────┐          ┌─────────────────┐
       │ Text Generation │          │ Fine-Tuning     │
       └────────┬────────┘          └────────┬────────┘
                │                            │
                │                   ┌────────┴────────┐
                │                   ▼                 ▼
                │            SMS Classification   Instruction SFT
                │                                      │
                │                                      ▼
                │                              Response Generation
                │                                      │
                │                                      ▼
                │                               Ollama Evaluation
                │
                └──────────────┬───────────────────────┘
                               ▼
                    ┌──────────────────────┐
                    │ Evaluation & Results │
                    └──────────────────────┘
```

---

# 🤖 MCP Integration

The repository can be accessed by MCP-compatible AI development tools through GitMCP.

Repository:

`https://gitmcp.io/Arjun-Bhattarai/LLMs`

Example configuration:

```json
{
  "servers": {
    "LLMs Docs": {
      "type": "sse",
      "url": "https://gitmcp.io/Arjun-Bhattarai/LLMs"
    }
  }
}
```

This can be used by compatible AI coding assistants to:

* Explain the Transformer implementation
* Locate specific modules
* Navigate the training pipeline
* Understand fine-tuning components
* Explore the project architecture

---

# 📌 Project Status

## ✅ Verified Project Status

The project currently covers the main experimental lifecycle of a GPT-style
language model:

```text
Architecture
     ↓
Tokenization
     ↓
Transformer Implementation
     ↓
GPT-2 Weight Loading
     ↓
Continued Pretraining
     ↓
Checkpointing
     ↓
Text Generation
     ↓
Classification Fine-Tuning
     ↓
Instruction Fine-Tuning
     ↓
Automated Evaluation
```

### Verified Milestones

* GPT-2 124M architecture implemented and tested.
* OpenAI GPT-2 weights loaded into the custom PyTorch model.
* WikiText-103 continued pretraining completed for 10,000 steps.
* Kaggle GPU WikiText continuation completed for 20,000 and 100,000 total steps.
* Bilingual Nepali-English SFT pipeline (`src/llm/preprocessing/sft_dataset.py`, `src/llm/training/sft_trainer.py`, `scripts/train_sft.py`) implemented and verified with synthetic unit/integration tests.
* Arbitrary-checkpoint comparison CLI (`scripts/compare_checkpoints.py`) and complete UTF-8 inference pipeline (`src/llm/inference/`) implemented and tested.
* Synchronized Kaggle deployment bundle staged in `kaggle_upload/`.
* D3.1 human-review efficiency upgrades: decision-provenance labels (human vs AI baseline), `--order nepali-first` batch ordering, and offline review packets with validated append-only import.
* Automated-validation dataset builder (`scripts/build_automated_dataset.py`) producing a rule-screened pool (69,167 train / 2,855 validation) under honest `automated_validation_v1` provenance — never labelled human.
* Kaggle pilot notebook retargeted to the automated dataset and prepared to continue from the verified 100K checkpoint for 200,000 additional steps (300K cumulative) under an 11-hour session budget (`RUN_PILOT = False` until a separate launch commit).

## 🇳🇵🇬🇧 Nepali-English Bilingual SFT Pipeline & Current Readiness

The active development track extends the 124M-parameter GPT-2 model (50,257 BPE vocabulary, 1,024-token context) for **Nepali-English bilingual chat supervised fine-tuning**:

* **Architecture & Attention Masking**: Preserves the custom GPT-2 124M architecture while supporting optional `(B, T)` key-padding `attention_mask` combined cleanly with causal masking inside `MultiHeadAttention` and `TransformerBlock`.
* **Dataset Curation & Screening**: Source splits live under `data/bilingual_sft/` (118,014 training records; 4,377 validation records). Quality audits (`scripts/audit_bilingual_sft.py`, `scripts/audit_sft_markers.py`) identified translation noise, `<think>` monologues, system-prompt mismatches, and non-bilingual OASST1 entries, prompting a strict human-review curation pipeline (`scripts/dataset_review_d2.py`, `scripts/review_dataset_d3_1.py`, `scripts/triage_dataset_d3_2.py`). The live D3.1 session holds **31 human events (13 include / 16 exclude / 2 needs_review)** at position 31/50 in the active mismatch batch (next key `d2|train|582|20783f4a-694c-401e-9493-4b71f3a53426`), with provenance-labelled records, `nepali-first` ordering, and offline Markdown review packets whose filled decisions import through the same append-only, chain-validated workflow — generating a packet saves nothing, and AI/heuristic suggestions are never converted into human approvals.
* **Automated Validation Mode (`scripts/build_automated_dataset.py`)**: By explicit owner decision (2026-12-14), a separate deterministic validator screens the full source — SFT structure, encoding/corruption markers, B1 language-pair and system-instruction consistency, certain assistant language, B1 quality flags, no `<think>` blocks, no translation tasks, within-context length, exact-duplicate free — producing **69,167 train / 2,855 validation** records (train tokens 79.8% Nepali Devanagari / 18.9% English / 1.1% mixed / 0.2% Romanized) under `automated_validation_v1` provenance. The human builder (`scripts/build_final_dataset.py`, latest human `include` events only) is unchanged; the two modes are never mixed. Deterministic passing does not prove factual correctness or natural Nepali phrasing.
* **Supervised Fine-Tuning (`scripts/train_sft.py`)**:
  * Formats multi-turn `system`/`user`/`assistant` conversations with `<|endoftext|>` termination and optional padding-aware attention masks.
  * Masks prompt/system/user tokens with `-100` so cross-entropy loss applies strictly to assistant tokens with single causal next-token shifting in `SFTBatchAdapter`.
  * Supports cosine decay + warmup, gradient accumulation, AMP mixed precision, atomic checkpointing, strict resume state validation (`--resume-from-checkpoint` / `--auto-resume`), and weight-only initialization (`--init-checkpoint`, starting fresh optimizer/scheduler state).
* **Evaluation (`scripts/compare_checkpoints.py`)**: Evaluates arbitrarily named checkpoints (`--checkpoint LABEL=PATH` or `--checkpoints ... --labels ...`) on identical validation batches and fixed prompts (`data/evaluation/stage_b2_prompts.json`), reporting overall and per-language assistant loss/perplexity, UTF-8 completeness, EOS stopping, repetition, and prompt echo.
* **Inference (`scripts/inference.py`)**: Interactive CLI using SFT turn serialization (`format_chat_prompt`), optional `--system-prompt`, context-window trimming, and UTF-8 boundary-safe token decoding.
* **Kaggle Deployment Workflow (`kaggle_upload/`)**: Synchronized runtime bundle matching root SHA-256 hashes, including the automated v2 dataset payload copied under `data/experiments/final_dataset_automated_v2/` (11/11 files hash-verified locally; Kaggle cloud upload remains a manual owner step). `kaggle_sft_train.ipynb` now targets that automated dataset, requires `AUTOMATED_READY` status plus count/hash/threshold guards, and is configured to continue from the verified 100K checkpoint weights for 200,000 additional steps (300K cumulative) under an 11-hour session-budget wrapper with periodic checkpoints and cross-session resume — still gated by `RUN_PILOT = False` until a separate launch commit. `kaggle_sft_100k_train.ipynb` preserves the upstream PR #14 100K-step Kaggle training notebook reference.

### Reproducible Commands

```bash
# Continue bilingual SFT from the verified 100K weights on the automated
# v2 dataset: 200,000 additional updates (= 300K cumulative). Fresh
# optimizer/scheduler (weights-only init); run via the guarded Kaggle
# notebook, which enforces AUTOMATED_READY + hash/threshold guards and
# an 11-hour session budget with periodic checkpoints.
python scripts/train_sft.py \
  --train-path data/experiments/final_dataset_automated_v2/train.jsonl \
  --val-path data/experiments/final_dataset_automated_v2/validation.jsonl \
  --init-checkpoint checkpoints/gpt2_bilingual_sft_100k.pt \
  --max-steps 200000 --num-epochs 10000 \
  --batch-size 1 --grad-accum-steps 1 \
  --eval-freq 5000 --eval-iter 20 --periodic-checkpoint-steps 5000 \
  --checkpoint-path checkpoints/gpt2_bilingual_sft_continue_latest.pt \
  --best-checkpoint-path checkpoints/gpt2_sft_pilot_best.pt

# Compare arbitrarily named checkpoints on a common validation subset
python scripts/compare_checkpoints.py \
  --checkpoint pretrained=kaggle_upload/checkpoints/gpt2_wikitext_1M.pt \
  --checkpoint sft_10k=checkpoints/gpt2_bilingual_sft_10k.pt \
  --checkpoint sft_100k=checkpoints/gpt2_bilingual_sft_100k.pt \
  --validation-path data/bilingual_sft/validation.jsonl \
  --eval-batches 20 --results-dir results/comparison_smoke

# Interactive bilingual chat inference
python scripts/inference.py --checkpoint checkpoints/gpt2_bilingual_sft_100k.pt --system-prompt "नेपालीमा उत्तर दिनुहोस्।"
```

### Current Limitations & Training Readiness Status

* **Dataset Status — NOT READY (human mode)**: The packaged `data/experiments/final_training_readiness/approved_build/` snapshot (2026-12-07) contains **9 approved training records** and **0 approved validation records**; the live D3.1 session has since grown to 31 events with **13 latest human train includes / 0 validation** (packaged overlay rebuild pending at the ~500-decision checkpoint), and 121,874 source records remained unreviewed/needs-review in that packaged manifest. A systematic 200-record screening packet (`results/final_training_readiness/screening_sample_200.jsonl`) has been reviewed to document quality issues, without converting non-human screening assessments into human approvals. By explicit owner decision on 2026-12-14, a separate **automated-validation mode** (`scripts/build_automated_dataset.py`, provenance `automated_validation_v1` — never labelled human) produced a rule-screened pool of 69,167 train / 2,855 validation records in `data/experiments/final_dataset_automated/`; deterministic passing does not prove semantic quality. See `docs/bilingual_dataset_readiness.md` §7 and `docs/training_preflight.md`.
* **Kaggle Execution**: Bundle integrity and notebook guard checks pass locally (including a local simulation against the real bundle payload), and the notebook’s setup/guard cells have now run successfully on Kaggle (dataset counts, hashes, and checkpoint verified; pilot gate held). Training itself has **not** been launched; cloud upload of the bundle dataset and the `RUN_PILOT` flip remain explicit owner steps.
* **Final Training Guard**: Human-mode training must remain paused (`RUN_PILOT = False`) until non-empty, leak-free, human-approved training and validation builds are generated. The automated notebook requires `AUTOMATED_READY` status, ≥2,000/≥250 records, and full SHA-256 manifest verification, and its flip must be a separate launch commit naming the build hash. A 200K-step phase cannot fit one ~12-hour session — the notebook’s 11-hour budget stops cleanly and resumes cross-session from periodic checkpoints with identical settings.

### Original GPT-2 Experiment

```text
Model:              GPT-2 124M
Parameters:         163M
Dataset:            WikiText-103
Training:           Continued pretraining
Optimization Steps: 10,000
Validation PPL:     25.05 → 16.19
PPL Improvement:    35.38%
```

The original experiment above is the 10K-step baseline. The verified Kaggle
continuation reached 100K total steps. Compared with the 50K checkpoint
available from Kaggle Datasets, the 100K checkpoint reduced validation loss
from `2.7123` to `2.6695` and
perplexity from `15.0640` to `14.4332`.

The project demonstrates the progression from implementing Transformer components manually to loading a real pretrained GPT-2 model and adapting it to a new corpus.

---

# 👨‍💻 Author

Built by **Arjun Bhattarai** as a deep learning systems project focused on understanding the internal mechanics of modern Large Language Models.

Rather than relying exclusively on high-level LLM APIs, this project explores the underlying components directly:

**attention → Transformer blocks → GPT architecture → pretrained weight loading → continued pretraining → fine-tuning → instruction tuning → evaluation.**

---

# 🔗 Next Project

**RAG From Scratch**

Extending this LLM foundation into a retrieval-augmented generation system covering retrieval, reranking, query transformation, advanced indexing, CRAG, Self-RAG, long-context processing, and local LLM inference.

Repository:

**[RAG-with-LangChain](https://github.com/Arjun-Bhattarai/RAG-with-LangChain)**


````
