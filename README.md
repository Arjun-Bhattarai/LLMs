
<div align="center">
 
# 🦾 GPT-Style LLM from Scratch
 
### GPT-2 Architecture · Pretrained Weight Loading · Continued Pretraining · Fine-Tuning
 
![Python](https://img.shields.io/badge/Python-3.11+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![CUDA](https://img.shields.io/badge/CUDA-Mixed_Precision-76B900?style=for-the-badge&logo=nvidia&logoColor=white)
![Kaggle](https://img.shields.io/badge/Kaggle-T4_GPU-20BEFF?style=for-the-badge&logo=kaggle&logoColor=white)
![Ollama](https://img.shields.io/badge/Ollama-Local_Eval-000000?style=for-the-badge)
![Status](https://img.shields.io/badge/Status-Active-success?style=for-the-badge)
 
**A decoder-only Transformer built from first principles, with no black-box APIs.**
 
</div>
 
---
 
## 📖 Overview
 
This project is an end-to-end implementation of a **GPT-style decoder-only Large Language Model** in PyTorch. It is built to understand how modern LLMs actually work, from the first line of attention code through to pretrained weights, long training runs, and fine-tuning.
 
The custom GPT-2-compatible architecture loads the official **OpenAI GPT-2 124M** weights and is then adapted with **continued pretraining on WikiText-103**, reaching **100,000 optimization steps**. On top of that foundation sit classification fine-tuning, instruction fine-tuning, and an active **Nepali-English bilingual chat SFT** track.
 
> 🎓 **Note:** This is an educational and experimental project. It aims to make the full LLM pipeline understandable and reproducible, not to compete with production-scale foundation models.

> ⚠️ **Current bilingual SFT status (2026-12-29):** The 1M checkpoint is an **experimental artifact, not a final or production-ready model**. The latest 750K-vs-1M comparison used **200/2,855 validation sequences (`scope: partial`)** and non-semantic heuristics; generated outputs still fail basic factual, language-adherence, instruction-format, and EOS/turn-boundary checks. The active Kaggle continuation remains launch-disabled (`RUN_PILOT = False`) pending the fixes listed in [Bilingual SFT Track](#-nepali-english-bilingual-sft-track).

---
 
## 📚 Table of Contents
 
| | | |
|---|---|---|
| [✨ Highlights](#-highlights) | [🏋️ Continued Pretraining](#️-continued-pretraining-on-wikitext-103) | [🎓 Instruction Fine-Tuning](#-instruction-fine-tuning) |
| [🚀 Getting Started](#-getting-started) | [☁️ Kaggle GPU Training](#️-kaggle-gpu-training) | [🇳🇵 Bilingual SFT Track](#-nepali-english-bilingual-sft-track) |
| [🧠 Architecture](#-architecture) | [📊 Results](#-results) | [🧪 Testing](#-testing) |
| [⚙️ Tokenization](#️-tokenization) | [🎲 Text Generation](#-text-generation) | [🧰 Tech Stack](#-tech-stack) |
| [🔄 Weight Loading](#-gpt-2-weight-loading) | [📱 Spam Classification](#-sms-spam-classification) | [📌 Project Status](#-project-status) |
 
---
 
## ✨ Highlights
 
| 🧠 Model | 🏋️ Training | 🎯 Fine-Tuning & Evaluation |
|---|---|---|
| Decoder-only Transformer from scratch | GPT-2 124M pretrained weight loading | SMS spam classification |
| Scaled dot-product self-attention | Continued pretraining on WikiText-103 | Instruction fine-tuning (SFT) |
| Causal masking and multi-head attention | FP16 mixed-precision training | Padding-aware loss masking |
| Custom LayerNorm, GELU, FFN | Full checkpointing and resumption | Loss and perplexity evaluation |
| Learned positional embeddings | Kaggle T4 GPU continuation to 100K steps | Legacy Ollama evaluation demo notebook |
| GPT-2 BPE tokenization | Bilingual Nepali-English SFT | Deterministic baseline-vs-trained comparison |
 
---
 
## 🚀 Getting Started
 
### Requirements
 
| Requirement | Details |
|---|---|
| 🐍 Python | 3.11 or newer |
| 🔥 PyTorch | 2.0 or newer |
| 🎮 GPU | CUDA-capable GPU recommended for training |
| 🔤 Tokenizer | `tiktoken` for GPT-2 BPE |
 
The full training environment is considerably larger than the minimal inference requirements, so install only what your chosen workflow needs.
 
### Choose Your Workflow
 
| 🎯 Goal | 📍 Where to start |
|---|---|
| Learn the individual components | Instructional notebooks |
| Run continued pretraining locally | Main training script |
| Continue a Kaggle WikiText checkpoint | Kaggle continuation notebook |
| Run bilingual SFT locally | SFT training script |
| Prepare and review bilingual SFT data | Dataset review scripts |
| Compare pretrained and SFT checkpoints | Checkpoint comparison script |
| Run the guarded Kaggle SFT pilot | Kaggle SFT notebook and upload bundle |
| Generate text or chat | Inference modules and inference script |
| Verify everything works | Test suite |
 
> 💡 The **notebooks** explain each concept step by step. The **modules and scripts** provide the repeatable, reusable implementation.
 
---
 
## 🧠 Architecture
 
The model is a **standard GPT-2-small decoder-only Transformer implemented from scratch** (no architectural novelty is claimed): [`src/llm/gpt/model.py`](src/llm/gpt/model.py), [`src/llm/attention/multi_head_attention.py`](src/llm/attention/multi_head_attention.py), [`src/llm/transformer/transformer_block.py`](src/llm/transformer/transformer_block.py). The output head is **untied** from the token embedding, so the parameter count is **163,037,184** rather than ~124M for tied GPT-2 (see configuration table below).
 
### Data Flow
 
| Step | Stage | What happens |
|:---:|---|---|
| 1️⃣ | **Input Text** | Raw prompt or training text |
| ⬇️ | | |
| 2️⃣ | **GPT-2 BPE Tokenizer** | Text becomes token IDs |
| ⬇️ | | |
| 3️⃣ | **Embeddings** | Token embedding plus learned positional embedding |
| ⬇️ | | |
| 4️⃣ | **Transformer Block × 12** | LayerNorm → Causal Multi-Head Attention → Residual → LayerNorm → Feed-Forward → Residual |
| ⬇️ | | |
| 5️⃣ | **Final LayerNorm** | Normalizes the final hidden states |
| ⬇️ | | |
| 6️⃣ | **Output Projection** | Hidden states become vocabulary logits |
| ⬇️ | | |
| 7️⃣ | **Next Token** | Prediction for the following token |
 
### Model Configuration (GPT-2 124M)
 
| Component | Value |
|---|---:|
| Transformer layers | 12 |
| Attention heads | 12 |
| Embedding dimension | 768 |
| Head dimension | 64 |
| Context length | 1,024 |
| Vocabulary size | 50,257 |
| Feed-forward dimension | 3,072 |
| Dropout | 0.1 |
| QKV bias | Enabled |
| Total parameters | 163,037,184 |
 
### Core Components
 
| Component | Purpose |
|---|---|
| ⚡ **Scaled dot-product attention** | Scores how much each token should attend to every other token |
| 🔒 **Causal masking** | A lower-triangular mask stops tokens from seeing the future, enabling next-token prediction |
| 🧩 **Multi-head attention** | 12 parallel heads learn different token relationships, then are concatenated and projected |
| 📐 **LayerNorm** | Custom implementation that stabilizes training |
| 🔥 **GELU feed-forward** | Per-token non-linear transformation |
| 🔁 **Residual connections** | Keep gradients flowing through deep stacks |

### 🏗️ Standard GPT-2 Components vs. This Project's Contributions

**Standard GPT-2 (replicated, not claimed as novel):** decoder-only Transformer · learned token/positional embeddings · causal multi-head self-attention · GELU feed-forward blocks · pre-LN residuals · GPT-2 BPE vocabulary (50,257) · language-model head (untied in this implementation).

**This project's own engineering work:**

- From-scratch PyTorch implementation of the model, attention, blocks, and decoding ([`src/llm/`](src/llm))
- Mapping official OpenAI GPT-2 TensorFlow checkpoints into the custom model ([`src/llm/weights/gpt2_loader.py`](src/llm/weights/gpt2_loader.py))
- Continued-pretraining and SFT training infrastructure with resume validation, atomic checkpointing, and metrics ([`src/llm/training/`](src/llm/training))
- Deterministic dataset builders/audits with provenance labels and SHA-256 manifests ([`scripts/build_automated_dataset.py`](scripts/build_automated_dataset.py), [`scripts/build_balanced_highq.py`](scripts/build_balanced_highq.py), [`scripts/audit_bilingual_sft.py`](scripts/audit_bilingual_sft.py))
- Bilingual Nepali–English SFT pipeline and checkpoint-comparison harness ([`src/llm/training/sft_trainer.py`](src/llm/training/sft_trainer.py), [`scripts/compare_checkpoints.py`](scripts/compare_checkpoints.py))
- Test suite and GitHub Actions CI ([`.github/workflows/ci.yml`](.github/workflows/ci.yml))

---

## ⚙️ Tokenization
 
The project starts with a simple custom tokenizer to teach preprocessing fundamentals, then moves to the **GPT-2 BPE tokenizer** (via `tiktoken`, [`src/llm/preprocessing/bpe.py`](src/llm/preprocessing/bpe.py)) for all real training, evaluation, and generation. The legacy word-level tokenizer in `src/llm/preprocessing/tokenizer.py` is educational only and is not used by the active training/inference paths. GPT-2 BPE is inefficient for Devanagari Nepali (roughly 1.5 tokens per character, versus ~0.2 for English) — a known limitation of the bilingual track.
 
| Property | Value |
|---|---|
| Vocabulary | 50,257 tokens |
| Granularity | Subword level |
| Compatibility | Matches GPT-2 token IDs exactly |
| Consistency | Identical encoding in training and inference |
 
---
 
## 🔄 GPT-2 Weight Loading
 
A major part of the project is mapping **official OpenAI GPT-2 checkpoint tensors** into the custom PyTorch model.
 
| Stage | Description |
|:---:|---|
| 📦 | Official GPT-2 checkpoint |
| ➡️ | Weight conversion and mapping |
| ✅ | Shape validation on every assignment |
| 🏁 | Custom PyTorch GPT model ready to use |
 
**What gets loaded:** token embeddings · positional embeddings · attention Q/K/V projections · attention output projections · feed-forward layers · LayerNorm scale and bias · output projection
 
### Supported GPT-2 Sizes
 
| Model | Parameters |
|---|---:|
| GPT-2 Small | 124M |
| **GPT-2 Medium** | 355M |
| GPT-2 Large | 774M |
| GPT-2 XL | 1.5B |
 
The primary experiment uses **GPT-2 Small (124M)**.
 
---
 
## 🏋️ Continued Pretraining on WikiText-103
 
The main experiment is **continued pretraining**, not training from random initialization. The model begins with pretrained GPT-2 weights and adapts them to the WikiText-103 corpus.
 
**Training lineage:** Official GPT-2 124M → Pretrained weights loaded → WikiText-103 continued pretraining → Checkpoint resume → 10K steps → Kaggle continuation → 100K steps
 
| 📊 Dataset | Value |
|---|---:|
| Training tokens | 119,085,168 |
| Validation tokens | 249,749 |
| Context length | 1,024 |
 
| ⚙️ Training setting | Value |
|---|---|
| Objective | Autoregressive next-token prediction (cross-entropy) |
| Optimizer | AdamW |
| Learning rate | 1e-5 |
| Weight decay | 0.1 |
| Batch size | 1 |
| Precision | FP16 automatic mixed precision |
 
Every checkpoint stores the **model state, optimizer state, training step, epoch, training loss, validation loss, and configuration**, so training can resume exactly where it stopped.

**Implementation:** [`src/llm/training/trainer.py`](src/llm/training/trainer.py) (`train_model_simple`), [`scripts/train.py`](scripts/train.py), and the Kaggle continuation notebook [`continue_gpt2_training.ipynb`](continue_gpt2_training.ipynb). Checkpoint files (`*.pt`) and result artifacts are gitignored and are **not committed**, so the numeric results below are reported from the original runs and cannot be reproduced from a fresh clone without those artifacts.
 
---
 
## ☁️ Kaggle GPU Training
 
The 10K-step checkpoint was continued on a **Tesla T4 GPU on Kaggle**, using the same tokenizer, model configuration, preprocessing, and optimizer settings as the original run.
 
### Reported 100K Checkpoint (original Kaggle run)
 
| Metric | Value |
|---|---:|
| Model | GPT-2 124M |
| Completed steps | 100,000 |
| Global step | 99,999 |
| Training loss | 2.4845 |
| Validation loss | 2.6695 |
| Context length | 1,024 |
| Batch size | 1 |
| Learning rate | 1e-5 |
| Precision | FP16 AMP on CUDA |

> 📝 **Evidence status:** These figures are reported from the original Kaggle T4 run. The 100K WikiText checkpoint and its metrics artifact are **not committed** to this repository (`*.pt` files and `results/` are gitignored; artifacts are kept locally/Kaggle), so this table cannot be re-verified from a fresh clone. Do not confuse this WikiText-100K checkpoint with the separate bilingual-SFT 100K checkpoint used in later SFT comparisons. A later 1M-step WikiText checkpoint exists locally under the same (gitignored) checkpoint storage.

### Good to Know
 
| 📌 Topic | Details |
|---|---|
| **Token positions processed** | About 1,024 per step, so roughly 102.4M positions at 100K steps. These are processed positions, not unique tokens, since the corpus is reused. |
| **Resuming** | Attach the latest checkpoint as a Kaggle Dataset and rebuild the model and optimizer with the same configuration. The target is a *total* global step, not additional steps. |
| **Saving** | Write outputs to the Kaggle working directory and verify the saved global step and validation loss before closing the session. |
| **Storage** | Checkpoints are large and excluded from Git. Keep them in Kaggle Datasets or local storage, never GitHub. |
| **Safety tip** | Keep the previous checkpoint until a later run has successfully loaded its replacement. |
 
---
 
## 📊 Results

> 📝 **Evidence status:** The tables in this section report results from the original experiments. The underlying checkpoints and result files are gitignored and **not committed**, so they are not reproducible from a fresh clone alone. The legacy evaluation code is [`scripts/evaluate.py`](scripts/evaluate.py) (note: it hardcodes the checkpoint path `checkpoints/gpt2_wikitext.pt`).

### 🏆 WikiText-103 Validation (Original vs 10K Continued Pretraining)
 
| Metric | Original GPT-2 | After 10K Steps |
|---|---:|---:|
| Cross-entropy loss | 3.2210 | **2.7844** |
| Perplexity | 25.0531 | **16.1897** |
| Loss improvement | n/a | **13.56%** |
| Perplexity improvement | n/a | **35.38%** |
 
> ✅ **Key result:** Validation perplexity fell from **25.05 to 16.19**, a **35.38% improvement**, after only 10K continued-pretraining steps.
 
### 📈 Longer Training (50K vs 100K)
 
| Checkpoint | Validation Loss | Perplexity |
|---|---:|---:|
| 50K steps | 2.7123 | 15.0640 |
| **100K steps** | **2.6695** | **14.4332** |
 
### 🔬 Domain-Shift Evaluation
 
The model was also tested on *The Verdict*, a separate corpus that was **not** the pretraining target.
 
| Metric | Original GPT-2 | 10K WikiText GPT-2 |
|---|---:|---:|
| Loss | 3.5328 | 4.3719 |
| Perplexity | 34.2201 | 79.1920 |
 
> ⚠️ **Takeaway:** Improving on a target corpus does not automatically improve every other domain. The model became better adapted to WikiText-style text and worse on this unrelated corpus. The result is kept in the project deliberately, to give an honest picture of the experiment.
 
---
 
## 🎲 Text Generation
 
**Pipeline:** Prompt → Tokenizer → Model → Next-token logits → Temperature scaling → Top-k filtering → Multinomial sampling → Generated token → *repeat*
 
| Technique | Effect |
|---|---|
| 🌡️ **Temperature** | Low values are more deterministic. High values are more diverse. |
| 🎯 **Top-k sampling** | Restricts sampling to the *k* most probable tokens |
| 🎰 **Multinomial sampling** | Draws the next token from the filtered distribution |
| 🪟 **Context management** | Trims input to fit the model's window |
| 🛑 **EOS handling** | Stops generation where applicable |
 
> 💡 **Suggested starting point:** temperature **0.8** and top-k **50**.
> The pretrained model is built for *continuation*. It only follows instructions after instruction fine-tuning.
 
---
 
## 📱 SMS Spam Classification
 
The pretrained GPT is fine-tuned for **binary SMS classification** (ham = 0, spam = 1) on the SMS Spam Collection dataset.

> 📓 **Implementation status:** This is a **notebook-based experiment** — [`notebooks/finetuning/finetune_for_classification.ipynb`](notebooks/finetuning/finetune_for_classification.ipynb) (fully executed) and [`notebooks/finetuning/llm_spam_classifier.ipynb`](notebooks/finetuning/llm_spam_classifier.ipynb) (partially executed), using the tracked dataset in `sms_spam_collection/`. The package module `src/llm/finetuning/classifier.py` is currently an empty stub, so there is no reusable classifier API in `src/`. The accuracy table below is reported from those notebook runs.
 
**Pipeline:** Raw SMS → Tokenization → Padding and truncation → Custom dataset → DataLoader → GPT fine-tuning → Spam / Ham prediction
 
**Data processing:** Pandas loading · class balancing · random shuffling · train/validation/test split · custom dataset class
 
| Epoch | Train Accuracy | Validation Accuracy |
|:---:|---:|---:|
| 1 | 70.0% | 72.5% |
| 2 | 82.5% | 85.0% |
| 3 | 90.0% | 90.0% |
| 4 | 100.0% | 97.5% |
| 5 | 100.0% | 97.5% |
 
⏱️ **Training time:** 15.82 minutes
 
---
 
## 🎓 Instruction Fine-Tuning
 
Supervised fine-tuning teaches the model to follow instructions using roughly **1,100 instruction-response examples**.

> 📓 **Implementation status:** This legacy track lives in [`notebooks/instruction_tuning/`](notebooks/instruction_tuning) (using the tracked `instruction-data.json`); several of those notebooks are partially executed or interrupted. The package module `src/llm/instruction_tuning/instruction_tuner.py` is currently an empty stub. The active chat/instruction path for this project is the [Nepali-English Bilingual SFT Track](#-nepali-english-bilingual-sft-track) below, not this legacy notebook track.
 
| Item | Details |
|---|---|
| **Sample structure** | Instruction · Input · Response |
| **Prompt style** | Standard instruction template with labelled Instruction, Input, and Response sections |
| **Data split** | 85% train · 10% test · 5% validation |
 
### Custom Collation
 
| Feature | Purpose |
|---|---|
| End-of-sequence handling | Marks where responses finish |
| Variable-length padding | Batches sequences of different sizes |
| Next-token shifting | Builds inputs and targets |
| Ignore-index masking (-100) | Padding is excluded from the loss |
| 1,024 max context | Matches the model's window |
 
The objective focuses learning on the **response tokens** while ignoring padding.
 
**Pipeline:** Instruction dataset → Prompt formatting → Tokenization → Dataset → Custom collate → DataLoader → SFT → Instruction-following generation
 
---
 
## 🤖 Legacy Ollama Evaluation Demo

Instruction-following responses are scored by a **locally running Ollama model**, with no hosted LLM API required.

> 📓 **Status:** This is a **legacy demo notebook**, [`notebooks/instruction_tuning/evaluate_with_ollama.ipynb`](notebooks/instruction_tuning/evaluate_with_ollama.ipynb), not an active evaluation pipeline — there is no Ollama code in the `src/` or `scripts/` Python modules, and the notebook's last committed outputs contain errors. It requires a local Ollama server (and `psutil`, which is intentionally not in `requirements.txt`). The active bilingual evaluation is [`scripts/compare_checkpoints.py`](scripts/compare_checkpoints.py) (loss/perplexity and heuristic generation checks; see the bilingual status note in the README header).
 
| Step | Description |
|:---:|---|
| 1️⃣ | Test dataset loaded |
| 2️⃣ | Ollama process check (via `psutil`) |
| 3️⃣ | Scoring prompt constructed |
| 4️⃣ | Local Ollama API called (via `urllib`) |
| 5️⃣ | Integer score extracted from the response |
| 6️⃣ | Scores aggregated across the test set |
 
**Design choices:** fixed generation settings for reproducibility · integer-only score extraction · graceful handling of conversion errors · batch evaluation
 
---
 
## 🇳🇵 Nepali-English Bilingual SFT Track
 
The active development track adapts the 124M model for **Nepali-English bilingual chat**.
 
### 🧩 Components
 
| Area | What it does |
|---|---|
| **Attention masking** | Adds optional key-padding masks that combine cleanly with causal masking |
| **SFT formatting** | Handles multi-turn system, user, and assistant conversations with end-of-text termination |
| **Loss masking** | Only assistant tokens contribute to the loss |
| **Training features** | Cosine decay with warmup · gradient accumulation · AMP · atomic checkpointing · strict resume validation · weights-only initialization |
| **Evaluation** | Compares any named checkpoints on identical validation batches and fixed prompts, reporting overall and per-language loss and perplexity, UTF-8 completeness, EOS stopping, repetition, and prompt echo |
| **Inference** | Interactive chat CLI with optional system prompt, context trimming, and UTF-8 boundary-safe decoding |
 
### 🗂️ Dataset Curation
 
| Dataset | Records |
|---|---:|
| Source training split | 118,014 |
| Source validation split | 4,377 |
 
Quality audits found **translation noise, `<think>` monologues, system-prompt mismatches, and non-bilingual entries**. That led to two separate curation modes that are never mixed:
 
| | 👤 Human Review Mode | 🤖 Automated Validation Mode |
|---|---|---|
| **Approach** | Strict manual review of every record | Deterministic rule-based screening of the full source |
| **Checks** | Include / exclude / needs-review decisions | SFT structure · encoding corruption · language-pair consistency · quality flags · no think blocks · no translation tasks · within-context length · no duplicates |
| **Output** | Latest human "include" events only | **69,167 train / 2,855 validation** |
| **Provenance** | Human | `automated_validation_v1` (never labelled human) |
| **Status** | In progress: 31 events reviewed (13 include, 16 exclude, 2 needs review) | Built and hash-verified |
 
**Automated dataset composition (train tokens):**
 
| Devanagari Nepali | English | Mixed | Romanized |
|---:|---:|---:|---:|
| 79.8% | 18.9% | 1.1% | 0.2% |
 
> ⚠️ Passing deterministic checks does **not** prove factual correctness or natural Nepali phrasing.

**Human-review workflow improvements:** decision-provenance labels · Nepali-first batch ordering · offline review packets with validated, append-only import · AI or heuristic suggestions are never converted into human approvals.

**Provenance and lineage (audited 2026-12-30):** Source train/validation records (118,014 / 4,377) combine cleaned Nepali ShareGPT-style data (`data/sft_clean`, derived from `data/merged_dataset.jsonl` — upstream source IDs are preserved in that merged file but collapsed to `sft_clean` in final SFT metadata) with English OASST1 conversations (`scripts/prepare_oasst1_english.py` documents the OASST1 dataset card as Apache-2.0; equivalent license documentation for the Nepali upstream sets is **not recorded in this repo and must be verified before redistribution**). The automated builder ([`scripts/build_automated_dataset.py`](scripts/build_automated_dataset.py)) screens deterministically (`automated_validation_v1`, never human-labelled): 69,167 train / 2,855 validation eligible. Token-balanced variants then subsample: **balanced v1** (32,046 train records; the dataset the 1M checkpoint actually trained on) and **balanced highq** (33,340 train records, [`scripts/build_balanced_highq.py`](scripts/build_balanced_highq.py), provenance `automated_validation_v1_balanced_highq`) prepared for the still-disabled 1M → 1.25M notebook — that highq phase has **not** been trained yet. Build reports with SHA-256 hashes live in each dataset's build directory (gitignored data). Deterministic gates do not prove factual correctness or natural Nepali phrasing; the human-mode build remains not-ready (13 train / 0 validation approvals).

**Training configuration:** SFT runs are weights-only chained phases ([`src/llm/training/sft_trainer.py`](src/llm/training/sft_trainer.py), [`scripts/train_sft.py`](scripts/train_sft.py)): context 1,024 · batch size 1 · gradient accumulation 1 · AdamW with warmup (200 steps) and cosine decay to 10% · AMP · periodic checkpoints every 5,000 updates · validation every 5,000 updates on the **first 20 validation batches only** (a noisy monitoring slice — not a quality estimate; see limitations). Each phase restarts optimizer/scheduler/scaler fresh, so a checkpoint's stored `global_step` counts **that phase only** (e.g. the "1M" file stores 250,000) while the filename encodes cumulative steps. The 1M phase ran 250,000 updates over ~32K records (≈7.8 epochs; LR 5e-6).

**Checkpoint comparison evidence (local artifacts, gitignored):** On the older **full** 4,377-record validation (`results/stage_c_full_evaluation`): WikiText-1M baseline loss 2.7078 (Nepali 1.9584 / English 4.4599), SFT-10K 1.4698 (1.0141 / 2.6141), SFT-100K 1.4817 (0.7490 / **3.3630** — English already degrading). Partial 20-batch monitoring during the automated-v2 continuation showed the same pattern (English 3.4372 → 4.2388 by 300K cumulative). The latest 750K-vs-1M comparison is the partial 200-batch table below. No checkpoint has passed a full-validation + semantic evaluation, and none is claimed verified.

### 🏁 Training Journey to 1M Steps

| Phase | Starting weights | Dataset | Steps added | Cumulative |
|---|---|---|---:|---:|
| 1 | Pretrained GPT-2 weights | Automated v2 (Nepali-heavy) | 100,000 | 100,000 |
| 2 | 100K checkpoint (weights-only) | Automated v2 | 200,000 | 300,000 |
| 3 | 300K checkpoint (weights-only) | Automated v2 | 200,000 | 500,000 |
| 4 | 500K checkpoint (weights-only) | Automated v2 | 250,000 | 750,000 |
| 5 — English recovery | 750K checkpoint (weights-only, LR 5e-6) | **Balanced v1** (48.3% Nepali / 48.3% English tokens) | 250,000 | **1,000,000** |

Each phase starts with fresh optimizer/scheduler state: true resume cannot extend a phase scheduler total (the trainer rejects changed total steps by design), so phases chain by weights-only initialization. The notebook enforces an 11-hour session budget with periodic checkpoints every 5,000 steps and cross-session resume with identical settings. Its SIGINT timed stop currently does **not** trigger an atomic save in `sft_trainer.py`, so up to 5,000 updates can be lost. At the measured ~6.8 steps/sec, a 250K phase needs about 10.3 hours of compute before validation/save overhead.

### 📊 Partial Comparison: 750K vs 1M Balanced (200 / 2,855 validation sequences)

| Metric | 750K | 1M balanced | Change |
|---|---:|---:|---:|
| **Overall loss** | 1.8326 | **1.7437** | ✅ −4.85% |
| **Nepali loss** | 0.5488 | 0.5629 | ⚠️ +2.57% (small) |
| **English loss** | 4.6666 | **4.3523** | ✅ −6.74% (first English improvement) |
| Complete replies | 4/17 | **11/17** | ✅ much better |
| EOS stopping | 1/17 | 2/17 | ✅ slightly better |

**This is a partial comparison, not a full-validation result or model-selection proof.** `results/cmp_750_1M_full200/evaluation_config.json` reports `scope: partial`, 200/2,855 sequences, and 61,932 supervised tokens. On that slice, 1M improves overall loss and UTF-8 completeness relative to 750K, but Nepali loss slightly worsens, repetition worsens (`0.3028` vs `0.2361` repeated-word fraction), and EOS stopping remains rare (2/17 vs 1/17; 15/17 hit the 80-token cap). Manual inspection of generated responses shows factually wrong answers, language reversal, persona leakage, and broken instruction following; therefore **`checkpoints/gpt2_bilingual_sft_step_1M.pt` is an experimental checkpoint, not a final model**. No further training is authorized until the P0 fixes below are applied and full validation plus semantic evaluation are run. Checkpoints are kept locally and on Kaggle (never committed to GitHub).

### ⚠️ Known Limitations (bilingual SFT)

- **SFT turn-supervision bug:** `_encode_messages` in [`src/llm/preprocessing/sft_dataset.py`](src/llm/preprocessing/sft_dataset.py) masks the newline after assistant content (`-100`); only the final EOT is supervised, so the model is never trained to emit a clean turn ending. Evaluation/inference truncate at `"\nuser:"`, hiding turn leakage instead of measuring it. Existing tests assert the current masking, so the bug is codified. Fixing it changes training semantics and needs retraining — not done in the audit phases.
- **Tokenizer:** GPT-2 BPE needs ~1.55 tokens per Devanagari character (vs ~0.22 for English) and produces many single-byte tokens, shrinking the effective Nepali context and truncating Nepali generations at small token budgets. A Nepali-aware tokenizer is a separate v2 effort (new embeddings/head + retraining), not a patch.
- **Validation mismatch:** highq validation was copied unchanged, so 382/2,855 validation records fail the stricter highq training gates (350 assistant-too-long). Train/validation distributions therefore differ by design-of-record, and 20-batch monitoring loss (~0.87) wildly understates 200-batch loss (~1.74).
- **Data quality:** automated-only provenance (no human semantic verification); 196 highq train records have consecutive assistant turns; 191 duplicate record IDs; refusal/denial-style assistant turns are over-represented; upstream Nepali dataset licenses are undocumented in this repo (see provenance note above).
- **Model quality:** current checkpoints fail basic factual (e.g. capital-of-Nepal), language-adherence, translation-direction, arithmetic, system-format, and EOS-stopping checks on the fixed prompt set, and repeat heavily. English degraded during the Nepali-heavy phases and only partially recovered on validation loss after balancing — outputs remain unusable in both languages. Do not launch the pending 250K-step phase until the Immediate Engineering Fixes below are done and short corrected runs beat the current checkpoints on full + semantic evaluation.

### 🚦 Current Readiness

| Area | Status |
|---|---|
| 👤 **Human-mode dataset** | 🔴 Not ready for training. 13 train / 0 validation human approvals so far. |
| 🤖 **Automated + balanced datasets** | 🟡 Built and hash-verified (automated v2 and balanced v1), but automated-only and not human/semantically verified |
| ☁️ **Kaggle training** | 🟡 Completed through 1M cumulative phase steps in guarded runs; the 1M → 1.25M notebook remains launch-disabled |
| ⚠️ **Model status** | 🟡 Experimental 1M balanced checkpoint; not selected by full validation and not release-ready |
| 🔐 **Checkpoints** | Kept locally and on Kaggle as separate datasets; never in GitHub |

### 🛠️ Immediate Engineering Fixes

1. **Fix SFT turn supervision:** supervise the assistant turn terminator/EOS in `SFTConversationDataset`, align `format_chat_prompt`, and stop generation on EOS instead of hiding `\nuser:` leakage by truncation.
2. **Make evaluation trustworthy:** make full 2,855-sequence validation the default/reporting requirement, label partial scopes explicitly, score prompts semantically, and measure turn leakage before truncating.
3. **Clean the data:** resolve the 382 validation records that fail current high-quality training gates, 196 consecutive-assistant records, duplicate IDs, refusal/noise concentration, and document upstream source licenses.
4. **Harden training/ops:** add SIGINT-safe checkpoint saving, keep the best checkpoint, and keep `RUN_PILOT = False` until the above pass.

---
 
## 🏃 Training & Evaluation Infrastructure
 
| 🏋️ Training Loop | 📊 Evaluation Framework |
|---|---|
| Reproducibility seeds | Cross-entropy loss |
| GPU / CPU device selection | Perplexity |
| Automatic mixed precision | Deterministic validation batches |
| Gradient scaling | Baseline vs trained comparisons |
| Train and validation loss tracking | Text generation comparisons |
| Tokens-seen tracking | Dataset-specific evaluation |
| Periodic evaluation | JSON result storage |
| Checkpoint save and resume | Saved generation samples |
| Wall-clock timing | |
 
---
 
## 🧪 Testing
 
The repository has a pytest suite (**140 tests**: 138 CPU-compatible tests plus 2 external-weight tests in `tests/weights/test_gpt2_loader.py` marked `@pytest.mark.external`, because they need the legacy TensorFlow GPT-2 download stack and local weights) and a **72-test Kaggle bundle suite** (`kaggle_upload/tests/`). CI runs on GitHub Actions with Python 3.11 (see [`.github/workflows/ci.yml`](.github/workflows/ci.yml)): the CPU job runs everything except the external tests, and a separate job runs the external tests so skips/failures stay visible instead of being hidden. Test configuration lives in [`pytest.ini`](pytest.ini) and [`tests/conftest.py`](tests/conftest.py).

| 🧩 Covered Area | 🧩 Covered Area | 🧩 Covered Area |
|---|---|---|
| Attention | Decoding | GPT model |
| Inference | Preprocessing | Training (incl. SFT pipeline) |
| Transformer blocks | Weight loading | Kaggle upload bundle |

> 📝 **Coverage notes:** The former 0-byte placeholder tests for finetuning/config/instruction_tuning were deleted during the 2026-12-30 cleanup (they collected 0 tests), and several legacy demo-style files under `tests/` define a `main()` instead of pytest tests (0 collected). The corresponding SMS/instruction implementations are notebook-based (see above), so they have no package-level test coverage yet.
 
---
 
## 🧰 Tech Stack
 
| Category | Tools |
|---|---|
| 💻 **Language** | Python |
| 🔥 **Deep Learning** | PyTorch · CUDA · Automatic Mixed Precision |
| 📝 **NLP** | tiktoken · GPT-2 BPE tokenizer |
| 🗃️ **Data** | NumPy · Pandas · Regular expressions |
| 📈 **Visualization** | Matplotlib |
| 🏠 **Local AI** | Ollama |
| 🛠️ **Utilities** | psutil · urllib · JSON · PyTorch checkpointing |
 
---
 
## 🔄 Complete Project Pipeline
 
| Stage | Description |
|:---:|---|
| 1️⃣ | **Raw text and data** |
| 2️⃣ | **Tokenization and preprocessing** |
| 3️⃣ | **GPT-style Transformer** implemented in PyTorch |
| 4️⃣ | **Official GPT-2 weight loading** |
| 5️⃣ | **Continued pretraining** on WikiText-103 |
| 6️⃣ | **Checkpointing and training resumption** |
| 7️⃣ | **Branches into:** 🎲 Text generation · 📱 SMS classification · 🎓 Instruction SFT · 🇳🇵 Bilingual SFT |
| 8️⃣ | **Evaluation and results** (checkpoint comparison; legacy Ollama demo notebook) |
 
---
 
## 🤖 MCP Integration
 
The repository can be explored by MCP-compatible AI coding tools through **GitMCP**.
 
🔗 **Endpoint:** `https://gitmcp.io/Arjun-Bhattarai/LLMs`
 
Add it as an SSE server named "LLMs Docs" in your tool's MCP settings. Compatible assistants can then:
 
* Explain the Transformer implementation
* Locate specific modules
* Navigate the training pipeline
* Understand the fine-tuning components
* Explore the project architecture
 
---
 
## 📌 Project Status
 
### ✅ Verified Milestones
 
| Milestone | Status |
|---|:---:|
| GPT-2-small architecture implemented from scratch and tested (standard GPT-2 replica; untied head, 163M params) | ✅ Implemented |
| OpenAI GPT-2 weights loaded into the custom model | ✅ Implemented |
| WikiText-103 continued pretraining (10K steps) | 📝 Reported (checkpoint/results not committed) |
| Kaggle continuation (100K reported; 1M-step WikiText checkpoint kept locally) | 📝 Reported (artifacts not committed) |
| Text generation with temperature and top-k | ✅ Implemented |
| SMS spam classification fine-tuning | 📓 Notebook experiment |
| Instruction fine-tuning (legacy track) | 📓 Legacy notebooks |
| Ollama evaluation | 📓 Legacy demo notebook (requires local Ollama server) |
| Bilingual SFT pipeline implemented and tested | ✅ Implemented (model quality: experimental — see status note at top) |
| Checkpoint comparison tool and UTF-8 inference pipeline | ✅ Implemented |
| Automated-validation dataset builder | ✅ Implemented |
| Synchronized Kaggle deployment bundle | ✅ Implemented (72 bundle tests pass) |
| Human-review dataset (31 events so far) | 🔄 In progress |
| Bilingual SFT training (through 1M cumulative phase steps) | 🟡 Experimental checkpoints (partial evaluation only — see above) |
 
### 📊 Summary of the Original Experiment
 
| Metric | Value |
|---|---|
| Model | GPT-2-small architecture (untied output head) |
| Parameters | 163,037,184 |
| Dataset | WikiText-103 |
| Training type | Continued pretraining |
| Baseline steps | 10,000 |
| Validation perplexity | 25.05 → 16.19 |
| Improvement | **35.38%** |
 
The project traces a full journey: from implementing Transformer components by hand, to loading a real pretrained GPT-2, adapting it to a new corpus, and extending it to a bilingual chat model.

### 🧭 Evidence Map

Status key — **Implemented:** code in this repo · **Reported:** results from original runs whose checkpoints/result files are gitignored and not committed · **Notebook:** implemented as an executed/interactive notebook · **External:** separate repository.

| Claim | Implementation | Status |
|---|---|---|
| GPT-2 architecture (from scratch) | [`src/llm/gpt/model.py`](src/llm/gpt/model.py), [`src/llm/attention/multi_head_attention.py`](src/llm/attention/multi_head_attention.py), [`src/llm/transformer/`](src/llm/transformer) | Implemented (standard GPT-2 replica; untied head) |
| Pretrained GPT-2 weight loading | [`src/llm/weights/gpt2_loader.py`](src/llm/weights/gpt2_loader.py) | Implemented (124M exercised; larger configs defined) |
| Tokenization | [`src/llm/preprocessing/bpe.py`](src/llm/preprocessing/bpe.py) (tiktoken GPT-2 BPE) | Implemented |
| WikiText-103 continued pretraining + results | [`src/llm/training/trainer.py`](src/llm/training/trainer.py), [`scripts/train.py`](scripts/train.py), [`continue_gpt2_training.ipynb`](continue_gpt2_training.ipynb) | Implemented; numeric results Reported |
| SMS spam classification | [`notebooks/finetuning/`](notebooks/finetuning), `sms_spam_collection/` | Notebook |
| Legacy instruction fine-tuning | [`notebooks/instruction_tuning/`](notebooks/instruction_tuning) | Notebook (legacy; superseded by bilingual SFT) |
| Ollama scoring | [`notebooks/instruction_tuning/evaluate_with_ollama.ipynb`](notebooks/instruction_tuning/evaluate_with_ollama.ipynb) | Notebook (legacy demo; needs local Ollama server) |
| Nepali–English bilingual SFT | [`scripts/build_automated_dataset.py`](scripts/build_automated_dataset.py), [`scripts/build_balanced_highq.py`](scripts/build_balanced_highq.py), [`src/llm/training/sft_trainer.py`](src/llm/training/sft_trainer.py), [`scripts/train_sft.py`](scripts/train_sft.py), [`scripts/compare_checkpoints.py`](scripts/compare_checkpoints.py) | Implemented; checkpoint quality experimental (see status note at top) |
| Tests / CI | [`pytest.ini`](pytest.ini), [`tests/conftest.py`](tests/conftest.py), [`.github/workflows/ci.yml`](.github/workflows/ci.yml) | Implemented (140 root tests; 72 bundle tests) |
| Retrieval-augmented generation (RAG) | Separate repository (below) | External — not in this codebase |

> 📓 **Notebook execution status (verified 2026-12-30):** 11 standalone educational notebooks under `notebooks/` execute end-to-end locally. `notebooks/preprocessing/data_preprocessing.ipynb` currently fails (a `Tokenizer` shadowing bug in a cell that was skipped in the committed run), and the `%run`-chain notebooks assume the working directory is `notebooks/` and currently fail on a CPU/CUDA device mismatch in their generation cells. Fine-tuning/instruction-training notebooks additionally require downloads, TensorFlow weight loading, or long training runs, and the Kaggle notebooks require Kaggle mounts/GPU sessions; those were not re-executed. Committed outputs in partially executed notebooks may therefore be stale.

---

## 🔍 Audit Report (2026-12-30)

Independent audit of this repository against three external findings (architecture novelty, testing/CI, README evidence), executed in six phases. Summary:

| # | Finding | Resolution | Status |
|---|---|---|---|
| 1 | GPT-2 architecture is standard, not novel | Documented as a from-scratch standard GPT-2-small replica with an untied head (163,037,184 params); own engineering contributions listed separately (Architecture section) | ✅ Addressed (documentation) |
| 2 | No CI | GitHub Actions workflow (`.github/workflows/ci.yml`): Python 3.11, CPU PyTorch, CPU test job + separate external-weight job | ✅ Added (observe first remote run after push) |
| 3 | Test files blocked by unresolved imports | `pytest.ini` `pythonpath` (`src`, `.`, `scripts`) + `tests/conftest.py` (root and Kaggle bundle) + explicit `scripts` package; verified under `--import-mode=importlib` from a different working directory | ✅ Addressed |
| 4 | External/GPU/checkpoint-dependent tests mixed into suite | The 2 GPT-2 weight-loading tests are marked `@pytest.mark.external` and run in a separate CI job — visible, not hidden | ✅ Separated |
| 5 | Notebooks unexecuted / stale / interrupted | All 27 notebooks audited: 11 freshly executed and passing; `data_preprocessing` fails (cell bug); `%run`-chain notebooks fail (CPU/CUDA mismatch); Kaggle/training/Ollama notebooks blocked as documented. Committed outputs were **not** overwritten | ⚠️ Documented (fixes pending) |
| 6 | README claims exceed committed evidence (RAG, "verified 100K", Ollama, SMS/instruction modules, test coverage) | Corrected in place: results labeled *Reported* (artifacts gitignored, not committed), Ollama/SMS/instruction labeled notebook/legacy, testing stated with actual counts, and an Evidence Map added. RAG is the author's **next, separate** project (built after this LLM) | ✅ Addressed |
| 7 | Bilingual SFT quality & provenance | Provenance (automated, not human), training configurations, checkpoint comparisons, and known limitations documented above. Checkpoints remain **experimental**; the 1M → 1.25M run stays launch-disabled | ⚠️ Documented, **not fixed** (SFT newline bug + tokenizer need an approved retrain/v2) |

**Verified results (2026-12-30, local re-run):** root suite **140 passed** (138 CPU + 2 external), 0 failed; Kaggle bundle suite **72 passed**; all relative README links resolve.

**Cleanup (2026-12-30):** deleted scratch diagnostics (`inspect_checkpoint.py`, `inspect_sft_data.py`, `test_next_token.py`), three 0-byte placeholder test files, and `__pycache__` caches. Untouched by design: `notebooks/`, `src/llm/`, `kaggle_upload/`, `checkpoints/`, `data/`, and `results/`.

**Remaining manual verification:** observe the first GitHub Actions run after push; decide on the SFT turn-supervision fix + retrain experiment; human review of bilingual data; verify upstream Nepali dataset licenses before redistribution. (The OS-locked `.pytest_cache/` directory is gitignored cache and could not be removed.)

---

## 👨‍💻 Author
 
Built by **Arjun Bhattarai** as a deep learning systems project focused on understanding the internal mechanics of modern LLMs.
 
**Attention → Transformer blocks → GPT architecture → Pretrained weight loading → Continued pretraining → Fine-tuning → Instruction tuning → Evaluation**
 
---
 
## 🔗 Next Project
 
### 📚 RAG From Scratch — my next project (separate repository)

After completing this GPT-style LLM project, I built a **separate** retrieval-augmented generation system as my next project. It extends the LLM foundations explored here into a RAG system covering retrieval, reranking, query transformation, advanced indexing, CRAG, Self-RAG, long-context processing, and local LLM inference.

> 📝 **Scope note:** The RAG system lives in its own repository (link below) and is **not part of this codebase** — there is no retrieval/RAG implementation in this repo. It is listed here only as the author's next project after this LLM.

👉 **[RAG-with-LangChain](https://github.com/Arjun-Bhattarai/RAG-with-LangChain) — separate repository**
 
---
 
<div align="center">
 
⭐ **If you find this project useful, consider giving it a star!** ⭐
 
</div>
 
