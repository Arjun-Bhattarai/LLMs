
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
| Learned positional embeddings | Kaggle T4 GPU continuation to 100K steps | Local Ollama-based response scoring |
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
 
The model follows a **GPT-2-style decoder-only Transformer**.
 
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
 
---
 
## ⚙️ Tokenization
 
The project starts with a simple custom tokenizer to teach preprocessing fundamentals, then moves to the **GPT-2 BPE tokenizer** (via `tiktoken`) for all real training, evaluation, and generation.
 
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
 
---
 
## ☁️ Kaggle GPU Training
 
The 10K-step checkpoint was continued on a **Tesla T4 GPU on Kaggle**, using the same tokenizer, model configuration, preprocessing, and optimizer settings as the original run.
 
### Verified 100K Checkpoint
 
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
 
## 🤖 Automated Evaluation with Ollama
 
Instruction-following responses are scored by a **locally running Ollama model**, with no hosted LLM API required.
 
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
 
The repository includes automated tests for every major component, so each piece can be verified independently.
 
| 🧩 Covered Area | 🧩 Covered Area | 🧩 Covered Area |
|---|---|---|
| Attention | Decoding | Fine-tuning |
| GPT model | Inference | Instruction tuning |
| Preprocessing | Training | Transformer blocks |
| Weight loading | Kaggle upload bundle | |
 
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
| 8️⃣ | **Evaluation and results** (including Ollama scoring) |
 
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
| GPT-2 124M architecture implemented and tested | ✅ |
| OpenAI GPT-2 weights loaded into the custom model | ✅ |
| WikiText-103 continued pretraining (10K steps) | ✅ |
| Kaggle continuation (20K and 100K total steps) | ✅ |
| Text generation with temperature and top-k | ✅ |
| SMS spam classification fine-tuning | ✅ |
| Instruction fine-tuning | ✅ |
| Automated Ollama evaluation | ✅ |
| Bilingual SFT pipeline implemented and tested | ✅ |
| Checkpoint comparison tool and UTF-8 inference pipeline | ✅ |
| Automated-validation dataset builder | ✅ |
| Synchronized Kaggle deployment bundle | ✅ |
| Human-review dataset (31 events so far) | 🔄 In progress |
| Bilingual SFT pilot (100K → 300K steps) | ⏳ Awaiting launch |
 
### 📊 Summary of the Original Experiment
 
| Metric | Value |
|---|---|
| Model | GPT-2 124M |
| Parameters | 163M |
| Dataset | WikiText-103 |
| Training type | Continued pretraining |
| Baseline steps | 10,000 |
| Validation perplexity | 25.05 → 16.19 |
| Improvement | **35.38%** |
 
The project traces a full journey: from implementing Transformer components by hand, to loading a real pretrained GPT-2, adapting it to a new corpus, and extending it to a bilingual chat model.
 
---
 
## 👨‍💻 Author
 
Built by **Arjun Bhattarai** as a deep learning systems project focused on understanding the internal mechanics of modern LLMs.
 
**Attention → Transformer blocks → GPT architecture → Pretrained weight loading → Continued pretraining → Fine-tuning → Instruction tuning → Evaluation**
 
---
 
## 🔗 Next Project
 
### 📚 RAG From Scratch
 
Extends this LLM foundation into a retrieval-augmented generation system covering retrieval, reranking, query transformation, advanced indexing, CRAG, Self-RAG, long-context processing, and local LLM inference.
 
👉 **[RAG-with-LangChain](https://github.com/Arjun-Bhattarai/RAG-with-LangChain)**
 
---
 
<div align="center">
 
⭐ **If you find this project useful, consider giving it a star!** ⭐
 
</div>
 
