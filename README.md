# 🦾 GPT-Style LLM from Scratch

### Understanding and Building Large Language Models with PyTorch

<div align="center">

![Python](https://img.shields.io/badge/Python-3.11+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![CUDA](https://img.shields.io/badge/CUDA-Mixed_Precision-76B900?style=for-the-badge&logo=nvidia&logoColor=white)
![Kaggle](https://img.shields.io/badge/Kaggle-T4_GPU-20BEFF?style=for-the-badge&logo=kaggle&logoColor=white)

**From Transformer fundamentals to pretrained weights, continued pretraining, and bilingual fine-tuning.**

</div>

---

## 📖 Overview

An end-to-end implementation of a **GPT-style decoder-only Transformer** built from scratch using PyTorch.

The project explores how LLMs work internally, covering attention mechanisms, Transformer architecture, tokenization, pretrained weight loading, training, fine-tuning, and evaluation.

Starting with the official **GPT-2 Small (124M) pretrained weights**, the model was adapted through continued pretraining on WikiText-103 and further experiments in instruction tuning and Nepali-English bilingual supervised fine-tuning.

> This is an educational and experimental project focused on understanding LLM engineering, not claiming a novel architecture or production-ready foundation model.

## ✨ Key Highlights

- Built a GPT-2-compatible Transformer architecture from scratch.
- Implemented causal multi-head self-attention and Transformer blocks.
- Loaded official OpenAI GPT-2 pretrained weights.
- Implemented GPT-2 BPE tokenization.
- Performed continued pretraining on WikiText-103.
- Trained and evaluated using CUDA and mixed precision on Kaggle GPUs.
- Explored SMS spam classification and instruction fine-tuning.
- Developed a Nepali-English bilingual SFT pipeline.
- Implemented checkpoint management, reproducible evaluation, and automated testing.

## 🧠 Model Architecture

The model follows the standard GPT-2 Small decoder-only Transformer architecture.

| Configuration | Value |
|---|---:|
| Transformer layers | 12 |
| Attention heads | 12 |
| Embedding dimension | 768 |
| Context length | 1,024 |
| Vocabulary size | 50,257 |
| Feed-forward dimension | 3,072 |
| Parameters | 163,037,184 |

**Architecture flow:**

Input Text → GPT-2 Tokenization → Token & Position Embeddings → Transformer Blocks → Layer Normalization → Output Projection → Next-Token Prediction.

### Core Concepts

- **Self-Attention:** Learns relationships between tokens.
- **Causal Masking:** Prevents access to future tokens.
- **Multi-Head Attention:** Captures different contextual relationships.
- **Layer Normalization:** Stabilizes model training.
- **GELU Activation:** Introduces non-linearity.
- **Residual Connections:** Support information and gradient flow.

## 🔄 Pretrained Weight Loading

Implemented a custom weight-loading mechanism to map official OpenAI GPT-2 checkpoint tensors into the custom PyTorch architecture.

Supports configuration for:

- GPT-2 Small — 124M
- GPT-2 Medium — 355M
- GPT-2 Large — 774M
- GPT-2 XL — 1.5B

The primary experiments use GPT-2 Small.

## 🏋️ Continued Pretraining — WikiText-103

Started with pretrained GPT-2 weights and continued training on WikiText-103 using autoregressive next-token prediction.

**Training configuration:**

- Optimizer: AdamW
- Learning rate: 1e-5
- Context length: 1,024
- Precision: FP16 Automatic Mixed Precision
- Hardware: Kaggle NVIDIA Tesla T4

### Results

| Metric | Original GPT-2 | After 10K Steps |
|---|---:|---:|
| Validation Loss | 3.2210 | **2.7844** |
| Perplexity | 25.05 | **16.19** |

<badge color="success">35.38% perplexity improvement</badge>

Longer training also showed continued improvement:

| Checkpoint | Validation Loss | Perplexity |
|---|---:|---:|
| 50K Steps | 2.7123 | 15.0640 |
| 100K Steps | **2.6695** | **14.4332** |

*Results are from original experiments. Checkpoints and result artifacts are not included in the repository, so these figures are reported rather than independently reproducible from a fresh clone.*

## 🎓 Fine-Tuning Experiments

Explored adapting the pretrained model to different tasks.

**SMS Spam Classification**
- Binary classification: Spam / Ham.
- Fine-tuned using the SMS Spam Collection dataset.
- Reported validation accuracy: **97.5%**.

**Instruction Fine-Tuning**
- Experimented with instruction-response datasets.
- Implemented response-focused loss masking.
- Explored supervised instruction tuning and generation.

*These are notebook-based experimental tracks.*

## 🇳🇵 Nepali-English Bilingual SFT

The latest development direction is adapting GPT-2 for **Nepali-English bilingual conversational generation**.

### Implemented

- Multi-turn conversation formatting.
- Assistant-only loss masking.
- Padding-aware causal attention.
- Automated dataset validation and provenance tracking.
- Checkpoint comparison and language-specific evaluation.
- Mixed-precision training and checkpoint resumption.
- UTF-8-aware text generation.

### Training Progress

<badge color="success">1M cumulative training steps completed</badge>

| Stage | Dataset | Cumulative Steps |
|---|---|---:|
| Initial training | Automated dataset | 100K |
| Continuation | Automated dataset | 300K |
| Continuation | Automated dataset | 500K |
| Continuation | Automated dataset | 750K |
| Balanced training | Nepali-English | **1M** |

### Experimental Comparison

Partial evaluation on 200 of 2,855 validation sequences:

| Metric | 750K | 1M |
|---|---:|---:|
| Overall Loss | 1.8326 | **1.7437** |
| Nepali Loss | **0.5488** | 0.5629 |
| English Loss | 4.6666 | **4.3523** |

**Important:** The 1M checkpoint is experimental, not a validated conversational model. Generated outputs still have issues with factual accuracy, language consistency, repetition, and instruction following.

### Current Challenges

- Improve assistant turn-ending and EOS supervision.
- Improve Nepali tokenization efficiency.
- Strengthen bilingual dataset quality.
- Introduce reliable full-validation and semantic evaluation.
- Reduce repetition and improve response consistency.

Further training is paused until these issues are addressed.

## 🎲 Text Generation

Implemented autoregressive text generation with:

- Temperature sampling.
- Top-k filtering.
- Multinomial sampling.
- Context-window management.
- End-of-sequence handling.

## 🧪 Testing & Reliability

- **140 root tests** verified.
- **72 Kaggle bundle tests** verified.
- GitHub Actions continuous integration.
- CPU-compatible and external-weight tests separated.
- Checkpoint validation and training-resumption checks.

## 🧰 Tech Stack

| Category | Technologies |
|---|---|
| Language | Python |
| Deep Learning | PyTorch, CUDA |
| NLP | GPT-2 BPE, tiktoken |
| Data Processing | NumPy, Pandas |
| Training | AdamW, Mixed Precision |
| Evaluation | Loss, Perplexity, Checkpoint Comparison |
| Experimentation | Jupyter, Kaggle |
| Local AI | Ollama |
| Testing | Pytest, GitHub Actions |

## 🚀 Project Journey

**Understanding → Implementation → Pretrained Weight Loading → Continued Pretraining → Fine-Tuning → Bilingual SFT → Evaluation**

This project represents my journey from understanding individual Transformer components to building and experimenting with a complete GPT-style language model.

## 🔗 Explore My Next Project

### RAG From Scratch

After building this GPT-style LLM, I moved towards Retrieval-Augmented Generation and developed a separate RAG project.

It explores document retrieval, embeddings, reranking, query transformation, advanced retrieval strategies, CRAG, Self-RAG, and local LLM inference.

👉 **[RAG-with-LangChain](https://github.com/Arjun-Bhattarai/RAG-with-LangChain)**

---

## 👨‍💻 Author

**Arjun Bhattarai**

AI Enthusiast | Building with LLMs | Backend Developer

- [GitHub](https://github.com/Arjun-Bhattarai)
- [Portfolio](https://arjunbhattarai8.com.np)

---

<div align="center">

⭐ **If you find this project interesting, consider giving it a star!**

</div>
