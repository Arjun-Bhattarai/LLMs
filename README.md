# GPT-2 from Scratch — Nepali-First Bilingual SFT

A GPT-style decoder-only language model (124M) implemented from scratch in PyTorch, loaded with official GPT-2 weights, continued-pretrained on WikiText-103, and now adapted toward **Nepali-first bilingual (Nepali–English) supervised fine-tuning**. The project is educational and reproducibility-focused: every stage — data, training, resumption, evaluation — is implemented openly and guarded by tests and hash verification.

**Current status (2026-12-15):** the automated-validation dataset is ready and synced into the Kaggle bundle locally (training launch pending the owner’s explicit flip); the human-approved dataset is still in progress (13 train / 0 validation human approvals). No training is launched automatically — the pilot notebook keeps its launch gate off by default.

## Highlights

- Custom GPT-2 architecture in PyTorch: scaled dot-product causal attention, multi-head attention, learned positional embeddings, padding-aware attention masks.
- Official GPT-2 124M weights loaded into the custom model with shape validation.
- Continued pretraining on WikiText-103 (original local run to 10K steps; Kaggle continuation verified to 100K total steps).
- Bilingual SFT pipeline: assistant-only loss masking (−100 on prompt/system/user tokens), single next-token shifting, cosine schedule with warmup, gradient accumulation, AMP mixed precision, atomic checkpointing, and strict resume validation (incompatible checkpoints are refused, never silently restarted).
- Two honestly-labelled dataset modes — human-approved and automated-validation — that can never be mixed in one build (see Datasets).
- Deterministic checkpoint comparison on identical validation batches, plus interactive inference with UTF-8-safe decoding and EOS stopping.

## System flow

```mermaid
flowchart LR
    A["WikiText-103<br/>Nepali conversational data + OASST1 English"] --> B["Preparation and leakage-safe splitting"]
    B --> C["Bilingual audit<br/>language, structure, duplicates"]
    C --> D["Review queues + D3 baseline"]
    D --> E["Human review<br/>D3.1 packets, append-only history"]
    D --> F["Automated validator<br/>deterministic rules"]
    E --> G["Human dataset builder<br/>explicit human approvals only"]
    F --> H["Automated dataset builder<br/>automated provenance only"]
    G --> I{"Training preflight gate"}
    H --> I
    I --> J["Kaggle SFT sessions<br/>periodic checkpoints, timed budget, resume"]
    J --> K["Download phase checkpoint"]
    K --> L["Compare checkpoints on validation"]
    L --> M["Inference quality check"]
    M --> N{"Nepali-first quality improved?"}
```

## Model

| Component | Value |
|---|---|
| Architecture | Decoder-only GPT-2 (custom implementation) |
| Parameters | 163M total (124M class), 12 layers, 12 heads, 768 dimensions |
| Context / vocabulary | 1,024 tokens / 50,257 GPT-2 BPE tokens |
| Tokenizer | GPT-2 BPE via tiktoken; English, Devanagari Nepali, and mixed text round-trip losslessly |
| Precision | FP16 AMP on GPU |

Text is tokenized, embedded (token + learned position), processed by 12 blocks of causal multi-head self-attention with residual connections and feed-forward networks, then projected to next-token logits for generation by sampling or greedy decoding.

## Datasets

**Source corpus.** Bilingual SFT sources are split-preserved: 118,014 training records and 4,377 validation records (117,547 / 4,357 structurally usable). Heuristic assistant-token shares in the source are roughly 73% Nepali Devanagari, 22% English, 3% mixed, under 1% Romanized Nepali — code-switching supply is genuinely thin and is never fabricated.

**Two provenance modes (never mixed):**

| Mode | Rule | Train | Validation |
|---|---|---:|---:|
| Human (D3.1) | Latest explicit human `include` event only, with reason | 13 | 0 |
| Automated (`automated_validation_v1`) | Deterministic rules: structure, encoding, corruption markers, language-pair/system compliance, no `<think>` blocks, no translation tasks, no quality flags, within context, exact-duplicate free | 69,167 | 2,855 |

Automated-mode token shares: train 79.8% Nepali Devanagari / 18.9% English / 1.1% mixed / 0.2% Romanized; validation 73.0% / 26.1% / 0.9% / 0.1%. Deterministic passing proves format and language consistency — **not** factual correctness or natural Nepali phrasing. Translation-task and `<think>`-block records are excluded entirely under this mode. Human review (31 events so far) remains available and append-only; the packaged human overlay is rebuilt only at review checkpoints.

## Training flow

```mermaid
flowchart TD
    A["Verified 100K SFT checkpoint<br/>weights-only initialization"] --> B["Continuation phase<br/>200,000 additional updates<br/>batch-size 1, automated dataset"]
    B --> C{"11-hour session budget"}
    C -->|"budget reached, progress saved every 5,000 steps"| D["Copy latest phase checkpoint<br/>into Kaggle bundle"]
    D --> B
    C -->|"200,000 phase steps complete"| E["Phase checkpoint<br/>200K phase = 300K cumulative updates"]
    E --> F["Download checkpoint + metrics"]
    F --> G["Compare vs prior 100K<br/>same validation batches"]
    G --> H["Inference checks<br/>Nepali, English, Romanized prompts"]
```

Continued pretraining originally used WikiText-103 (119M training tokens) with AdamW, learning rate 1e-5, batch size 1, and FP16 AMP. The SFT continuation initializes from the verified 100K checkpoint **weights only** (fresh optimizer/scheduler — that checkpoint predates current resume metadata, and the trainer deliberately rejects unsafe resumes), then runs 200,000 further updates on the automated dataset. A 200K-step run does not fit one ~12-hour Kaggle session, so the notebook enforces an 11-hour budget, saves periodic checkpoints, and resumes the same phase next session with identical settings (the trainer rejects resume if total steps, dataset, or batch settings differ). The saved checkpoint’s internal step counter counts the current phase only; cumulative updates are prior plus phase.

Checkpoints are large (~2 GB each) and are intentionally **not** stored on GitHub; they live locally and as Kaggle datasets. The pilot notebook’s launch gate stays off until the preflight checklist passes and the owner records a launch decision naming the dataset build hash.

## Evaluation and inference

Checkpoint comparison evaluates arbitrarily named checkpoints on identical validation batches and fixed prompts, reporting overall and per-language assistant loss/perplexity plus UTF-8 completeness, EOS stopping, repetition, and prompt echo. Inference provides interactive bilingual chat with the same serialization used in training, optional system prompts, context trimming, and byte-safe decoding. Passing tests does not mean the dataset is ready — evaluation results, not test counts, decide whether a checkpoint is kept.

## Verified results so far

- **WikiText-103 (original 10K run):** validation perplexity 25.05 → 16.19 (−35.4%) versus the original GPT-2 weights on identical batches.
- **Kaggle continuation to 100K total steps:** validation loss 2.6695, perplexity 14.43 (improving on the 50K checkpoint); earlier steps are resumable from Kaggle datasets.
- **Domain shift (honest negative result):** on the unseen *Verdict* corpus, perplexity worsened (34.2 → 79.2) — improving on the target corpus can hurt elsewhere, so results are reported per-corpus, never hidden.
- **SMS spam fine-tuning:** 97.5% validation accuracy by epoch 4–5.
- **Test suites (2026-12-14):** 139 root tests and 72 Kaggle-bundle tests pass; the bundle is hash-synced with the root for all shared code (two bundle-specific files intentionally differ).

## Status, limitations, and rules

- Human-approved data is **not training-ready** (13 train / 0 validation); the automated pool is ready as a rule-screened corpus, with the semantic-quality caveat above.
- Mixed-language and Romanized Nepali supply are small in every mode; no data is duplicated, machine-translated, or relabelled to meet a target ratio.
- Train/validation isolation is enforced by construction and checked by both builders (no validation record ever enters training; no cross-split duplicate content).
- Protected source datasets and checkpoints are hash-verified; builds refuse to overwrite existing outputs.
- Training is never launched automatically; a NOT READY build is an inspection artifact only.

## Documentation

Three living documents carry the details: the final verification report (engineering, sync, and Git state), the bilingual dataset readiness document (review state, capacity, and next human actions), and the training preflight checklist (the gate every run must pass). Stage guides for the D2 queues, D3.1 human review (including offline review packets), and D3.2 triage accompany them. The Kaggle bundle carries its own short usage README.

## Author

Built by **Arjun Bhattarai** as a deep-learning systems project — understanding transformer internals directly (attention → blocks → GPT → weight loading → pretraining → fine-tuning → evaluation) rather than treating an LLM as a black box.
