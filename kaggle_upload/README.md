# GPT-2: Nepali-English Bilingual Fine-Tuning

\<p align="center">   \*\*Building a bilingual language model that understands and generates Nepali and English.\*\* \</p>

\<p align="center">   \<img src="[https://img.shields.io/badge/Model-GPT--2%20124M-blueviolet?style=for-the-badge](https://img.shields.io/badge/Model-GPT--2%20124M-blueviolet?style=for-the-badge)" />   \<img src="[https://img.shields.io/badge/Training-Bilingual%20SFT-blue?style=for-the-badge](https://img.shields.io/badge/Training-Bilingual%20SFT-blue?style=for-the-badge)" />   \<img src="[https://img.shields.io/badge/Languages-Nepali%20%7C%20English-green?style=for-the-badge](https://img.shields.io/badge/Languages-Nepali%20%7C%20English-green?style=for-the-badge)" /> \</p>

## About the Project

This project focuses on adapting the pretrained GPT-2 (124M) model to generate text in both Nepali and English using Supervised Fine-Tuning (SFT).

The goal is to explore bilingual language-model training, improve Nepali text generation in Devanagari script, and understand how dataset quality and fine-tuning influence language-model performance.

Rather than relying on hosted LLM APIs, this project involves working directly with model weights, training data, checkpoints, and evaluation.

## Current Progress

| Milestone                            | Status            |
| ------------------------------------ | ----------------- |
| GPT-2 pretrained model               | Completed         |
| Initial bilingual SFT (100K updates) | Completed         |
| Automated dataset preparation        | Completed         |
| Dataset integrity validation         | Passed            |
| Next 200K training phase             | Awaiting approval |
| 300K cumulative training updates     | Planned           |
| Final bilingual evaluation           | Pending           |

## Dataset

The current training phase uses the `final_dataset_automated_v2` dataset.

| Split      |    Records |
| ---------- | ---------: |
| Training   |     69,167 |
| Validation |      2,855 |
| **Total**  | **72,022** |

- **Readiness:** `AUTOMATED_READY`
- **Provenance:** `automated_validation_v1`
- Training and validation data are strictly separated.
- SHA-256 manifests are used to verify dataset integrity.

*Note: Automated validation confirms structural and deterministic checks, not human-reviewed linguistic or semantic quality.*

## Next Training Phase

The next phase continues from the existing 100K bilingual SFT checkpoint.

- Additional training: **200,000 updates**
- Cumulative training: **300,000 updates**
- Platform: Kaggle GPU
- Regular validation and checkpoint saving.
- Approximately 11-hour session budget.

The next training run has not started. The Kaggle notebook currently keeps its training gate disabled until the dataset and training requirements receive approval.

## Evaluation Goals

The project aims to evaluate:

- Nepali text generation and Devanagari consistency.
- English text generation.
- Response relevance and coherence.
- Improvements across successive checkpoints.
- Whether fine-tuning improves one language without degrading the other.

## Future Direction

The long-term goal is to improve bilingual generation through better training data, iterative fine-tuning, and systematic evaluation.

**The focus is not just training GPT-2 for more steps, but understanding how to make a small language model work better across two languages.**

---

\<p align="center">
&#x20; \<strong>GPT-2 · Nepali · English · Bilingual SFT\</strong>
&#x20; \<br />
&#x20; \<sub>An ongoing language-model experimentation project.\</sub>
\</p>
