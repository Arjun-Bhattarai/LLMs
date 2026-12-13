"""Compare pretrained and bilingual SFT GPT-2 checkpoints on fixed data."""

import argparse
import hashlib
import json
import math
import platform
import random
import re
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

if __package__:
    from scripts.audit_bilingual_sft import classify_message_language
else:
    from audit_bilingual_sft import classify_message_language

from llm.decoding.sampling import (
    generate,
    text_to_token_ids,
    token_ids_to_text_complete,
)
from llm.gpt.config import GPT_CONFIG_124M
from llm.gpt.model import GPTModel
from llm.preprocessing.bpe import GPT2Tokenizer
from llm.preprocessing.sft_dataset import SFTBatchAdapter, SFTConversationDataset
from llm.training.sft_trainer import format_chat_prompt, load_sft_jsonl


DEFAULT_CHECKPOINTS = (
    Path("kaggle_upload/checkpoints/gpt2_wikitext_1M.pt"),
    Path("checkpoints/gpt2_bilingual_sft_10k.pt"),
    Path("checkpoints/gpt2_bilingual_sft_100k.pt"),
)
CHECKPOINT_LABELS = ("pretrained", "sft_10k", "sft_100k")
VALIDATION_PATH = Path("data/bilingual_sft/validation.jsonl")
PROMPTS_PATH = Path("data/evaluation/stage_b2_prompts.json")
RESULTS_DIR = Path("results/stage_c_full_evaluation")
MAX_NEW_TOKENS = 80
TEMPERATURE = 0.8
TOP_K = 50
SEED = 42
RELIABLE_LANGUAGE_LABELS = ("nepali_devanagari", "english")
PREMATURE_EOS_MIN_CONTENT_TOKENS = 3
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _derive_checkpoint_labels(paths):
    seen = {}
    labels = []
    for index, path in enumerate(paths, start=1):
        base = Path(path).stem or f"checkpoint_{index}"
        count = seen.get(base, 0) + 1
        seen[base] = count
        labels.append(base if count == 1 else f"{base}_{count}")
    return labels


def _parse_labeled_checkpoint(spec):
    if "=" not in spec:
        raise ValueError(f"Expected LABEL=PATH for --checkpoint, got: {spec!r}")
    label, raw_path = spec.split("=", 1)
    label = label.strip()
    raw_path = raw_path.strip()
    if not label or not raw_path:
        raise ValueError(f"Both label and path must be non-empty in --checkpoint {spec!r}")
    return label, Path(raw_path)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=(
            "Compare arbitrarily named GPT-2 checkpoints on the "
            "same validation subset and fixed prompts."
        )
    )
    parser.add_argument(
        "--checkpoint",
        action="append",
        dest="labeled_checkpoints",
        metavar="LABEL=PATH",
        help=(
            "Named checkpoint to evaluate (repeatable, e.g. "
            "--checkpoint pretrained=a.pt --checkpoint candidate=b.pt)."
        ),
    )
    parser.add_argument(
        "--checkpoints",
        nargs="+",
        type=Path,
        metavar="PATH",
        help="Override checkpoint paths in comparison order (any count >= 1).",
    )
    parser.add_argument(
        "--labels",
        nargs="+",
        metavar="LABEL",
        help="Optional labels matching --checkpoints (or overriding default 3 labels).",
    )
    parser.add_argument("--validation-path", type=Path, default=VALIDATION_PATH)
    parser.add_argument("--prompts-path", type=Path, default=PROMPTS_PATH)
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument(
        "--eval-batches",
        type=int,
        default=0,
        help="0 evaluates the full validation set; a positive value is an explicit partial smoke test.",
    )
    parser.add_argument("--eval-batch-size", type=int, default=1)
    parser.add_argument("--max-new-tokens", type=int, default=MAX_NEW_TOKENS)
    parser.add_argument("--temperature", type=float, default=TEMPERATURE)
    parser.add_argument(
        "--top-k",
        type=int,
        default=TOP_K,
        help="Sampling top-k; use 0 to disable top-k filtering.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Override the fixed seed in the prompt-set file.",
    )
    args = parser.parse_args(argv)
    if args.eval_batches < 0:
        parser.error("--eval-batches must be >= 0")
    if args.eval_batch_size < 1:
        parser.error("--eval-batch-size must be >= 1")
    if args.max_new_tokens < 1:
        parser.error("--max-new-tokens must be >= 1")
    if not math.isfinite(args.temperature) or args.temperature < 0:
        parser.error("--temperature must be finite and >= 0 (0 selects greedy decoding)")
    if args.top_k < 0:
        parser.error("--top-k must be >= 0")

    if args.labeled_checkpoints:
        if args.checkpoints is not None or args.labels is not None:
            parser.error("Do not combine --checkpoint LABEL=PATH with --checkpoints or --labels")
        selected_checkpoints = []
        seen_labels = set()
        for spec in args.labeled_checkpoints:
            try:
                label, path = _parse_labeled_checkpoint(spec)
            except ValueError as error:
                parser.error(str(error))
            if label in seen_labels:
                parser.error(f"Duplicate checkpoint label: {label!r}")
            seen_labels.add(label)
            selected_checkpoints.append((label, path))
        return args, selected_checkpoints

    paths = list(args.checkpoints) if args.checkpoints is not None else list(DEFAULT_CHECKPOINTS)
    if args.labels is not None:
        if len(args.labels) != len(paths):
            parser.error(
                f"--labels count ({len(args.labels)}) must match checkpoint count ({len(paths)})"
            )
        labels = [label.strip() for label in args.labels]
        if any(not label for label in labels):
            parser.error("Checkpoint labels passed to --labels must be non-empty")
        if len(set(labels)) != len(labels):
            parser.error("Duplicate checkpoint labels passed to --labels")
    elif args.checkpoints is None or len(paths) == len(CHECKPOINT_LABELS):
        labels = list(CHECKPOINT_LABELS)
    else:
        labels = _derive_checkpoint_labels(paths)
    return args, list(zip(labels, paths))


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def identify_checkpoint(label, path, checkpoint):
    checkpoint_path = Path(path)
    config = checkpoint.get("config")
    config_payload = json.dumps(
        config,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return {
        "label": label,
        "path": str(checkpoint_path.resolve()),
        "sha256": sha256_file(checkpoint_path),
        "size_bytes": checkpoint_path.stat().st_size,
        "global_step": checkpoint.get("global_step"),
        "config_sha256": hashlib.sha256(config_payload).hexdigest(),
    }


def load_checkpoint(path):
    if not Path(path).is_file():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    return torch.load(path, map_location="cpu", weights_only=False)


def build_model(checkpoint):
    config = checkpoint.get("config") or GPT_CONFIG_124M.copy()
    if not isinstance(config, dict):
        raise ValueError("Checkpoint model config must be a dictionary.")
    if "model_state_dict" not in checkpoint:
        raise KeyError("Checkpoint does not contain model_state_dict.")
    model = GPTModel(config)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(DEVICE)
    model.eval()
    return model, config


def load_prompt_set(path):
    prompt_path = Path(path)
    if not prompt_path.is_file():
        raise FileNotFoundError(f"Evaluation prompt set not found: {prompt_path}")
    prompt_set = json.loads(prompt_path.read_text(encoding="utf-8"))
    if not isinstance(prompt_set, dict) or prompt_set.get("schema_version") != 1:
        raise ValueError("Evaluation prompt set must use schema_version 1.")
    prompts = prompt_set.get("prompts")
    if not isinstance(prompts, list) or not prompts:
        raise ValueError("Evaluation prompt set must contain a non-empty prompts list.")

    seen_ids = set()
    for index, case in enumerate(prompts):
        if not isinstance(case, dict):
            raise ValueError(f"Prompt case {index} must be an object.")
        prompt_id = case.get("id")
        if not isinstance(prompt_id, str) or not prompt_id.strip() or prompt_id in seen_ids:
            raise ValueError(f"Prompt case {index} has a missing or duplicate id.")
        seen_ids.add(prompt_id)
        if not isinstance(case.get("language"), str) or not isinstance(case.get("category"), str):
            raise ValueError(f"Prompt case {prompt_id!r} needs language and category.")
        system_prompt = case.get("system_prompt")
        if system_prompt is not None and not isinstance(system_prompt, str):
            raise ValueError(f"Prompt case {prompt_id!r} has an invalid system_prompt.")
        messages = case.get("messages")
        if not isinstance(messages, list) or not messages:
            raise ValueError(f"Prompt case {prompt_id!r} needs non-empty messages.")
        if not isinstance(case.get("evaluation_criteria"), list):
            raise ValueError(f"Prompt case {prompt_id!r} needs separate evaluation criteria.")
        for message in messages:
            if (
                not isinstance(message, dict)
                or message.get("role") not in {"user", "assistant"}
                or not isinstance(message.get("content"), str)
            ):
                raise ValueError(f"Prompt case {prompt_id!r} has a malformed chat message.")
        if messages[-1]["role"] != "user":
            raise ValueError(f"Prompt case {prompt_id!r} must end with a user message.")
    seed = prompt_set.get("seed", SEED)
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("Prompt-set seed must be an integer.")
    return prompt_set


def make_evaluation_prompt(case):
    messages = list(case["messages"])
    if case.get("system_prompt") is not None:
        messages.insert(0, {"role": "system", "content": case["system_prompt"]})
    return format_chat_prompt(messages)


def _assign_validation_languages(records):
    prepared_records = []
    language_by_source_id = {}
    conversation_language_counts = Counter()
    excluded_reasons = Counter()
    for index, record in enumerate(records):
        source_id = f"stage_b2_validation_{index:08d}"
        normalized_record = dict(record)
        normalized_record["id"] = source_id
        prepared_records.append(normalized_record)
        assistant_labels = [
            classify_message_language(message["content"])[0]
            for message in record.get("messages", [])
            if isinstance(message, dict)
            and message.get("role") == "assistant"
            and isinstance(message.get("content"), str)
            and message["content"].strip()
        ]
        unique_labels = set(assistant_labels)
        if len(unique_labels) == 1 and next(iter(unique_labels)) in RELIABLE_LANGUAGE_LABELS:
            label = next(iter(unique_labels))
            language_by_source_id[source_id] = label
            conversation_language_counts[label] += 1
        elif not assistant_labels:
            excluded_reasons["no_nonempty_assistant_message"] += 1
        elif len(unique_labels) > 1:
            excluded_reasons["assistant_messages_have_multiple_languages"] += 1
        else:
            excluded_reasons[next(iter(unique_labels))] += 1
    return prepared_records, language_by_source_id, conversation_language_counts, excluded_reasons


def build_validation_loader(dataset, batch_size, pad_id, context_length):
    adapter = SFTBatchAdapter(pad_id=pad_id, context_length=context_length)

    def collate(examples):
        batch = adapter(examples)
        batch["source_ids"] = [str(example["source_id"]) for example in examples]
        return batch

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=0,
        collate_fn=collate,
    )


def get_evaluation_status(total_batches, requested_batches, batch_size, sequence_count, subset_ids):
    evaluated_batches = (
        total_batches
        if requested_batches == 0
        else min(requested_batches, total_batches)
    )
    is_full = evaluated_batches == total_batches
    evaluated_sequences = min(sequence_count, evaluated_batches * batch_size)
    subset_payload = json.dumps(subset_ids[:evaluated_sequences], separators=(",", ":"))
    return {
        "scope": "full" if is_full else "partial",
        "is_full_validation": is_full,
        "requested_batches": requested_batches or "all",
        "batches_evaluated": evaluated_batches,
        "batches_total": total_batches,
        "sequences_evaluated": evaluated_sequences,
        "sequences_total": sequence_count,
        "validation_subset_sha256": hashlib.sha256(
            subset_payload.encode("utf-8")
        ).hexdigest(),
        "same_validation_subset_for_all_checkpoints": True,
    }


def evaluate_sft_model_by_language(model, val_loader, device, eval_batches, language_by_source_id):
    if len(val_loader) == 0:
        raise ValueError("Validation loader is empty.")
    batches_to_evaluate = min(eval_batches, len(val_loader))
    global_nll = 0.0
    global_tokens = 0
    language_nll = Counter()
    language_tokens = Counter()
    language_sequences = defaultdict(set)
    was_training = model.training
    model.eval()
    try:
        with torch.inference_mode():
            for batch_index, batch in enumerate(val_loader):
                if batch_index >= batches_to_evaluate:
                    break
                input_ids = batch["input_ids"].to(device)
                labels = batch["labels"].to(device)
                attention_mask = batch["attention_mask"].to(device)
                logits = model(input_ids, attention_mask=attention_mask)
                token_losses = F.cross_entropy(
                    logits.reshape(-1, logits.shape[-1]),
                    labels.reshape(-1),
                    ignore_index=-100,
                    reduction="none",
                ).reshape(labels.shape)
                supervised = labels.ne(-100)
                global_nll += float(token_losses.sum().item())
                global_tokens += int(supervised.sum().item())
                for row_index, source_id in enumerate(batch["source_ids"]):
                    language = language_by_source_id.get(source_id)
                    if language is None:
                        continue
                    row_mask = supervised[row_index]
                    if not torch.any(row_mask):
                        continue
                    language_nll[language] += float(
                        token_losses[row_index][row_mask].sum().item()
                    )
                    language_tokens[language] += int(row_mask.sum().item())
                    language_sequences[language].add(source_id)
    finally:
        if was_training:
            model.train()
    if global_tokens == 0:
        raise ValueError("Validation subset contains no supervised assistant tokens.")

    per_language = {}
    for language in RELIABLE_LANGUAGE_LABELS:
        tokens = language_tokens[language]
        per_language[language] = {
            "loss": language_nll[language] / tokens if tokens else None,
            "supervised_tokens": tokens,
            "conversations_evaluated": len(language_sequences[language]),
        }
    return {
        "loss": global_nll / global_tokens,
        "supervised_tokens": global_tokens,
        "per_language_assistant_only": per_language,
    }


def _seed_generation(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _repetition_metrics(text):
    words = re.findall(r"\w+", text.casefold(), flags=re.UNICODE)
    repeated_word_count = len(words) - len(set(words))
    repeated_phrase_occurrences = 0
    phrase_windows = 0
    for size in range(2, min(5, len(words)) + 1):
        phrases = [
            tuple(words[index:index + size])
            for index in range(len(words) - size + 1)
        ]
        phrase_counts = Counter(phrases)
        repeated_phrase_occurrences += sum(
            count - 1 for count in phrase_counts.values() if count > 1
        )
        phrase_windows += len(phrases)
    return {
        "word_count": len(words),
        "distinct_word_count": len(set(words)),
        "repeated_word_count": repeated_word_count,
        "repeated_word_fraction": (
            repeated_word_count / len(words) if words else 0.0
        ),
        "repeated_phrase_occurrences": repeated_phrase_occurrences,
        "repeated_phrase_fraction": (
            repeated_phrase_occurrences / phrase_windows if phrase_windows else 0.0
        ),
    }


def _prompt_echo(text, user_prompt):
    normalized_text = " ".join(text.casefold().split())
    normalized_prompt = " ".join(user_prompt.casefold().split())
    return bool(
        len(normalized_prompt) >= 24
        and normalized_prompt in normalized_text
    )


def generate_sample(model, tokenizer, config, case, args):
    prompt = make_evaluation_prompt(case)
    input_ids = text_to_token_ids(prompt, tokenizer).to(DEVICE)
    available_tokens = int(config["context_length"]) - input_ids.shape[1]
    if available_tokens < 1:
        raise ValueError(
            f"Evaluation prompt {case['id']!r} leaves no room for generated tokens."
        )
    effective_max_tokens = min(args.max_new_tokens, available_tokens)
    eos_token_id = tokenizer.encode(
        "<|endoftext|>",
        allowed_special={"<|endoftext|>"},
    )[0]
    _seed_generation(args.seed)
    with torch.inference_mode():
        output_ids = generate(
            model=model,
            idx=input_ids,
            max_new_tokens=effective_max_tokens,
            context_size=int(config["context_length"]),
            temperature=args.temperature,
            top_k=args.top_k or None,
            eos_id=eos_token_id,
        )
    generated_ids = output_ids[0, input_ids.shape[1]:].detach().cpu().tolist()
    eos_position = (
        generated_ids.index(eos_token_id)
        if eos_token_id in generated_ids
        else None
    )
    if eos_position is not None and any(
        token != eos_token_id for token in generated_ids[eos_position:]
    ):
        raise RuntimeError(
            f"Generation for {case['id']!r} produced a non-EOS token after EOS."
        )
    response, utf8_complete = token_ids_to_text_complete(
        generated_ids,
        tokenizer,
        eos_id=eos_token_id,
    )
    response = response.split("\nuser:", 1)[0].strip()
    user_prompt = case["messages"][-1]["content"]
    generated_token_count = (
        eos_position + 1 if eos_position is not None else len(generated_ids)
    )
    content_token_count = eos_position if eos_position is not None else len(generated_ids)
    response_words = _repetition_metrics(response)["word_count"]
    return {
        "prompt_id": case["id"],
        "language": case["language"],
        "category": case["category"],
        "serialized_prompt": prompt,
        "response": response,
        "generated_token_count": generated_token_count,
        "content_token_count": content_token_count,
        "effective_max_new_tokens": effective_max_tokens,
        "stopping_reason": "eos" if eos_position is not None else "max_new_tokens",
        "premature_eos_candidate": (
            eos_position is not None
            and content_token_count < PREMATURE_EOS_MIN_CONTENT_TOKENS
        ),
        "utf8_complete": utf8_complete,
        "empty_response": not response,
        "response_length_characters": len(response),
        "response_length_words": response_words,
        "prompt_echo": _prompt_echo(response, user_prompt),
        "repetition_metrics": _repetition_metrics(response),
    }


def summarize_generations(responses):
    stop_counts = Counter(response["stopping_reason"] for response in responses)
    echo_count = sum(response["prompt_echo"] for response in responses)
    utf8_count = sum(response["utf8_complete"] for response in responses)
    repeated_word_fractions = [
        item["repetition_metrics"]["repeated_word_fraction"]
        for item in responses
    ]
    repeated_phrase_fractions = [
        item["repetition_metrics"]["repeated_phrase_fraction"]
        for item in responses
    ]
    word_lengths = [item["response_length_words"] for item in responses]
    character_lengths = [item["response_length_characters"] for item in responses]
    content_token_lengths = [item["content_token_count"] for item in responses]
    return {
        "prompts_evaluated": len(responses),
        "eos_stopped": stop_counts["eos"],
        "max_new_tokens_stopped": stop_counts["max_new_tokens"],
        "premature_eos_candidates": sum(
            item["premature_eos_candidate"] for item in responses
        ),
        "utf8_complete": utf8_count,
        "utf8_incomplete_or_repaired": len(responses) - utf8_count,
        "empty_responses": sum(item["empty_response"] for item in responses),
        "prompt_echo_count": echo_count,
        "prompt_echo_rate": echo_count / len(responses) if responses else 0.0,
        "mean_repeated_word_fraction": (
            sum(repeated_word_fractions) / len(responses) if responses else 0.0
        ),
        "mean_repeated_phrase_fraction": (
            sum(repeated_phrase_fractions) / len(responses) if responses else 0.0
        ),
        "response_length_words": {
            "mean": sum(word_lengths) / len(word_lengths) if word_lengths else 0.0,
            "minimum": min(word_lengths) if word_lengths else 0,
            "maximum": max(word_lengths) if word_lengths else 0,
        },
        "response_length_characters": {
            "mean": sum(character_lengths) / len(character_lengths) if character_lengths else 0.0,
            "minimum": min(character_lengths) if character_lengths else 0,
            "maximum": max(character_lengths) if character_lengths else 0,
        },
        "response_content_tokens": {
            "mean": (
                sum(content_token_lengths) / len(content_token_lengths)
                if content_token_lengths
                else 0.0
            ),
            "minimum": min(content_token_lengths) if content_token_lengths else 0,
            "maximum": max(content_token_lengths) if content_token_lengths else 0,
        },
        "generated_tokens_total": sum(item["generated_token_count"] for item in responses),
    }


def runtime_information(device):
    info = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "device": str(device),
    }
    if device.type == "cuda":
        properties = torch.cuda.get_device_properties(device)
        info.update(
            {
                "device_name": properties.name,
                "device_total_memory_bytes": properties.total_memory,
                "peak_allocated_memory_bytes": torch.cuda.max_memory_allocated(device),
            }
        )
    else:
        info["device_name"] = platform.processor() or "CPU"
    return info


def _ensure_new_results_directory(path):
    path = Path(path)
    if path.exists() and not path.is_dir():
        raise NotADirectoryError(f"Results path is not a directory: {path}")
    if path.exists() and any(path.iterdir()):
        raise FileExistsError(
            f"Refusing to overwrite existing evaluation results in {path}. "
            "Choose a new --results-dir."
        )


def _best_dimension(scores, lower_is_better):
    observed = {
        label: value
        for label, value in scores.items()
        if value is not None and math.isfinite(float(value))
    }
    if not observed:
        return {
            "best_checkpoint_candidates": [],
            "scores": scores,
            "direction": "lower" if lower_is_better else "higher",
        }
    best_value = (
        min(observed.values()) if lower_is_better else max(observed.values())
    )
    return {
        "best_checkpoint_candidates": [
            label
            for label, value in observed.items()
            if math.isclose(float(value), float(best_value), rel_tol=1e-9, abs_tol=1e-12)
        ],
        "best_value": best_value,
        "scores": scores,
        "direction": "lower" if lower_is_better else "higher",
    }


def compare_measured_dimensions(checkpoints):
    return {
        "overall_validation_loss": _best_dimension(
            {label: item["validation_loss"] for label, item in checkpoints.items()},
            lower_is_better=True,
        ),
        "nepali_devanagari_validation_loss": _best_dimension(
            {
                label: item["per_language_assistant_only"]["nepali_devanagari"]["loss"]
                for label, item in checkpoints.items()
            },
            lower_is_better=True,
        ),
        "english_validation_loss": _best_dimension(
            {
                label: item["per_language_assistant_only"]["english"]["loss"]
                for label, item in checkpoints.items()
            },
            lower_is_better=True,
        ),
        "prompt_echo_count": _best_dimension(
            {
                label: item["generation_summary"]["prompt_echo_count"]
                for label, item in checkpoints.items()
            },
            lower_is_better=True,
        ),
        "repeated_word_fraction": _best_dimension(
            {
                label: item["generation_summary"]["mean_repeated_word_fraction"]
                for label, item in checkpoints.items()
            },
            lower_is_better=True,
        ),
        "repeated_phrase_fraction": _best_dimension(
            {
                label: item["generation_summary"]["mean_repeated_phrase_fraction"]
                for label, item in checkpoints.items()
            },
            lower_is_better=True,
        ),
        "empty_responses": _best_dimension(
            {
                label: item["generation_summary"]["empty_responses"]
                for label, item in checkpoints.items()
            },
            lower_is_better=True,
        ),
        "premature_eos_candidates": _best_dimension(
            {
                label: item["generation_summary"]["premature_eos_candidates"]
                for label, item in checkpoints.items()
            },
            lower_is_better=True,
        ),
        "utf8_complete_responses": _best_dimension(
            {
                label: item["generation_summary"]["utf8_complete"]
                for label, item in checkpoints.items()
            },
            lower_is_better=False,
        ),
        "maximum_token_stops": {
            "scores": {
                label: item["generation_summary"]["max_new_tokens_stopped"]
                for label, item in checkpoints.items()
            },
            "ranking": (
                "not ranked; maximum-token stop counts describe the stopping "
                "behavior and are not by themselves a quality measure"
            ),
        },
        "eos_stops": {
            "scores": {
                label: item["generation_summary"]["eos_stopped"]
                for label, item in checkpoints.items()
            },
            "ranking": "not ranked; EOS frequency alone is not a quality measure",
        },
        "response_length_words": {
            label: item["generation_summary"]["response_length_words"]
            for label, item in checkpoints.items()
        },
    }


def _markdown_summary(metrics, generation_examples):
    status = metrics["evaluation_status"]
    title = "Full validation evaluation" if status["is_full_validation"] else "Partial validation smoke evaluation"
    lines = [
        f"# Stage C — {title}",
        "",
        f"- Scope: **{status['scope']}**",
        f"- Validation sequences: {status['sequences_evaluated']:,} / {status['sequences_total']:,}",
        f"- Batches: {status['batches_evaluated']:,} / {status['batches_total']:,}",
        f"- Validation subset SHA-256: `{status['validation_subset_sha256']}`",
        f"- Common validation subset used for every checkpoint: **{status['same_validation_subset_for_all_checkpoints']}**",
        f"- Validation supervised tokens evaluated: {metrics['validation']['supervised_tokens']:,}",
        "",
        "## Checkpoint results",
        "",
        "| Checkpoint | Assistant-only loss | Perplexity | Tokens | Nepali loss | English loss | EOS | Max-token | Premature-EOS candidates | Empty | Prompt echoes | Repeat words | Repeat phrases | Mean words | UTF-8 complete | Eval seconds |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for label, item in metrics["checkpoints"].items():
        loss_by_language = item["per_language_assistant_only"]
        generation = item["generation_summary"]
        nepali_loss = loss_by_language["nepali_devanagari"]["loss"]
        english_loss = loss_by_language["english"]["loss"]
        lines.append(
            "| {label} | {loss:.5f} | {ppl:.5f} | {tokens:,} | {nepali} | {english} | {eos} | {max_tokens} | {premature} | {empty} | {echoes} | {repeat_words:.4f} | {repeat_phrases:.4f} | {mean_words:.1f} | {utf8}/{total} | {runtime:.1f} |".format(
                label=label,
                loss=item["validation_loss"],
                ppl=item["perplexity"],
                tokens=item["supervised_tokens"],
                nepali=f"{nepali_loss:.5f}" if nepali_loss is not None else "n/a",
                english=f"{english_loss:.5f}" if english_loss is not None else "n/a",
                eos=generation["eos_stopped"],
                max_tokens=generation["max_new_tokens_stopped"],
                premature=generation["premature_eos_candidates"],
                empty=generation["empty_responses"],
                echoes=generation["prompt_echo_count"],
                repeat_words=generation["mean_repeated_word_fraction"],
                repeat_phrases=generation["mean_repeated_phrase_fraction"],
                mean_words=generation["response_length_words"]["mean"],
                utf8=generation["utf8_complete"],
                total=generation["prompts_evaluated"],
                runtime=item["runtime_seconds"],
            )
        )
    lines += [
        "",
        "Per-language losses use only conversations whose non-empty assistant messages all receive the same high-confidence `nepali_devanagari` or `english` heuristic label. Mixed, Romanized, uncertain, and language-inconsistent conversations are excluded from those per-language values, not from the overall validation loss.",
        "",
        "## Best checkpoint candidates by measured dimension",
        "",
        "These rankings describe only the measured metric; EOS frequency and response length are not ranked as inherently better, and no combined conversational-quality winner is inferred.",
        "",
    ]
    for metric, result in metrics["dimension_comparison"].items():
        if "best_checkpoint_candidates" not in result:
            lines.append(f"- **{metric}**: {result.get('ranking', 'descriptive only')}; counts: `{result.get('scores', result)}`.")
        elif result["best_checkpoint_candidates"]:
            lines.append(
                f"- **{metric}** ({result['direction']} is better): "
                f"{', '.join(result['best_checkpoint_candidates'])} "
                f"({result.get('best_value')})."
            )
        else:
            lines.append(f"- **{metric}**: unavailable for this evaluated subset.")
    lines += [
        "",
        "## Representative generated outputs",
        "",
        "Outputs are samples for manual inspection; evaluation criteria remain in the separate prompt-set file.",
        "",
    ]
    representative_ids = (
        "nepali_factual",
        "english_factual",
        "mixed_code_switching",
        "multi_turn_follow_up",
        "system_instruction_nepali",
    )
    for label, responses in generation_examples.items():
        by_prompt_id = {response["prompt_id"]: response for response in responses}
        lines += [f"### {label}", ""]
        for prompt_id in representative_ids:
            response = by_prompt_id.get(prompt_id)
            if response is None:
                continue
            excerpt = response["response"][:600].replace("\n", "\n> ")
            lines += [
                f"**{prompt_id}** ({response['language']}, {response['category']}; "
                f"{response['stopping_reason']}; UTF-8 complete: {response['utf8_complete']})",
                "",
                f"> {excerpt or '[empty response]'}",
                "",
            ]
    lines += [
        "## Checkpoint identities",
        "",
    ]
    for label, identity in metrics["checkpoint_identities"].items():
        lines.extend(
            [
                f"### {label}",
                "",
                f"- Path: `{identity['path']}`",
                f"- SHA-256: `{identity['sha256']}`",
                f"- Size: {identity['size_bytes']:,} bytes",
                f"- Global step: {identity['global_step']}",
                "",
            ]
        )
    lines += [
        "## Interpretation limits",
        "",
        "- Language labels, prompt-echo detection, and repetition rates are transparent heuristics, not semantic quality judgments.",
        "- A premature-EOS candidate is only an EOS stop after fewer than three content tokens; it is not a verified error.",
        "- Repetition fractions and response lengths are descriptive heuristics and do not establish fluency or factual accuracy.",
        "- Prompt criteria are stored separately in the versioned prompt-set file and are not mixed into generated responses.",
        "- A partial report compares the same leading validation batches for all checkpoints; it must not be interpreted as a full-validation result.",
        "- No claim of improved model quality is made by this automated report.",
        "",
    ]
    return "\n".join(lines)


def main(argv=None):
    args, selected_checkpoints = parse_args(argv)
    _ensure_new_results_directory(args.results_dir)
    for _, checkpoint_path in selected_checkpoints:
        if not checkpoint_path.is_file():
            raise FileNotFoundError(
                f"Checkpoint not found: {checkpoint_path}. "
                "Supply valid checkpoint files with --checkpoint LABEL=PATH or --checkpoints PATH ..."
            )
    if not args.validation_path.is_file():
        raise FileNotFoundError(f"Validation dataset not found: {args.validation_path}")
    prompt_set = load_prompt_set(args.prompts_path)
    args.seed = prompt_set["seed"] if args.seed is None else args.seed
    prompt_set_hash = sha256_file(args.prompts_path)
    validation_hash = sha256_file(args.validation_path)
    tokenizer = GPT2Tokenizer()
    eos_token_id = tokenizer.encode(
        "<|endoftext|>",
        allowed_special={"<|endoftext|>"},
    )[0]
    raw_validation_records = load_sft_jsonl(args.validation_path)
    (
        validation_records,
        language_by_source_id,
        reliable_language_conversations,
        excluded_language_reasons,
    ) = _assign_validation_languages(raw_validation_records)

    reference_config = None
    validation_dataset = None
    validation_loader = None
    evaluation_status = None
    per_checkpoint_metrics = {}
    generated_responses = {}
    checkpoint_identities = {}
    checkpoint_configs = {}
    start_time = time.perf_counter()
    runtime_started_at = datetime.now(timezone.utc).isoformat()

    for label, checkpoint_path in selected_checkpoints:
        print(f"Evaluating {label}: {checkpoint_path}")
        checkpoint = load_checkpoint(checkpoint_path)
        identity = identify_checkpoint(label, checkpoint_path, checkpoint)
        checkpoint_identities[label] = identity
        model, config = build_model(checkpoint)
        if reference_config is None:
            reference_config = dict(config)
            validation_dataset = SFTConversationDataset(
                validation_records,
                tokenizer=tokenizer,
                max_length=int(config["context_length"]),
            )
            validation_loader = build_validation_loader(
                validation_dataset,
                args.eval_batch_size,
                eos_token_id,
                int(config["context_length"]),
            )
            total_batches = len(validation_loader)
            sequence_ids = [
                str(example["source_id"])
                for example in validation_dataset.examples
            ]
            evaluation_status = get_evaluation_status(
                total_batches,
                args.eval_batches,
                args.eval_batch_size,
                len(validation_dataset),
                sequence_ids,
            )
        elif config != reference_config:
            raise ValueError(
                "Checkpoint model configs differ; fair comparison requires identical configurations."
            )

        per_checkpoint_start = time.perf_counter()
        validation_metrics = evaluate_sft_model_by_language(
            model,
            validation_loader,
            DEVICE,
            evaluation_status["batches_evaluated"],
            language_by_source_id,
        )
        if per_checkpoint_metrics:
            reference_tokens = next(iter(per_checkpoint_metrics.values()))[
                "supervised_tokens"
            ]
            if validation_metrics["supervised_tokens"] != reference_tokens:
                raise RuntimeError(
                    "Checkpoint validation loss used a different supervised-token subset."
                )
        perplexity = math.exp(validation_metrics["loss"])
        checkpoint_responses = [
            generate_sample(model, tokenizer, config, case, args)
            for case in prompt_set["prompts"]
        ]
        generation_summary = summarize_generations(checkpoint_responses)
        checkpoint_configs[label] = config
        per_checkpoint_metrics[label] = {
            "validation_loss": validation_metrics["loss"],
            "perplexity": perplexity,
            "supervised_tokens": validation_metrics["supervised_tokens"],
            "per_language_assistant_only": validation_metrics[
                "per_language_assistant_only"
            ],
            "generation_summary": generation_summary,
            "runtime_seconds": time.perf_counter() - per_checkpoint_start,
        }
        generated_responses[label] = checkpoint_responses
        del checkpoint
        del model
        if DEVICE.type == "cuda":
            torch.cuda.empty_cache()

    elapsed_seconds = time.perf_counter() - start_time
    runtime = runtime_information(DEVICE)
    runtime.update(
        {
            "started_at_utc": runtime_started_at,
            "elapsed_seconds": elapsed_seconds,
        }
    )
    validation_info = {
        "path": str(args.validation_path.resolve()),
        "sha256": validation_hash,
        "conversations_total": len(raw_validation_records),
        "sft_sequences_total": len(validation_dataset),
        "supervised_tokens": next(iter(per_checkpoint_metrics.values()))[
            "supervised_tokens"
        ],
        "reliable_language_conversations": dict(reliable_language_conversations),
        "excluded_language_conversations": dict(excluded_language_reasons),
    }
    metrics = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "evaluation_status": evaluation_status,
        "runtime": runtime,
        "validation": validation_info,
        "prompt_set": {
            "path": str(args.prompts_path.resolve()),
            "sha256": prompt_set_hash,
            "seed_from_file": prompt_set.get("seed", SEED),
            "prompt_count": len(prompt_set["prompts"]),
            "prompt_ids": [case["id"] for case in prompt_set["prompts"]],
            "criteria_file": str(args.prompts_path.resolve()),
        },
        "checkpoint_identities": checkpoint_identities,
        "checkpoints": per_checkpoint_metrics,
        "dimension_comparison": compare_measured_dimensions(per_checkpoint_metrics),
        "generation_settings": {
            "max_new_tokens": args.max_new_tokens,
            "temperature": args.temperature,
            "top_k": args.top_k or None,
            "seed": args.seed,
            "seed_policy": "Reset to the same seed before each prompt for every checkpoint.",
        },
        "language_label_method": (
            "Stage B1 conservative per-assistant-message script/lexical heuristic; "
            "per-language losses retain only conversations whose assistant messages "
            "all share one high-confidence Nepali-Devanagari or English label."
        ),
    }
    generation_report = {
        "evaluation_status": evaluation_status,
        "seed": args.seed,
        "checkpoint_identities": checkpoint_identities,
        "responses": generated_responses,
    }
    config_report = {
        "generated_at_utc": metrics["generated_at_utc"],
        "evaluation_status": evaluation_status,
        "checkpoints": checkpoint_identities,
        "checkpoint_configs": checkpoint_configs,
        "validation": validation_info,
        "prompt_set": metrics["prompt_set"],
        "generation_settings": metrics["generation_settings"],
        "evaluation_batch_size": args.eval_batch_size,
        "runtime": runtime,
    }

    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (results_dir / "generations.json").write_text(
        json.dumps(generation_report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (results_dir / "evaluation_config.json").write_text(
        json.dumps(config_report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (results_dir / "summary.md").write_text(
        _markdown_summary(metrics, generated_responses),
        encoding="utf-8",
    )

    labels = list(per_checkpoint_metrics)
    losses = [per_checkpoint_metrics[label]["validation_loss"] for label in labels]
    perplexities = [per_checkpoint_metrics[label]["perplexity"] for label in labels]
    figure, axes = plt.subplots(1, 2, figsize=(max(11, 2.5 * len(labels)), 4))
    axes[0].bar(labels, losses)
    axes[0].set_title(f"Assistant-only validation loss ({evaluation_status['scope']})")
    axes[0].set_ylabel("Cross-entropy")
    axes[1].bar(labels, perplexities)
    axes[1].set_title(f"Validation perplexity ({evaluation_status['scope']})")
    axes[1].set_ylabel("Perplexity")
    if len(labels) > 3:
        for axis in axes:
            axis.tick_params(axis="x", rotation=20)
    figure.tight_layout()
    figure.savefig(results_dir / "metrics.png", dpi=160)
    plt.close(figure)

    for label, item in per_checkpoint_metrics.items():
        print(
            f"{label}: loss={item['validation_loss']:.5f}, "
            f"tokens={item['supervised_tokens']:,}, "
            f"scope={evaluation_status['scope']}"
        )
    print(f"Saved evaluation reports to {results_dir}")
    return metrics


if __name__ == "__main__":
    main()
