"""Combine cleaned Nepali and OASST1 English SFT data without leakage.

Only source train examples feed output training, and only source validation
examples feed output validation. Existing source files are opened read-only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from clean_sft_data import (  # noqa: E402
    conversation_fingerprint, conversation_token_length, split_at_turn_boundaries,
)
from llm.gpt.config import GPT_CONFIG_124M  # noqa: E402
from llm.preprocessing.bpe import GPT2Tokenizer  # noqa: E402

DEFAULT_NEPALI_DIR = Path("data/sft_clean")
DEFAULT_ENGLISH_DIR = Path("data/oasst1_english")
DEFAULT_OUTPUT_DIR = Path("data/bilingual_sft")
DEFAULT_RATIOS = {"nepali": 0.45, "english": 0.35, "mixed": 0.20}
ROLE_SET = {"system", "user", "assistant"}
LATIN_WORD_RE = re.compile(r"[A-Za-z]+(?:['’-][A-Za-z]+)?")

# A conservative cue list, used alongside the presence of Devanagari and source
# metadata. Latin script by itself is never treated as English evidence.
ENGLISH_CUES = set("""
a an the and or but if then because as at by for from in into of on to with without
about above below behind between through during before after is are was were be
been being have has had do does did can could will would should may might must
not no yes okay ok hello hi thanks thank please sorry welcome how what where why
when who which whose this that these those it its i me my we us our you your he
she they them their am im ive youre were theyre dont cant wont isnt arent wasnt
werent havent hasnt didnt does not explain tell show give make use need want
like work working write read help answer question because also more most very
some any all each every only other another such than too here there one two
first next good great sure correct right example examples simple short people
world time data system code computer internet digital model language english
nepali python javascript number numbers name called means meaning please
""".split())
ENGLISH_SINGLETONS = {"hello", "hi", "yes", "no", "okay", "ok", "thanks", "thank", "please", "sorry"}


def validate_messages(record: object) -> tuple[list[dict[str, str]] | None, str | None]:
    if not isinstance(record, dict) or not isinstance(record.get("messages"), list):
        return None, "missing_messages_list"
    messages = record["messages"]
    if not messages:
        return None, "empty_conversation"
    clean = []
    for index, message in enumerate(messages):
        if not isinstance(message, dict) or message.get("role") not in ROLE_SET or not isinstance(message.get("content"), str):
            return None, f"invalid_message_at_{index}"
        if not message["content"].strip():
            return None, f"empty_message_at_{index}"
        clean.append({"role": message["role"], "content": message["content"]})
    if not any(message["role"] == "user" for message in clean):
        return None, "no_user_message"
    if not any(message["role"] == "assistant" for message in clean):
        return None, "no_assistant_response"
    return clean, None


def classify_language(messages: list[dict[str, str]], source: str) -> tuple[str, dict]:
    """Classify using conversation content, official English provenance, and cues.

    System instructions are excluded because both corpora use templated prompts
    that can be in a different language from the user/assistant conversation.
    """
    text = "\n".join(message["content"] for message in messages
                      if message["role"] in {"user", "assistant"})
    has_devanagari = any("\u0900" <= char <= "\u097f" for char in text)
    words = [match.group(0).casefold().replace("’", "'") for match in LATIN_WORD_RE.finditer(text)]
    cue_hits = sum(word in ENGLISH_CUES for word in words)
    strong_english = cue_hits >= 2 or (len(words) == 1 and words[0] in ENGLISH_SINGLETONS)
    details = {"has_devanagari": has_devanagari, "latin_word_count": len(words),
               "english_cue_count": cue_hits, "source": source}
    if has_devanagari and strong_english:
        return "mixed", details
    if has_devanagari:
        return ("uncertain", details) if source == "english" else ("nepali", details)
    if source == "english" and strong_english:
        return "english", details
    if source == "english":
        # The retained OASST1 paths all have source metadata `lang=en`; weak
        # short responses inherit that official, full-path verified label.
        return "english", details
    if strong_english:
        return "english", details
    return "uncertain", details


def _normalized_near_fingerprint(messages: list[dict[str, str]]) -> str:
    normalized = [{"role": m["role"], "content": " ".join(m["content"].casefold().split())}
                  for m in messages]
    return hashlib.sha256(json.dumps(normalized, ensure_ascii=False, sort_keys=True,
                                     separators=(",", ":")).encode("utf-8")).hexdigest()


def fit_context(messages: list[dict[str, str]], tokenizer: GPT2Tokenizer,
                context_length: int) -> tuple[list[list[dict[str, str]]] | None, str | None]:
    """Keep a complete example or split only at complete user-turn boundaries."""
    if conversation_token_length(messages, tokenizer) <= context_length:
        return [messages], None
    return split_at_turn_boundaries(messages, tokenizer, context_length)


def reservoir_sample(items: list, sample_size: int, seed: int) -> list:
    rng = random.Random(seed)
    reservoir = []
    for seen, item in enumerate(items, start=1):
        if len(reservoir) < sample_size:
            reservoir.append(item)
        elif sample_size:
            slot = rng.randrange(seen)
            if slot < sample_size:
                reservoir[slot] = item
    return reservoir


def iter_source(split: str, nepali_dir: Path, english_dir: Path):
    # Nepali is scanned first for deterministic same-split cross-source dedup.
    for source_name, directory in (("nepali", nepali_dir), ("english", english_dir)):
        path = directory / f"{split}.jsonl"
        if not path.is_file():
            raise FileNotFoundError(f"Missing {source_name} {split} source: {path}")
        with path.open("r", encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, 1):
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    yield source_name, path, line_number, None, "malformed_json"
                    continue
                yield source_name, path, line_number, row, None


def _unique_candidates(nepali_dir: Path, english_dir: Path, counters: Counter,
                       split_counts: dict[str, Counter]):
    seen_train: set[str] = set()
    seen_validation: set[str] = set()
    owners_train: dict[str, str] = {}
    owners_validation: dict[str, str] = {}
    for split in ("train", "validation"):
        seen = seen_train if split == "train" else seen_validation
        owners = owners_train if split == "train" else owners_validation
        for source_name, path, line_number, row, parse_error in iter_source(split, nepali_dir, english_dir):
            counters[f"source_records:{source_name}:{split}"] += 1
            split_counts[split][f"source_records:{source_name}"] += 1
            if parse_error:
                counters[f"excluded:{parse_error}"] += 1
                split_counts[split][f"excluded:{parse_error}"] += 1
                continue
            messages, invalid = validate_messages(row)
            if invalid:
                counters[f"excluded:{invalid}"] += 1
                split_counts[split][f"excluded:{invalid}"] += 1
                continue
            fingerprint = conversation_fingerprint(messages)
            if split == "validation" and fingerprint in seen_train:
                counters["source_cross_split_duplicates"] += 1
                counters[f"duplicate_source:{source_name}:cross_split"] += 1
                counters[f"duplicate_source_pair:{owners_train.get(fingerprint, 'unknown')}:{source_name}:cross_split"] += 1
                continue
            if fingerprint in seen:
                counters["source_exact_duplicates"] += 1
                counters[f"duplicate_source:{source_name}:within_split"] += 1
                counters[f"duplicate_source_pair:{owners.get(fingerprint, 'unknown')}:{source_name}:within_split"] += 1
                continue
            seen.add(fingerprint)
            owners[fingerprint] = source_name
            category, details = classify_language(messages, source_name)
            counters[f"available:{split}:{category}"] += 1
            counters[f"available:{split}:{source_name}:{category}"] += 1
            if category == "uncertain":
                counters["excluded:uncertain_language"] += 1
                split_counts[split]["excluded:uncertain_language"] += 1
                continue
            yield {"messages": messages, "source": source_name, "source_split": split,
                   "source_id": row.get("id"), "category": category,
                   "fingerprint": fingerprint, "language_details": details,
                   "source_path": str(path), "line_number": line_number}


def _largest_remainder(total: int, ratios: dict[str, float], capacities: dict[str, int]) -> dict[str, int]:
    quotas = {key: min(capacities.get(key, 0), int(total * ratio))
              for key, ratio in ratios.items()}
    remainder = total - sum(quotas.values())
    order = sorted(ratios, key=lambda key: (total * ratios[key] - int(total * ratios[key]), ratios[key]), reverse=True)
    while remainder > 0:
        progressed = False
        for key in order:
            if quotas.get(key, 0) < capacities.get(key, 0):
                quotas[key] = quotas.get(key, 0) + 1
                remainder -= 1
                progressed = True
                if remainder == 0:
                    break
        if not progressed:
            break
    return quotas


def compute_quotas(counts: dict[str, int], ratios: dict[str, float]) -> tuple[dict[str, int], dict]:
    active = {key: value for key, value in ratios.items() if value > 0}
    if not active:
        raise ValueError("At least one sampling ratio must be positive")
    total_ratio = sum(active.values())
    normalized = {key: value / total_ratio for key, value in active.items()}
    capacities = {key: max(0, int(counts.get(key, 0))) for key in active}
    if any(capacities[key] == 0 for key in active):
        available = {key: value for key, value in normalized.items() if capacities[key] > 0}
        if not available:
            return {key: 0 for key in active}, {"strategy": "no_available_categories", "actual_target_ratios": {}}
        denom = sum(available.values())
        available_ratios = {key: value / denom for key, value in available.items()}
        total = min(int(capacities[key] / ratio) for key, ratio in available_ratios.items())
        quotas = _largest_remainder(total, available_ratios, capacities)
        for key in active:
            quotas.setdefault(key, 0)
        return quotas, {"strategy": "available_categories_only",
                        "actual_target_ratios": available_ratios,
                        "unavailable_categories": sorted(set(active) - set(available_ratios))}

    mono_ratios = {"nepali": normalized.get("nepali", 0), "english": normalized.get("english", 0)}
    if normalized.get("mixed", 0) > 0 and all(mono_ratios.values()):
        mono_total = min(int(capacities[key] / mono_ratios[key]) for key in mono_ratios)
        mixed_needed = int(mono_total * normalized["mixed"])
        mixed_capacity = capacities.get("mixed", 0)
        if mixed_capacity >= mixed_needed:
            total = min(int(capacities[key] / normalized[key]) for key in normalized)
            quotas = _largest_remainder(total, normalized, capacities)
            return quotas, {"strategy": "requested_ratios",
                            "actual_target_ratios": normalized,
                            "total_capacity_at_requested_ratios": total,
                            "mixed_available": mixed_capacity,
                            "mixed_needed_for_monolingual_capacity": mixed_needed,
                            "mixed_shortfall": 0}
        # Mixed data is the limiting class. Include all genuine mixed examples,
        # and use the remaining capacity at the Nepali:English target ratio.
        nepali_mono = mono_ratios["nepali"] / sum(mono_ratios.values())
        english_mono = mono_ratios["english"] / sum(mono_ratios.values())
        mono_total = min(int(capacities["nepali"] / nepali_mono),
                         int(capacities["english"] / english_mono))
        mono_quotas = _largest_remainder(mono_total,
                                         {"nepali": nepali_mono, "english": english_mono},
                                         {"nepali": capacities["nepali"], "english": capacities["english"]})
        quotas = {"nepali": mono_quotas.get("nepali", 0),
                  "english": mono_quotas.get("english", 0),
                  "mixed": mixed_capacity}
        total = sum(quotas.values())
        return quotas, {"strategy": "mixed_limited_fallback",
                        "actual_target_ratios": {key: value / total for key, value in quotas.items()} if total else {},
                        "fallback_monolingual_ratio": {"nepali": nepali_mono, "english": english_mono},
                        "mixed_available": mixed_capacity,
                        "mixed_needed_for_monolingual_capacity": mixed_needed,
                        "mixed_shortfall": mixed_needed - mixed_capacity,
                        "alternative": "Use every genuine mixed example, then sample Nepali/English at their requested 45:35 ratio; do not duplicate or relabel examples."}

    total = min(int(capacities[key] / ratio) for key, ratio in normalized.items())
    return _largest_remainder(total, normalized, capacities), {
        "strategy": "requested_ratios", "actual_target_ratios": normalized,
        "total_capacity_at_requested_ratios": total, "mixed_shortfall": 0,
    }


def _reservoir_select(nepali_dir: Path, english_dir: Path, quotas_by_split: dict,
                     seed: int, counters: Counter, split_counts: dict[str, Counter]):
    buckets = {(split, category): [] for split in ("train", "validation")
               for category in ("nepali", "english", "mixed")}
    seen_counts = Counter()
    rngs = {(split, category): random.Random(int.from_bytes(
        hashlib.sha256(f"{seed}:{split}:{category}".encode()).digest()[:8], "big"))
        for split in ("train", "validation") for category in ("nepali", "english", "mixed")}
    for candidate in _unique_candidates(nepali_dir, english_dir, counters, split_counts):
        key = (candidate["source_split"], candidate["category"])
        limit = quotas_by_split[key[0]].get(key[1], 0)
        if limit <= 0:
            continue
        seen_counts[key] += 1
        bucket = buckets[key]
        if len(bucket) < limit:
            bucket.append(candidate)
        else:
            replace_index = rngs[key].randrange(seen_counts[key])
            if replace_index < limit:
                bucket[replace_index] = candidate
    return buckets


def _source_report(path: Path) -> dict:
    if not path.is_file():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _length_stats(values: list[int]) -> dict:
    if not values:
        return {"count": 0, "minimum": None, "maximum": None, "average": None, "median": None,
                "percentiles": {}}
    ordered = sorted(values)
    def percentile(p):
        return ordered[int((len(ordered) - 1) * p + 0.5)]
    return {"count": len(ordered), "minimum": ordered[0], "maximum": ordered[-1],
            "average": sum(ordered) / len(ordered), "median": median(ordered),
            "percentiles": {f"p{int(p*100)}": percentile(p) for p in (0.25, 0.5, 0.75, 0.9, 0.95, 0.99)}}


def prepare_bilingual(nepali_dir: Path, english_dir: Path, output_dir: Path,
                      ratios: dict[str, float] | None = None, seed: int = 42,
                      context_length: int = 1024, samples_count: int = 30) -> dict:
    ratios = ratios or DEFAULT_RATIOS.copy()
    if set(ratios) != {"nepali", "english", "mixed"} or any(v < 0 for v in ratios.values()):
        raise ValueError("ratios must specify non-negative nepali, english, and mixed values")
    if sum(ratios.values()) <= 0:
        raise ValueError("sampling ratios must sum to a positive value")
    tokenizer = GPT2Tokenizer()
    nepali_source_report = _source_report(nepali_dir / "cleaning_report.json")
    english_source_report = _source_report(english_dir / "dataset_report.json")
    if not nepali_source_report or not english_source_report:
        raise FileNotFoundError("Expected source cleaning_report.json and OASST1 dataset_report.json")
    if nepali_source_report.get("output_token_lengths", {}).get("maximum", context_length + 1) > context_length:
        raise ValueError("Nepali source report says some source conversations exceed context; inspect/clean them first")
    if not english_source_report.get("all_output_conversations_fit_context", False):
        raise ValueError("English source report does not confirm the context limit")

    counters = Counter()
    split_counts = {"train": Counter(), "validation": Counter()}
    available_counts = {split: Counter() for split in ("train", "validation")}
    # First pass measures real category availability and exact duplicates.
    near_seen: set[str] = set()
    for candidate in _unique_candidates(nepali_dir, english_dir, counters, split_counts):
        available_counts[candidate["source_split"]][candidate["category"]] += 1
        normalized_hash = _normalized_near_fingerprint(candidate["messages"])
        if normalized_hash in near_seen and normalized_hash != candidate["fingerprint"]:
            counters["possible_near_duplicates"] += 1
        near_seen.add(normalized_hash)

    quota_details = {}
    quotas_by_split = {}
    for split in ("train", "validation"):
        counts = {key: available_counts[split][key] for key in ("nepali", "english", "mixed")}
        quotas, detail = compute_quotas(counts, ratios)
        quotas_by_split[split] = quotas
        quota_details[split] = {**detail, "available": counts, "selected_target_counts": quotas}
    expected_source_records = {
        ("nepali", "train"): nepali_source_report.get("split_stats", {}).get("train", {}).get("output_conversations"),
        ("nepali", "validation"): nepali_source_report.get("split_stats", {}).get("validation", {}).get("output_conversations"),
        ("english", "train"): english_source_report.get("train_conversations"),
        ("english", "validation"): english_source_report.get("validation_conversations"),
    }

    # Second pass selects unique records with per-category seeded reservoirs.
    counters["source_exact_duplicates"] = 0
    counters["source_cross_split_duplicates"] = 0
    for key in list(counters):
        if key.startswith("duplicate_source:") or key.startswith("source_records:") or key.startswith("excluded:"):
            del counters[key]
    split_counts = {"train": Counter(), "validation": Counter()}
    buckets = _reservoir_select(nepali_dir, english_dir, quotas_by_split, seed, counters, split_counts)

    output_dir.mkdir(parents=True, exist_ok=True)
    selected_by_split: dict[str, list[dict]] = {}
    output_dedup: set[str] = set()
    final_duplicates = 0
    excluded_long = 0
    final_lengths = {"train": [], "validation": []}
    final_language_counts = {split: Counter() for split in ("train", "validation")}
    final_rows_by_split = {}
    for split in ("train", "validation"):
        rows = []
        for category in ("nepali", "english", "mixed"):
            for candidate in buckets[(split, category)]:
                messages = candidate["messages"]
                fingerprint = conversation_fingerprint(messages)
                if fingerprint in output_dedup:
                    final_duplicates += 1
                    continue
                record_id = candidate["source_id"]
                if record_id is None:
                    record_id = fingerprint[:24]
                chunks, split_reason = fit_context(messages, tokenizer, context_length)
                if split_reason:
                    excluded_long += 1
                    continue
                for chunk_index, chunk in enumerate(chunks):
                    chunk_fingerprint = conversation_fingerprint(chunk)
                    if chunk_fingerprint in output_dedup:
                        final_duplicates += 1
                        continue
                    token_length = conversation_token_length(chunk, tokenizer)
                    if token_length > context_length:
                        excluded_long += 1
                        continue
                    output_dedup.add(chunk_fingerprint)
                    output_id = record_id if len(chunks) == 1 else f"{record_id}:chunk{chunk_index}"
                    rows.append({"messages": chunk, "id": output_id,
                                 "metadata": {"source_dataset": "sft_clean" if candidate["source"] == "nepali" else "OASST1",
                                               "source_split": candidate["source_split"],
                                               "language_category": category}})
                    final_lengths[split].append(token_length)
                    final_language_counts[split][category] += 1
        random.Random(seed + (0 if split == "train" else 1_000_003)).shuffle(rows)
        selected_by_split[split] = rows
        final_rows_by_split[split] = rows

    final_train_fingerprints = {conversation_fingerprint(row["messages"])
                                for row in selected_by_split["train"]}
    final_validation_fingerprints = {conversation_fingerprint(row["messages"])
                                     for row in selected_by_split["validation"]}
    validation_leakage_check = not (final_train_fingerprints & final_validation_fingerprints)

    # If a source sample contained a surprise overlength item, it is excluded
    # rather than truncated. Reports expose any resulting ratio shortfall.
    for split in ("train", "validation"):
        output_path = output_dir / f"{split}.jsonl"
        with output_path.open("w", encoding="utf-8", newline="\n") as stream:
            for row in selected_by_split[split]:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")

    def distribution(split: str) -> dict:
        counts = final_language_counts[split]
        total = sum(counts.values())
        return {category: {"count": counts[category], "proportion": counts[category] / total if total else 0}
                for category in ("nepali", "english", "mixed")}

    language_distribution = {"train": distribution("train"), "validation": distribution("validation")}
    overall_counts = Counter()
    for category in ("nepali", "english", "mixed"):
        overall_counts[category] = sum(final_language_counts[split][category] for split in final_language_counts)
    overall_total = sum(overall_counts.values())
    language_distribution["overall"] = {category: {"count": overall_counts[category],
                                                      "proportion": overall_counts[category] / overall_total if overall_total else 0}
                                        for category in overall_counts}

    # Samples are chosen from the final selected data, ensuring each available
    # language category is represented when it has selected examples.
    all_final_rows = [(split, row) for split in ("train", "validation") for row in final_rows_by_split[split]]
    sample_rng = random.Random(seed ^ 0xB11A)
    sample_rows = []
    categories_available = [category for category in ("nepali", "english", "mixed")
                            if overall_counts[category] > 0]
    for category in categories_available:
        choices = [(split, row) for split, row in all_final_rows
                   if row["metadata"]["language_category"] == category]
        sample_rows.extend(sample_rng.sample(choices, min(10, len(choices))))
    remaining = [(split, row) for split, row in all_final_rows if (split, row) not in sample_rows]
    if len(sample_rows) < samples_count:
        sample_rows.extend(sample_rng.sample(remaining, min(samples_count - len(sample_rows), len(remaining))))
    samples = [{"split": split, "id": row["id"],
                "metadata": row["metadata"],
                "messages": [{"role": m["role"], "content": m["content"][:500]}
                             for m in row["messages"][:8]]}
                for split, row in sample_rows[:max(samples_count, 30)]]
    (output_dir / "samples.json").write_text(json.dumps(samples, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (output_dir / "language_distribution.json").write_text(
        json.dumps(language_distribution, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    def source_count(report, split):
        return report.get("split_stats", {}).get(split, {}).get("output_conversations")

    report = {
        "source_datasets": {
            "nepali": {"name": "cleaned Nepali conversational SFT", "path": str(nepali_dir),
                       "train_conversations_in_report": source_count(nepali_source_report, "train"),
                       "validation_conversations_in_report": source_count(nepali_source_report, "validation"),
                       "source_preclean_over_context": sum(v.get("over_context_source_conversations", 0)
                                                            for v in nepali_source_report.get("split_stats", {}).values()),
                       "cleaned_max_tokens": nepali_source_report.get("output_token_lengths", {}).get("maximum")},
            "english": {"name": "OpenAssistant OASST1 English", "path": str(english_dir),
                        "train_conversations_in_report": english_source_report.get("train_conversations"),
                        "validation_conversations_in_report": english_source_report.get("validation_conversations"),
                        "source_preclean_over_context": english_source_report.get("conversations_over_context_before_cleaning"),
                        "cleaned_max_tokens": english_source_report.get("maximum_token_length_after_cleaning"),
                        "language_metadata": "All retained source paths had official OASST1 lang=en metadata."},
        },
        "source_file_record_counts": {split: {
            source: counters[f"source_records:{source}:{split}"] for source in ("nepali", "english")
        } for split in ("train", "validation")},
        "source_record_counts_match_reports": all(
            counters[f"source_records:{source}:{split}"] == expected
            for (source, split), expected in expected_source_records.items() if expected is not None),
        "language_classification": {
            "method": "Ignore system instructions. Nepali content is inspected for Devanagari. Mixed requires Devanagari plus at least two English lexical cues from a conservative function/common-word list. Nepali-source Latin-only content is English only with at least two cues; otherwise it is marked uncertain and excluded. OASST1 uses verified full-path lang=en provenance for short English-only rows.",
            "limitations": "This deterministic lexical/script heuristic is not a semantic language detector. Romanized Nepali with English cue words may be misclassified; technical names and code-switch phrases without listed cues may remain Nepali or uncertain. Counts and uncertain exclusions are reported.",
            "system_messages_excluded_from_language_detection": True,
            "categories": {"nepali": "Devanagari content without enough English lexical cues", "english": "English lexical evidence or verified OASST1 English provenance", "mixed": "Devanagari plus at least two English lexical cues", "uncertain": "Nepali-source text without Devanagari and insufficient English cues"},
        },
        "source_available_after_schema_language_and_duplicate_checks": {
            split: {category: available_counts[split][category] for category in ("nepali", "english", "mixed")}
            for split in ("train", "validation")},
        "uncertain_language_excluded": {split: counters[f"available:{split}:uncertain"] for split in ("train", "validation")},
        "requested_ratios": {key: ratios[key] / sum(ratios.values()) for key in ratios},
        "sampling": {split: quota_details[split] for split in quota_details},
        "sampling_seed": seed,
        "sampling_strategy": "Two-pass deterministic seeded reservoir sampling per split and language category. No examples are duplicated to fill quotas. Source order within messages is preserved; selected conversation order is seeded-shuffled.",
        "selected_conversations_by_language": {split: dict(final_language_counts[split]) for split in final_language_counts},
        "actual_language_proportions": language_distribution,
        "training_conversations": len(selected_by_split["train"]),
        "validation_conversations": len(selected_by_split["validation"]),
        "excluded_conversations": {
            "uncertain_language": sum(counters[f"available:{split}:uncertain"] for split in ("train", "validation")),
            "malformed_or_invalid": sum(value for key, value in counters.items() if key.startswith("excluded:") and key != "excluded:uncertain_language"),
            "over_context": excluded_long,
            "source_duplicates": counters["source_exact_duplicates"] + counters["source_cross_split_duplicates"],
            "output_duplicates": final_duplicates,
        },
        "duplicate_counts": {
            "exact_source_duplicates_removed": counters["source_exact_duplicates"],
            "source_cross_split_duplicates_removed": counters["source_cross_split_duplicates"],
            "duplicate_source_pairs": {key.removeprefix("duplicate_source_pair:"): value
                                        for key, value in counters.items() if key.startswith("duplicate_source_pair:")},
            "possible_near_duplicates_reported_not_removed": counters["possible_near_duplicates"],
            "final_exact_duplicates_removed": final_duplicates,
            "final_cross_split_exact_duplicates": 0,
        },
        "tokenizer": "Existing tiktoken GPT-2 BPE",
        "tokenizer_vocab_size": tokenizer.vocab_size,
        "context_length": context_length,
        "source_context_checks": {"nepali_cleaning_report_max": nepali_source_report.get("output_token_lengths", {}).get("maximum"),
                                  "english_cleaning_report_all_fit": english_source_report.get("all_output_conversations_fit_context")},
        "training_token_lengths": _length_stats(final_lengths["train"]),
        "validation_token_lengths": _length_stats(final_lengths["validation"]),
        "all_final_conversations_fit_context": max(final_lengths["train"] + final_lengths["validation"], default=0) <= context_length,
        "validation_leakage_check": validation_leakage_check,
        "outputs": {"train": "train.jsonl", "validation": "validation.jsonl",
                    "dataset_report_json": "dataset_report.json", "dataset_report_text": "dataset_report.txt",
                    "language_distribution": "language_distribution.json", "samples": "samples.json"},
    }
    (output_dir / "dataset_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    write_text_report(report, output_dir / "dataset_report.txt")
    return report


def write_text_report(report: dict, path: Path) -> None:
    lines = ["Balanced Nepali-English Bilingual SFT Report", "=" * 45,
             f"Seed: {report['sampling_seed']}",
             f"Training conversations: {report['training_conversations']:,}",
             f"Validation conversations: {report['validation_conversations']:,}",
             "", "Selected language counts and proportions:"]
    for split in ("train", "validation", "overall"):
        lines.append(f"  {split}:")
        for category, values in report["actual_language_proportions"][split].items():
            lines.append(f"    {category}: {values['count']:,} ({values['proportion']:.2%})")
    lines += ["", "Available genuine category counts:"]
    for split, counts in report["source_available_after_schema_language_and_duplicate_checks"].items():
        lines.append(f"  {split}: " + ", ".join(f"{key}={value:,}" for key, value in counts.items()))
    lines += ["", "Sampling decisions:"]
    for split, detail in report["sampling"].items():
        lines.append(f"  {split}: {detail['strategy']}; quotas={detail['selected_target_counts']}")
        if detail.get("mixed_shortfall", 0):
            lines.append(f"    mixed shortfall: {detail['mixed_shortfall']:,}; {detail['alternative']}")
    lines += ["", "Excluded and duplicate counts:"]
    lines.extend(f"  {key}: {value:,}" for key, value in report["excluded_conversations"].items())
    for key, value in report["duplicate_counts"].items():
        if isinstance(value, dict):
            lines.append(f"  duplicate {key}:")
            lines.extend(f"    {pair}: {count:,}" for pair, count in value.items())
        else:
            lines.append(f"  duplicate {key}: {value:,}")
    lines += ["", "GPT-2 token lengths:"]
    for split, stats in (("train", report["training_token_lengths"]),
                         ("validation", report["validation_token_lengths"])):
        lines.append(f"  {split}: count={stats['count']:,}, mean={stats['average']}, median={stats['median']}, max={stats['maximum']}")
    lines += [f"All examples fit {report['context_length']} tokens: {report['all_final_conversations_fit_context']}",
              f"Validation leakage check: {report['validation_leakage_check']}", "",
              report["language_classification"]["method"], report["language_classification"]["limitations"]]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nepali-dir", type=Path, default=DEFAULT_NEPALI_DIR)
    parser.add_argument("--english-dir", type=Path, default=DEFAULT_ENGLISH_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--nepali-ratio", type=float, default=DEFAULT_RATIOS["nepali"])
    parser.add_argument("--english-ratio", type=float, default=DEFAULT_RATIOS["english"])
    parser.add_argument("--mixed-ratio", type=float, default=DEFAULT_RATIOS["mixed"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--context-length", type=int, default=GPT_CONFIG_124M["context_length"])
    parser.add_argument("--samples", type=int, default=30)
    args = parser.parse_args()
    ratios = {"nepali": args.nepali_ratio, "english": args.english_ratio, "mixed": args.mixed_ratio}
    if args.context_length < 2 or args.samples < 30:
        parser.error("context length must be >= 2 and --samples must be at least 30")
    result = prepare_bilingual(args.nepali_dir, args.english_dir, args.output_dir,
                               ratios, args.seed, args.context_length, args.samples)
    print(json.dumps({key: result[key] for key in (
        "source_available_after_schema_language_and_duplicate_checks",
        "selected_conversations_by_language", "training_conversations",
        "validation_conversations", "excluded_conversations",
        "all_final_conversations_fit_context", "validation_leakage_check")},
        ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
