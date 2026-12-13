"""Generate report-only language, structure, duplication, and quality diagnostics."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from llm.preprocessing.bpe import GPT2Tokenizer  # noqa: E402


LANGUAGE_LABELS = (
    "nepali_devanagari",
    "english",
    "nepali_english_mixed",
    "romanized_nepali",
    "uncertain",
)
ROLES = {"system", "user", "assistant"}
SHORT_RESPONSE_TOKEN_LIMIT = 2
LONG_RESPONSE_TOKEN_LIMIT = 512
REPEATED_RESPONSE_REVIEW_THRESHOLD = 3
GENERIC_RESPONSE_THRESHOLD = 5
MAX_SIMHASH_PAIR_CHECKS = 2_000_000
MAX_SIMHASH_BUCKET_SIZE = 100
SIMHASH_DISTANCE_THRESHOLD = 4
EXAMPLE_LIMIT = 5

DEVANAGARI_RE = re.compile(r"[\u0900-\u097f]")
LATIN_WORD_RE = re.compile(r"[a-z]+(?:['’-][a-z]+)?", re.IGNORECASE)
WORD_RE = re.compile(r"[^\W_]+", re.UNICODE)
STANDALONE_NAN_RE = re.compile(r"(?<!\w)nan(?!\w)", re.IGNORECASE)

ENGLISH_CUES = {
    "a", "an", "the", "and", "or", "but", "if", "then", "because", "as", "at",
    "by", "for", "from", "in", "into", "of", "on", "to", "with", "without",
    "about", "before", "after", "is", "are", "was", "were", "be", "been",
    "being", "have", "has", "had", "do", "does", "did", "can", "could", "will",
    "would", "should", "may", "might", "must", "not", "no", "yes", "okay",
    "ok", "hello", "hi", "thanks", "thank", "please", "sorry", "welcome",
    "how", "what", "where", "why", "when", "who", "which", "this", "that",
    "these", "those", "it", "its", "i", "me", "my", "we", "us", "our", "you",
    "your", "he", "she", "they", "them", "their", "am", "explain", "tell",
    "show", "give", "make", "use", "need", "want", "like", "work", "help",
    "answer", "question", "also", "more", "most", "some", "any", "all", "each",
    "every", "only", "other", "another", "such", "than", "too", "here", "there",
    "one", "two", "first", "next", "good", "great", "sure", "correct", "right",
    "example", "examples", "people", "world", "time", "name", "called", "means",
    "meaning",
}
ROMANIZED_NEPALI_CUES = {
    "timilai", "timi", "tapai", "tapailai", "kasto", "cha", "chha", "xha",
    "chhu", "chu", "ho", "huncha", "hunuhuncha", "bhayo", "mero", "hajur",
    "kina", "kaha", "kasari", "garne", "garnu", "garnuhos", "sanga", "pani",
    "thik", "ramro", "dhanyabad", "dhanyabaad", "laai", "lai", "ko", "hun",
    "chhain", "chhaina", "haina", "ra", "ma",
}
STRONG_ROMANIZED_NEPALI_CUES = ROMANIZED_NEPALI_CUES - {"ma", "ra", "ko", "lai", "laai", "pani"}
ENGLISH_SINGLETONS = {
    "hello", "hi", "yes", "no", "thanks", "thank you", "okay", "ok",
    "good morning", "good night",
}
TECHNICAL_TERMS = {
    "ai", "api", "algorithm", "app", "application", "code", "computer", "data",
    "database", "function", "internet", "machine", "model", "network", "phone",
    "program", "programming", "python", "server", "software", "system", "token",
    "technology", "variable", "website",
}

TRANSLATION_RE = re.compile(
    r"\b(?:translate|translation|translated|translating|convert(?:ing)?)\b"
    r"|अनुवाद|भाषानुवाद",
    re.IGNORECASE,
)
TRANSLATION_PHRASE_RE = re.compile(
    r"\bhow\s+(?:do\s+i|to)\s+say\b|\bwhat\s+is\b.{0,80}\bin\s+"
    r"(?:english|nepali)\b",
    re.IGNORECASE,
)
INCOMPLETE_ENDING_RE = re.compile(
    r"(?:[,;:—-]|\.{2,}|…)\s*$|"
    r"\b(?:and|or|but|because|to|with|which|that|if|when)\s*$|"
    r"(?:र|तर|किनभने|कि)\s*$",
    re.IGNORECASE,
)
OPEN_DELIMITER_RE = re.compile(r"[\(\[\{][^)\]\}]*$")
CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
SENTENCE_SPLIT_RE = re.compile(r"[.!?।\n]+")


def _normalize_text(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def classify_message_language(text: str) -> tuple[str, dict[str, Any]]:
    """Apply conservative script and cue-word heuristics, not semantic detection."""
    normalized = unicodedata.normalize("NFKC", text).casefold()
    words = [match.group(0).replace("’", "'") for match in LATIN_WORD_RE.finditer(normalized)]
    devanagari_count = len(DEVANAGARI_RE.findall(text))
    english_hits = sorted(set(words) & ENGLISH_CUES)
    romanized_hits = sorted(set(words) & ROMANIZED_NEPALI_CUES)
    strong_romanized_hits = sorted(set(words) & STRONG_ROMANIZED_NEPALI_CUES)
    english_phrase = bool(
        re.search(
            r"\b(?:thank you|how are you|i am|i'm|it is|it's|please help)\b",
            normalized,
        )
    )
    evidence = {
        "devanagari_characters": devanagari_count,
        "latin_word_count": len(words),
        "english_cue_words": english_hits,
        "romanized_nepali_cue_words": romanized_hits,
        "english_phrase_cue": english_phrase,
    }

    if not normalized:
        return "uncertain", evidence
    if devanagari_count:
        nontechnical_latin_words = [
            word for word in words
            if word not in TECHNICAL_TERMS and word not in ROMANIZED_NEPALI_CUES
        ]
        if english_phrase or (
            len(english_hits) >= 2 and len(words) >= 2
        ) or (
            len(nontechnical_latin_words) >= 3 and english_hits
        ):
            return "nepali_english_mixed", evidence
        return "nepali_devanagari", evidence

    if len(strong_romanized_hits) >= 2:
        if english_phrase or (
            len(english_hits) >= 2 and len(words) >= 3
        ):
            return "nepali_english_mixed", evidence
        return "romanized_nepali", evidence
    if normalized in ENGLISH_SINGLETONS:
        return "english", evidence
    if len(english_hits) >= 2 and len(words) >= 2:
        return "english", evidence
    return "uncertain", evidence


def is_translation_task(text: str) -> bool:
    normalized = unicodedata.normalize("NFKC", text).casefold()
    return bool(TRANSLATION_RE.search(normalized) or TRANSLATION_PHRASE_RE.search(normalized))


def _translation_target(text: str) -> str | None:
    normalized = unicodedata.normalize("NFKC", text).casefold()
    targets = set()
    if re.search(r"\b(?:into|to|in)\s+nepali\b|नेपालीमा", normalized):
        targets.add("nepali")
    if re.search(r"\b(?:into|to|in)\s+english\b|अंग्रेजीमा|अङ्ग्रेजीमा", normalized):
        targets.add("english")
    if len(targets) == 1:
        return targets.pop()
    return None


def _explicit_output_target(text: str) -> str | None:
    normalized = unicodedata.normalize("NFKC", text).casefold()
    has_instruction = bool(
        re.search(
            r"\b(?:answer|answers|respond|responds|reply|replies|write|writes|"
            r"speak|speaks|explain|explains|provide|provides)\b",
            normalized,
        )
    )
    targets = set()
    if has_instruction and re.search(r"\b(?:in|into)\s+nepali\b|नेपालीमा", normalized):
        targets.add("nepali")
    if has_instruction and re.search(
        r"\b(?:in|into)\s+english\b|अंग्रेजीमा|अङ्ग्रेजीमा",
        normalized,
    ):
        targets.add("english")
    if len(targets) == 1:
        return targets.pop()
    return None


def _language_family(label: str) -> str | None:
    if label in {"nepali_devanagari", "romanized_nepali"}:
        return "nepali"
    if label == "english":
        return "english"
    return None


def assess_language_pair(
    user_text: str,
    assistant_text: str,
    system_text: str = "",
) -> dict[str, Any]:
    user_label, _ = classify_message_language(user_text)
    assistant_label, _ = classify_message_language(assistant_text)
    translation_task = is_translation_task(user_text)
    target = _translation_target(user_text) if translation_task else None
    explicit_target = _explicit_output_target(user_text) or _explicit_output_target(system_text)
    expected = target or explicit_target or _language_family(user_label)
    actual = _language_family(assistant_label)
    broken_translation = bool(
        translation_task
        and target
        and actual
        and target != actual
    )
    mismatch = bool(
        not translation_task
        and expected
        and actual
        and expected != actual
    )
    return {
        "user_language": user_label,
        "assistant_language": assistant_label,
        "expected_assistant_language": expected,
        "translation_task_candidate": translation_task,
        "translation_target": target,
        "language_mismatch_candidate": mismatch,
        "broken_translation_candidate": broken_translation,
    }


def _canonical_fingerprint(messages: list[dict[str, str]], normalize: bool) -> str:
    canonical = [
        {
            "role": message["role"],
            "content": _normalize_text(message["content"]) if normalize else message["content"],
        }
        for message in messages
    ]
    payload = json.dumps(canonical, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _simhash(text: str) -> int | None:
    words = WORD_RE.findall(_normalize_text(text))
    if len(words) < 12:
        return None
    features = [" ".join(words[index:index + 3]) for index in range(len(words) - 2)]
    if len(features) > 256:
        stride = max(1, len(features) // 256)
        features = features[::stride][:256]
    feature_hashes = np.fromiter(
        (
            int.from_bytes(
                hashlib.blake2b(
                    feature.encode("utf-8"),
                    digest_size=4,
                    person=b"sft-audit-v1",
                ).digest(),
                "big",
            )
            for feature in features
        ),
        dtype=np.uint32,
    )
    bit_values = np.unpackbits(
        feature_hashes.view(np.uint8),
        bitorder="little",
    ).reshape(-1, 32)
    votes = bit_values.sum(axis=0)
    signature = 0
    for bit_index, ones in enumerate(votes):
        if int(ones) * 2 >= len(features):
            signature |= 1 << bit_index
    return signature


def _suspicious_repetition(text: str) -> bool:
    words = WORD_RE.findall(_normalize_text(text))
    if len(words) >= 4 and any(
        words[index] == words[index + 1] == words[index + 2] == words[index + 3]
        for index in range(len(words) - 3)
    ):
        return True
    for size in (3, 4):
        if len(words) >= size * 2 and any(
            words[index:index + size] == words[index + size:index + size * 2]
            for index in range(len(words) - size * 2 + 1)
        ):
            return True
    return any(len(match.group(0)) >= 8 for match in re.finditer(r"(.)\1{7,}", text))


def _possible_incomplete(text: str) -> bool:
    stripped = text.strip()
    if not stripped:
        return False
    if INCOMPLETE_ENDING_RE.search(stripped) or OPEN_DELIMITER_RE.search(stripped):
        return True
    return stripped.count("(") > stripped.count(")") or (
        stripped.count("[") > stripped.count("]")
    ) or stripped.count("{") > stripped.count("}")


def _sft_compatible(roles: list[str | None]) -> bool:
    """Mirror the dataset's user-turn boundaries without encoding or truncating."""
    index = 0
    while index < len(roles) and roles[index] == "system":
        index += 1
    if index == len(roles) or roles[index] != "user":
        return False
    current_turn: list[str | None] = []
    for role in roles[index:]:
        if role == "user" and current_turn:
            if current_turn[-1] != "assistant":
                return False
            current_turn = [role]
        else:
            current_turn.append(role)
    return bool(current_turn and current_turn[-1] == "assistant")


def _quality_flags(text: str, user_text: str) -> set[str]:
    flags = set()
    if _possible_incomplete(text):
        flags.add("possible_incomplete_answer")
    if _suspicious_repetition(text):
        flags.add("possible_repetitive_or_nonsensical_pattern")
    normalized_answer = _normalize_text(text)
    normalized_question = _normalize_text(user_text)
    if len(normalized_question) >= 40 and (
        normalized_answer == normalized_question
        or normalized_answer.startswith(normalized_question)
    ):
        flags.add("possible_prompt_echo")
    letters = sum(unicodedata.category(char).startswith("L") for char in text)
    visible = sum(not char.isspace() for char in text)
    if len(text) >= 40 and visible and letters / visible < 0.25:
        flags.add("possible_nonsensical_or_corrupted_text")
    return flags


def _hash_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _distribution(counter: Counter, categories: tuple[str, ...] | list[str]) -> dict[str, dict]:
    total = sum(counter.values())
    return {
        category: {
            "count": counter[category],
            "percentage": (counter[category] / total * 100) if total else 0.0,
        }
        for category in categories
    }


def analyze_splits(
    split_paths: dict[str, str | Path],
    tokenizer: GPT2Tokenizer | None = None,
    example_limit: int = EXAMPLE_LIMIT,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Analyze source rows without changing them; return report and review index."""
    if not split_paths:
        raise ValueError("At least one dataset split is required")
    if example_limit < 1:
        raise ValueError("example_limit must be >= 1")
    resolved_paths = {name: Path(path).resolve() for name, path in split_paths.items()}
    if len(set(resolved_paths.values())) != len(resolved_paths):
        raise ValueError("Each split must refer to a distinct JSONL file")
    for path in resolved_paths.values():
        if not path.is_file():
            raise FileNotFoundError(f"Dataset split not found: {path}")
    tokenizer = tokenizer or GPT2Tokenizer()
    eot_id = tokenizer.encode(
        "<|endoftext|>",
        allowed_special={"<|endoftext|>"},
    )[0]
    input_hashes = {split: _hash_file(path) for split, path in resolved_paths.items()}

    split_names = tuple(resolved_paths)
    split_stats = {split: Counter() for split in split_names}
    message_languages = {
        split: {role: Counter() for role in ("user", "assistant")}
        for split in split_names
    }
    conversation_languages = {split: Counter() for split in split_names}
    metadata_languages = {split: Counter() for split in split_names}
    assistant_content_tokens = {split: Counter() for split in split_names}
    closing_eot_tokens = {split: Counter() for split in split_names}
    pair_matrix = {split: defaultdict(Counter) for split in split_names}
    pair_stats = {split: Counter() for split in split_names}
    structural_stats = {split: Counter() for split in split_names}
    assistant_response_tokens = {split: Counter() for split in split_names}
    marker_message_counts = {
        split: {role: Counter() for role in ("user", "assistant")}
        for split in split_names
    }
    language_examples = {
        role: {label: [] for label in LANGUAGE_LABELS}
        for role in ("user", "assistant")
    }
    conversation_examples = {label: [] for label in LANGUAGE_LABELS}
    uncertain_examples = []
    translation_examples = []
    mismatch_examples = []
    quality_examples: dict[str, list[dict[str, Any]]] = defaultdict(list)
    structure_examples: dict[str, list[dict[str, Any]]] = defaultdict(list)

    record_infos: list[dict[str, Any]] = []
    exact_groups: dict[str, list[int]] = defaultdict(list)
    normalized_groups: dict[str, list[int]] = defaultdict(list)
    simhashes: dict[int, int] = {}
    response_groups: dict[str, dict[str, Any]] = {}
    review_index: dict[tuple[str, int], dict[str, Any]] = {}
    adjacent_assistant_records = set()
    adjacent_user_records = set()

    def add_review(
        split: str,
        line_number: int,
        conversation_id: Any,
        reason: str,
        related_id: Any = None,
    ) -> None:
        key = (split, line_number)
        item = review_index.setdefault(
            key,
            {
                "split": split,
                "line_number": line_number,
                "conversation_id": conversation_id,
                "reasons": set(),
                "related_ids": set(),
            },
        )
        item["reasons"].add(reason)
        if related_id is not None and related_id != conversation_id:
            item["related_ids"].add(str(related_id))

    def add_example(
        examples: list[dict[str, Any]],
        split: str,
        line_number: int,
        conversation_id: Any,
        role: str | None,
        text: str,
        extra: dict[str, Any] | None = None,
    ) -> None:
        if len(examples) >= example_limit:
            return
        sample = {
            "split": split,
            "line_number": line_number,
            "conversation_id": conversation_id,
            "role": role,
            "text": text[:240],
        }
        if extra:
            sample.update(extra)
        examples.append(sample)

    for split, path in resolved_paths.items():
        with path.open("r", encoding="utf-8") as source:
            for line_number, raw_line in enumerate(source, start=1):
                if not raw_line.strip():
                    split_stats[split]["blank_lines"] += 1
                    continue
                split_stats[split]["source_records"] += 1
                record_index = len(record_infos)
                try:
                    record = json.loads(raw_line)
                except json.JSONDecodeError:
                    split_stats[split]["malformed_records"] += 1
                    structural_stats[split]["malformed_json"] += 1
                    info = {
                        "split": split,
                        "line_number": line_number,
                        "conversation_id": None,
                        "exact_fingerprint": None,
                        "normalized_fingerprint": None,
                        "simhash": None,
                    }
                    record_infos.append(info)
                    add_review(split, line_number, None, "malformed_json")
                    continue

                conversation_id = (
                    record.get("conversation_id", record.get("id"))
                    if isinstance(record, dict)
                    else None
                )
                if not isinstance(record, dict) or not isinstance(record.get("messages"), list):
                    split_stats[split]["malformed_records"] += 1
                    structural_stats[split]["missing_or_invalid_messages_list"] += 1
                    record_infos.append(
                        {
                            "split": split,
                            "line_number": line_number,
                            "conversation_id": conversation_id,
                            "exact_fingerprint": None,
                            "normalized_fingerprint": None,
                            "simhash": None,
                        }
                    )
                    structure_reasons = {
                        "malformed_json",
                        "missing_or_invalid_messages_list",
                        "malformed_message_structure",
                        "empty_conversation",
                        "empty_message",
                        "missing_system_message",
                        "conversation_ends_with_user",
                        "adjacent_assistant_messages",
                        "adjacent_user_messages",
                        "unusually_short_response_candidate",
                        "extremely_long_response_candidate",
                    }
                    for reason in details["reasons"] & structure_reasons:
                        if len(structure_examples[reason]) < example_limit:
                            structure_examples[reason].append(
                                {
                                    "split": split,
                                    "line_number": line_number,
                                    "conversation_id": details["conversation_id"],
                                }
                            )
                    add_review(
                        split,
                        line_number,
                        conversation_id,
                        "malformed_message_structure",
                    )
                    continue

                messages = record["messages"]
                split_stats[split]["parsed_records"] += 1
                if not messages:
                    split_stats[split]["empty_conversations"] += 1
                    structural_stats[split]["empty_conversations"] += 1
                    add_review(split, line_number, conversation_id, "empty_conversation")

                metadata = record.get("metadata")
                metadata_language = (
                    metadata.get("language_category")
                    if isinstance(metadata, dict)
                    else None
                )
                metadata_languages[split][
                    metadata_language if metadata_language in {"nepali", "english", "mixed"} else "missing_or_other"
                ] += 1

                roles: list[str | None] = []
                message_details: list[dict[str, Any]] = []
                valid_messages: list[dict[str, str]] = []
                user_texts: list[str] = []
                assistant_texts: list[str] = []
                system_texts: list[str] = []
                all_fields_valid = bool(messages)
                all_messages_nonempty = bool(messages)
                contains_user = False
                contains_assistant = False

                for message_index, message in enumerate(messages):
                    if not isinstance(message, dict):
                        roles.append(None)
                        all_fields_valid = False
                        all_messages_nonempty = False
                        structural_stats[split]["malformed_messages"] += 1
                        add_review(
                            split,
                            line_number,
                            conversation_id,
                            "malformed_message_structure",
                        )
                        continue

                    role = message.get("role")
                    content = message.get("content")
                    if role not in ROLES or not isinstance(role, str):
                        roles.append(None)
                        all_fields_valid = False
                        all_messages_nonempty = False
                        structural_stats[split]["malformed_messages"] += 1
                        add_review(
                            split,
                            line_number,
                            conversation_id,
                            "malformed_message_structure",
                        )
                        continue
                    roles.append(role)
                    if not isinstance(content, str):
                        all_fields_valid = False
                        all_messages_nonempty = False
                        structural_stats[split]["malformed_messages"] += 1
                        add_review(
                            split,
                            line_number,
                            conversation_id,
                            "malformed_message_structure",
                        )
                        continue

                    valid_messages.append({"role": role, "content": content})
                    if not content.strip():
                        all_messages_nonempty = False
                        structural_stats[split]["empty_messages"] += 1
                        add_review(split, line_number, conversation_id, "empty_message")
                    if role == "system":
                        system_texts.append(content)
                    elif role == "user":
                        contains_user = True
                        user_texts.append(content)
                    elif role == "assistant":
                        contains_assistant = True
                        assistant_texts.append(content)

                    if role not in {"user", "assistant"}:
                        continue
                    if "\ufffd" in content:
                        reason = "unicode_replacement_character"
                        marker_message_counts[split][role][reason] += 1
                        add_review(
                            split,
                            line_number,
                            conversation_id,
                            reason,
                        )
                        if len(quality_examples[reason]) < example_limit:
                            add_example(
                                quality_examples[reason],
                                split,
                                line_number,
                                conversation_id,
                                role,
                                content,
                            )
                    if CONTROL_RE.search(content):
                        reason = "control_character_candidate"
                        marker_message_counts[split][role][reason] += 1
                        add_review(split, line_number, conversation_id, reason)
                        if len(quality_examples[reason]) < example_limit:
                            add_example(
                                quality_examples[reason],
                                split,
                                line_number,
                                conversation_id,
                                role,
                                content,
                            )
                    if STANDALONE_NAN_RE.search(content):
                        marker_message_counts[split][role]["standalone_nan_marker"] += 1
                        add_review(
                            split,
                            line_number,
                            conversation_id,
                            "standalone_nan_marker",
                        )
                        if len(quality_examples["standalone_nan_marker"]) < example_limit:
                            add_example(
                                quality_examples["standalone_nan_marker"],
                                split,
                                line_number,
                                conversation_id,
                                role,
                                content,
                            )
                    label, evidence = classify_message_language(content)
                    message_languages[split][role][label] += 1
                    if label == "uncertain":
                        add_review(
                            split,
                            line_number,
                            conversation_id,
                            "uncertain_language_candidate",
                        )
                        if len(uncertain_examples) < example_limit * 10:
                            add_example(
                                uncertain_examples,
                                split,
                                line_number,
                                conversation_id,
                                role,
                                content,
                                {"language_evidence": evidence},
                            )
                    if len(language_examples[role][label]) < example_limit:
                        add_example(
                            language_examples[role][label],
                            split,
                            line_number,
                            conversation_id,
                            role,
                            content,
                            {"language_evidence": evidence},
                        )

                    token_count = 0
                    if role == "assistant" and content:
                        token_count = len(tokenizer.encode(content))
                        assistant_response_tokens[split][token_count] += 1
                        if token_count <= SHORT_RESPONSE_TOKEN_LIMIT:
                            structural_stats[split]["unusually_short_responses"] += 1
                            add_review(
                                split,
                                line_number,
                                conversation_id,
                                "unusually_short_response_candidate",
                            )
                        if token_count >= LONG_RESPONSE_TOKEN_LIMIT:
                            structural_stats[split]["extremely_long_responses"] += 1
                            add_review(
                                split,
                                line_number,
                                conversation_id,
                                "extremely_long_response_candidate",
                            )
                        current_user = user_texts[-1] if user_texts else ""
                        for flag in _quality_flags(content, current_user):
                            add_review(split, line_number, conversation_id, flag)
                            if len(quality_examples[flag]) < example_limit:
                                add_example(
                                    quality_examples[flag],
                                    split,
                                    line_number,
                                    conversation_id,
                                    "assistant",
                                    content,
                                )
                    message_details.append(
                        {
                            "role": role,
                            "content": content,
                            "language": label,
                            "token_count": token_count,
                            "message_index": message_index,
                        }
                    )

                if not any(role == "system" for role in roles):
                    structural_stats[split]["missing_system_messages"] += 1
                    add_review(
                        split,
                        line_number,
                        conversation_id,
                        "missing_system_message",
                    )
                if roles and roles[-1] == "user":
                    structural_stats[split]["conversations_ending_with_user"] += 1
                    add_review(
                        split,
                        line_number,
                        conversation_id,
                        "conversation_ends_with_user",
                    )
                for previous_role, next_role in zip(roles, roles[1:]):
                    if previous_role == next_role == "assistant":
                        structural_stats[split]["adjacent_assistant_pairs"] += 1
                        adjacent_assistant_records.add((split, line_number))
                        add_review(
                            split,
                            line_number,
                            conversation_id,
                            "adjacent_assistant_messages",
                        )
                    elif previous_role == next_role == "user":
                        structural_stats[split]["adjacent_user_pairs"] += 1
                        adjacent_user_records.add((split, line_number))
                        add_review(
                            split,
                            line_number,
                            conversation_id,
                            "adjacent_user_messages",
                        )

                if contains_user and contains_assistant and all_fields_valid:
                    conversation_text = "\n".join(user_texts + assistant_texts)
                    conversation_label, _ = classify_message_language(conversation_text)
                    conversation_languages[split][conversation_label] += 1
                    if len(conversation_examples[conversation_label]) < example_limit:
                        add_example(
                            conversation_examples[conversation_label],
                            split,
                            line_number,
                            conversation_id,
                            None,
                            conversation_text,
                        )

                translation_user_messages = []
                active_user_text = ""
                active_user_label = "uncertain"
                system_text = "\n".join(system_texts)
                for detail in message_details:
                    if detail["role"] == "user":
                        active_user_text = detail["content"]
                        active_user_label = detail["language"]
                        if is_translation_task(active_user_text):
                            translation_user_messages.append(detail)
                            pair_stats[split]["translation_task_candidates"] += 1
                            add_review(
                                split,
                                line_number,
                                conversation_id,
                                "translation_task_candidate",
                            )
                            if len(translation_examples) < example_limit * 10:
                                add_example(
                                    translation_examples,
                                    split,
                                    line_number,
                                    conversation_id,
                                    "user",
                                    active_user_text,
                                    {"target_language": _translation_target(active_user_text)},
                                )
                    elif detail["role"] == "assistant" and active_user_text:
                        assessment = assess_language_pair(
                            active_user_text,
                            detail["content"],
                            system_text,
                        )
                        pair_matrix[split][assessment["user_language"]][
                            assessment["assistant_language"]
                        ] += 1
                        pair_stats[split]["paired_user_assistant_messages"] += 1
                        if assessment["language_mismatch_candidate"]:
                            pair_stats[split]["language_mismatch_candidates"] += 1
                            add_review(
                                split,
                                line_number,
                                conversation_id,
                                "language_mismatch_candidate",
                            )
                            if len(mismatch_examples) < example_limit * 10:
                                add_example(
                                    mismatch_examples,
                                    split,
                                    line_number,
                                    conversation_id,
                                    "assistant",
                                    detail["content"],
                                    {
                                        "user_text": active_user_text[:240],
                                        "expected_language": assessment["expected_assistant_language"],
                                        "user_language": active_user_label,
                                    },
                                )
                        if assessment["broken_translation_candidate"]:
                            pair_stats[split]["broken_translation_candidates"] += 1
                            add_review(
                                split,
                                line_number,
                                conversation_id,
                                "possible_broken_translation",
                            )

                if all_fields_valid and valid_messages:
                    exact_fingerprint = _canonical_fingerprint(valid_messages, normalize=False)
                    normalized_fingerprint = _canonical_fingerprint(valid_messages, normalize=True)
                    interaction_text = "\n".join(user_texts + assistant_texts)
                    signature = _simhash(interaction_text)
                    info = {
                        "split": split,
                        "line_number": line_number,
                        "conversation_id": conversation_id,
                        "exact_fingerprint": exact_fingerprint,
                        "normalized_fingerprint": normalized_fingerprint,
                        "simhash": signature,
                    }
                    record_infos.append(info)
                    exact_groups[exact_fingerprint].append(record_index)
                    normalized_groups[normalized_fingerprint].append(record_index)
                    if signature is not None:
                        simhashes[record_index] = signature
                else:
                    record_infos.append(
                        {
                            "split": split,
                            "line_number": line_number,
                            "conversation_id": conversation_id,
                            "exact_fingerprint": None,
                            "normalized_fingerprint": None,
                            "simhash": None,
                        }
                    )

                usable_for_sft = (
                    all_fields_valid
                    and all_messages_nonempty
                    and contains_user
                    and contains_assistant
                    and _sft_compatible(roles)
                )
                if usable_for_sft:
                    split_stats[split]["structurally_usable_for_sft"] += 1
                    for detail in message_details:
                        if detail["role"] == "assistant":
                            assistant_content_tokens[split][detail["language"]] += detail["token_count"]
                    if message_details and message_details[-1]["role"] == "assistant":
                        closing_eot_tokens[split][message_details[-1]["language"]] += 1

                active_user = None
                for detail in reversed(message_details):
                    if detail["role"] == "user":
                        active_user = detail["content"]
                        break
                user_prompt_hash = (
                    hashlib.sha256(_normalize_text(active_user).encode("utf-8")).hexdigest()
                    if active_user
                    else None
                )
                for detail in message_details:
                    if detail["role"] != "assistant" or not detail["content"].strip():
                        continue
                    normalized_response = _normalize_text(detail["content"])
                    if not normalized_response:
                        continue
                    response_hash = hashlib.sha256(
                        normalized_response.encode("utf-8")
                    ).hexdigest()
                    group = response_groups.setdefault(
                        response_hash,
                        {
                            "indices": [],
                            "questions": set(),
                            "text": detail["content"][:240],
                        },
                    )
                    group["indices"].append(record_index)
                    if user_prompt_hash:
                        group["questions"].add(user_prompt_hash)

    normalized_duplicate_groups = []
    exact_duplicate_groups = []
    exact_duplicate_pairs = 0
    exact_duplicate_extras = 0
    exact_cross_split_pairs = 0
    for fingerprint, indices in exact_groups.items():
        if len(indices) < 2:
            continue
        exact_duplicate_groups.append(indices)
        exact_duplicate_pairs += len(indices) * (len(indices) - 1) // 2
        exact_duplicate_extras += len(indices) - 1
        split_counts = Counter(record_infos[index]["split"] for index in indices)
        for split_a, count_a in split_counts.items():
            exact_cross_split_pairs += count_a * sum(
                count_b
                for split_b, count_b in split_counts.items()
                if split_b != split_a
            ) // 2
        for index in indices:
            info = record_infos[index]
            add_review(
                info["split"],
                info["line_number"],
                info["conversation_id"],
                "exact_duplicate_candidate",
            )
            for related_index in indices:
                if related_index != index:
                    related_id = record_infos[related_index]["conversation_id"]
                    add_review(
                        info["split"],
                        info["line_number"],
                        info["conversation_id"],
                        "exact_duplicate_candidate",
                        related_id,
                    )

    normalized_duplicate_pairs = 0
    normalized_duplicate_extras = 0
    normalized_pair_examples = []
    for fingerprint, indices in normalized_groups.items():
        if len(indices) < 2:
            continue
        exact_fingerprints = Counter(
            record_infos[index]["exact_fingerprint"] for index in indices
        )
        pair_count = len(indices) * (len(indices) - 1) // 2 - sum(
            count * (count - 1) // 2 for count in exact_fingerprints.values()
        )
        if pair_count <= 0:
            continue
        normalized_duplicate_groups.append(indices)
        normalized_duplicate_pairs += pair_count
        normalized_duplicate_extras += max(0, len(set(exact_fingerprints)) - 1)
        for first_pos, first_index in enumerate(indices):
            for second_index in indices[first_pos + 1:]:
                if (
                    record_infos[first_index]["exact_fingerprint"]
                    == record_infos[second_index]["exact_fingerprint"]
                ):
                    continue
                first = record_infos[first_index]
                second = record_infos[second_index]
                add_review(
                    first["split"],
                    first["line_number"],
                    first["conversation_id"],
                    "near_duplicate_candidate",
                    second["conversation_id"],
                )
                add_review(
                    second["split"],
                    second["line_number"],
                    second["conversation_id"],
                    "near_duplicate_candidate",
                    first["conversation_id"],
                )
                if len(normalized_pair_examples) < 100:
                    normalized_pair_examples.append(
                        {
                            "method": "case_and_whitespace_normalized_match",
                            "first": {
                                "split": first["split"],
                                "line_number": first["line_number"],
                                "conversation_id": first["conversation_id"],
                            },
                            "second": {
                                "split": second["split"],
                                "line_number": second["line_number"],
                                "conversation_id": second["conversation_id"],
                            },
                        }
                    )

    simhash_buckets: dict[tuple[int, int], list[int]] = defaultdict(list)
    for index, signature in simhashes.items():
        for band_index in range(4):
            band = (signature >> (band_index * 8)) & 0xFF
            simhash_buckets[(band_index, band)].append(index)

    simhash_pair_candidates: dict[tuple[int, int], int] = {}
    skipped_simhash_buckets = 0
    pair_checks = 0
    search_truncated = False
    for indices in simhash_buckets.values():
        if len(indices) > MAX_SIMHASH_BUCKET_SIZE:
            skipped_simhash_buckets += 1
            continue
        for first_pos, first_index in enumerate(indices):
            for second_index in indices[first_pos + 1:]:
                pair_checks += 1
                if pair_checks > MAX_SIMHASH_PAIR_CHECKS:
                    search_truncated = True
                    break
                if (
                    record_infos[first_index]["normalized_fingerprint"]
                    == record_infos[second_index]["normalized_fingerprint"]
                ):
                    continue
                distance = (
                    simhashes[first_index] ^ simhashes[second_index]
                ).bit_count()
                if distance <= SIMHASH_DISTANCE_THRESHOLD:
                    pair = tuple(sorted((first_index, second_index)))
                    simhash_pair_candidates[pair] = distance
            if search_truncated:
                break
        if search_truncated:
            break

    simhash_pair_examples = []
    for (first_index, second_index), distance in sorted(
        simhash_pair_candidates.items(),
        key=lambda item: (item[1], item[0]),
    ):
        first = record_infos[first_index]
        second = record_infos[second_index]
        for current, other in ((first, second), (second, first)):
            add_review(
                current["split"],
                current["line_number"],
                current["conversation_id"],
                "near_duplicate_candidate",
                other["conversation_id"],
            )
        if len(simhash_pair_examples) < 100:
            simhash_pair_examples.append(
                {
                    "method": "32_bit_simhash",
                    "hamming_distance": distance,
                    "first": {
                        "split": first["split"],
                        "line_number": first["line_number"],
                        "conversation_id": first["conversation_id"],
                    },
                    "second": {
                        "split": second["split"],
                        "line_number": second["line_number"],
                        "conversation_id": second["conversation_id"],
                    },
                }
            )

    repeated_response_groups = []
    repeated_response_messages = 0
    repeated_response_extras = 0
    generic_response_groups = 0
    for group in response_groups.values():
        indices = group["indices"]
        if len(indices) < 2:
            continue
        repeated_response_messages += len(indices)
        repeated_response_extras += len(indices) - 1
        if len(indices) >= REPEATED_RESPONSE_REVIEW_THRESHOLD:
            for index in indices:
                info = record_infos[index]
                add_review(
                    info["split"],
                    info["line_number"],
                    info["conversation_id"],
                    "repeated_assistant_response_candidate",
                )
        is_generic_candidate = (
            len(indices) >= GENERIC_RESPONSE_THRESHOLD
            and len(group["questions"]) >= 3
        )
        if is_generic_candidate:
            generic_response_groups += 1
            for index in indices:
                info = record_infos[index]
                add_review(
                    info["split"],
                    info["line_number"],
                    info["conversation_id"],
                    "suspiciously_generic_response_candidate",
                )
        repeated_response_groups.append(
            {
                "occurrences": len(indices),
                "distinct_user_prompts": len(group["questions"]),
                "generic_response_candidate": is_generic_candidate,
                "response_excerpt": group["text"],
                "conversation_ids": [
                    record_infos[index]["conversation_id"]
                    for index in indices[:5]
                ],
            }
        )
    repeated_response_groups.sort(
        key=lambda item: (item["occurrences"], item["distinct_user_prompts"]),
        reverse=True,
    )

    input_hashes_after = {
        split: _hash_file(path) for split, path in resolved_paths.items()
    }
    if input_hashes != input_hashes_after:
        raise RuntimeError("An input dataset changed during the read-only audit.")

    def merged_counter(
        nested: dict[str, Counter],
        split: str | None = None,
    ) -> Counter:
        if split is not None:
            return nested[split]
        result = Counter()
        for counter in nested.values():
            result.update(counter)
        return result

    def message_distributions(split: str | None) -> dict[str, Any]:
        return {
            role: _distribution(
                merged_counter(
                    {
                        name: message_languages[name][role]
                        for name in split_names
                    },
                    split,
                ),
                LANGUAGE_LABELS,
            )
            for role in ("user", "assistant")
        }

    def token_distribution(split: str | None) -> dict[str, Any]:
        content = merged_counter(assistant_content_tokens, split)
        closing = merged_counter(closing_eot_tokens, split)
        total = content + closing
        return {
            "assistant_content_tokens_by_language": dict(content),
            "closing_eot_tokens_by_language": dict(closing),
            "total_supervised_tokens_by_language": dict(total),
            "total_supervised_tokens": sum(total.values()),
            "language_percentages": _distribution(total, LANGUAGE_LABELS),
            "assistant_content_token_total": sum(content.values()),
            "closing_eot_token_total": sum(closing.values()),
            "structurally_usable_conversations": (
                sum(split_stats[name]["structurally_usable_for_sft"] for name in split_names)
                if split is None
                else split_stats[split]["structurally_usable_for_sft"]
            ),
        }

    def conversation_distribution(split: str | None) -> dict[str, Any]:
        return _distribution(
            merged_counter(conversation_languages, split),
            LANGUAGE_LABELS,
        )

    all_message_languages = {
        role: Counter()
        for role in ("user", "assistant")
    }
    for split in split_names:
        for role in all_message_languages:
            all_message_languages[role].update(message_languages[split][role])

    review_entries = []
    review_reason_counts = Counter()
    for (split, line_number), details in sorted(
        review_index.items(),
        key=lambda item: (split_names.index(item[0][0]), item[0][1]),
    ):
        reasons = sorted(details["reasons"])
        review_reason_counts.update(reasons)
        review_entries.append(
            {
                "split": split,
                "line_number": line_number,
                "conversation_id": details["conversation_id"],
                "reasons": reasons,
                "related_ids": sorted(details["related_ids"])[:10],
            }
        )

    mismatch_totals = Counter()
    for split in split_names:
        mismatch_totals.update(
            {
                "pairs": pair_stats[split]["language_mismatch_candidates"],
                "translation_tasks": pair_stats[split]["translation_task_candidates"],
                "broken_translations": pair_stats[split]["broken_translation_candidates"],
                "paired_messages": pair_stats[split]["paired_user_assistant_messages"],
            }
        )

    source_totals = {
        split: {
            "records": split_stats[split]["source_records"],
            "parsed_records": split_stats[split]["parsed_records"],
            "malformed_records": split_stats[split]["malformed_records"],
            "empty_conversations": split_stats[split]["empty_conversations"],
            "structurally_usable_for_sft": split_stats[split]["structurally_usable_for_sft"],
            "blank_lines": split_stats[split]["blank_lines"],
        }
        for split in split_names
    }
    report = {
        "schema_version": 1,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_files": {
            split: {
                "path": str(Path(split_paths[split]).as_posix()),
                "sha256": input_hashes[split],
            }
            for split in split_names
        },
        "dataset_totals": {
            "by_split": source_totals,
            "total_records": sum(values["records"] for values in source_totals.values()),
            "total_parsed_records": sum(values["parsed_records"] for values in source_totals.values()),
            "total_malformed_records": sum(values["malformed_records"] for values in source_totals.values()),
            "language_classifiable_conversations": sum(
                sum(conversation_languages[split].values()) for split in split_names
            ),
            "structurally_usable_for_sft": sum(
                split_stats[split]["structurally_usable_for_sft"] for split in split_names
            ),
        },
        "language_diagnostics": {
            "method": (
                "Conservative per-message Unicode-script and lexical-cue heuristic. "
                "System messages are excluded from message-language distributions; "
                "they are inspected only for explicit response-language instructions. "
                "Existing metadata.language_category values are reported separately "
                "and are not used as language ground truth."
            ),
            "labels": {
                "nepali_devanagari": "Devanagari script detected; no strong English phrase/cue pattern.",
                "english": "Latin-script text with multiple English cue words or a small explicit English singleton phrase.",
                "nepali_english_mixed": "Devanagari plus an English phrase/cue pattern, or detectable romanized Nepali and English cues.",
                "romanized_nepali": "Latin-script text with multiple Nepali transliteration cues.",
                "uncertain": "Insufficient evidence; not assumed to be English.",
            },
            "message_distributions": {
                split: message_distributions(split)
                for split in split_names
            }
            | {"overall": message_distributions(None)},
            "conversation_distributions": {
                split: conversation_distribution(split)
                for split in split_names
            }
            | {"overall": conversation_distribution(None)},
            "existing_metadata_language_categories": {
                split: _distribution(
                    metadata_languages[split],
                    ("nepali", "english", "mixed", "missing_or_other"),
                )
                for split in split_names
            },
            "user_assistant_language_pair_counts": {
                split: {
                    user_label: {
                        assistant_label: count
                        for assistant_label, count in sorted(
                            pair_matrix[split][user_label].items()
                        )
                    }
                    for user_label in sorted(pair_matrix[split])
                }
                for split in split_names
            },
            "assistant_token_distribution": {
                split: token_distribution(split)
                for split in split_names
            }
            | {"overall": token_distribution(None)},
            "language_mismatch_candidates": {
                "count": mismatch_totals["pairs"],
                "unique_flagged_conversations": review_reason_counts["language_mismatch_candidate"],
                "paired_user_assistant_messages": mismatch_totals["paired_messages"],
                "examples": mismatch_examples[: example_limit * 10],
            },
            "translation_task_candidates": {
                "user_messages": mismatch_totals["translation_tasks"],
                "unique_flagged_conversations": review_reason_counts["translation_task_candidate"],
                "broken_translation_candidates": mismatch_totals["broken_translations"],
                "examples": translation_examples[: example_limit * 10],
            },
            "uncertain_message_count": sum(
                all_message_languages[role]["uncertain"]
                for role in ("user", "assistant")
            ),
            "uncertain_conversation_count": sum(
                conversation_languages[split]["uncertain"] for split in split_names
            ),
            "representative_message_examples": language_examples,
            "representative_conversation_examples": conversation_examples,
            "uncertain_examples": uncertain_examples,
        },
        "structure_audit": {
            "counts_by_split": {
                split: dict(structural_stats[split])
                for split in split_names
            },
            "adjacent_assistant_conversations": len(adjacent_assistant_records),
            "adjacent_user_conversations": len(adjacent_user_records),
            "response_length_thresholds": {
                "unusually_short": f"<= {SHORT_RESPONSE_TOKEN_LIMIT} GPT-2 BPE content tokens",
                "extremely_long": f">= {LONG_RESPONSE_TOKEN_LIMIT} GPT-2 BPE content tokens",
            },
            "exact_duplicate_candidates": {
                "groups": len(exact_duplicate_groups),
                "duplicate_records_beyond_first": exact_duplicate_extras,
                "candidate_pairs": exact_duplicate_pairs,
                "cross_split_candidate_pairs": exact_cross_split_pairs,
                "examples": [
                    [
                        {
                            "split": record_infos[index]["split"],
                            "line_number": record_infos[index]["line_number"],
                            "conversation_id": record_infos[index]["conversation_id"],
                        }
                        for index in group[:10]
                    ]
                    for group in exact_duplicate_groups[:100]
                ],
            },
            "near_duplicate_candidates": {
                "case_whitespace_normalized_groups": len(normalized_duplicate_groups),
                "case_whitespace_normalized_candidate_pairs": normalized_duplicate_pairs,
                "case_whitespace_normalized_extra_variants": normalized_duplicate_extras,
                "simhash_candidate_pairs": len(simhash_pair_candidates),
                "simhash_method": (
                    "32-bit SimHash over sampled word trigrams from user/assistant text; "
                    f"candidate if Hamming distance <= {SIMHASH_DISTANCE_THRESHOLD}. "
                    "Pairs are review candidates, not verified duplicates."
                ),
                "simhash_pair_checks": min(pair_checks, MAX_SIMHASH_PAIR_CHECKS),
                "simhash_search_truncated": search_truncated,
                "oversized_simhash_buckets_skipped": skipped_simhash_buckets,
                "examples": (normalized_pair_examples + simhash_pair_examples)[:100],
            },
            "repeated_assistant_responses": {
                "response_groups_repeated_at_least_twice": len(repeated_response_groups),
                "repeated_response_messages": repeated_response_messages,
                "repeated_instances_beyond_first": repeated_response_extras,
                "review_threshold_occurrences": REPEATED_RESPONSE_REVIEW_THRESHOLD,
                "suspiciously_generic_candidate_groups": generic_response_groups,
                "top_groups": repeated_response_groups[:50],
            },
        },
        "response_quality": {
            "dataset_marker_message_counts_by_split": {
                split: {
                    role: dict(marker_message_counts[split][role])
                    for role in ("user", "assistant")
                }
                for split in split_names
            },
            "heuristic_flag_counts_by_reason": {
                reason: count
                for reason, count in sorted(review_reason_counts.items())
                if reason in {
                    "language_mismatch_candidate",
                    "possible_broken_translation",
                    "unicode_replacement_character",
                    "control_character_candidate",
                    "standalone_nan_marker",
                    "possible_incomplete_answer",
                    "possible_repetitive_or_nonsensical_pattern",
                    "possible_nonsensical_or_corrupted_text",
                    "possible_prompt_echo",
                    "repeated_assistant_response_candidate",
                    "suspiciously_generic_response_candidate",
                }
            },
            "examples_by_reason": dict(quality_examples),
            "automatic_flags_are_unverified_candidates": True,
            "heuristics": {
                "repetitive": "Exact normalized assistant-response repetition at least 3 times, or a repeated sentence/token pattern within one answer.",
                "prompt_echo": "A long normalized user prompt is repeated verbatim at the beginning of an assistant response.",
                "incomplete": "Dangling punctuation/conjunctions, ellipsis, or unclosed delimiters at response end.",
                "nonsensical_or_corrupted": "Only visible pattern indicators such as long repeated characters/tokens or very low letter ratio; no semantic judgment is made.",
                "broken_translation": "A translation task explicitly requests a target language but a high-confidence assistant language label points elsewhere.",
                "generic": "A normalized response repeats across at least 5 messages and at least 3 distinct normalized user prompts.",
                "malformed_unicode": "Unicode replacement characters and disallowed C0/DEL control characters are counted separately.",
            },
        },
        "review": {
            "flagged_conversations": len(review_entries),
            "flagged_conversations_by_reason": dict(sorted(review_reason_counts.items())),
            "review_file_contains_original_rows": True,
            "automatic_removal_or_relabeling": False,
        },
        "representative_examples": {
            "translation_task_candidates": translation_examples[: example_limit * 10],
            "language_mismatch_candidates": mismatch_examples[: example_limit * 10],
            "uncertain_messages": uncertain_examples[: example_limit * 10],
            "structure_candidates": dict(structure_examples),
        },
        "known_limitations": [
            "This is a deterministic script/lexical heuristic, not semantic language identification.",
            "English loanwords and technical terms in Devanagari text do not alone cause a mixed label; real code-switching may still be missed.",
            "Romanized Nepali spelling varies widely. Ambiguous Latin-only messages remain uncertain, but transliterations may still be misclassified.",
            "Translation-task detection and target-language extraction use explicit lexical/script patterns; implicit requests can be missed.",
            "Language mismatch, broken translation, generic-answer, incomplete-answer, prompt-echo, and nonsensical-text findings are candidates for review, not verified defects.",
            "No heuristic here assesses factual correctness, Nepali fluency, safety, or translation quality semantically.",
            "SimHash candidates use sampled word trigrams and a bounded search. High-frequency buckets are skipped and the search may be truncated; reported near duplicates are not exhaustive or verified.",
            "Supervised assistant-token totals count GPT-2 BPE assistant content tokens plus the final EOT label when the structurally usable conversation ends with an assistant message. Malformed or empty-message records are excluded from this token total.",
        ],
        "manual_review_priorities": [
            "Review malformed JSON/message structures, empty messages, U+FFFD/control characters, and standalone nan markers first.",
            "Review explicit translation tasks whose assistant language conflicts with the requested target; inspect meaning manually.",
            "Review high-confidence user/assistant language mismatch candidates after checking system/user language instructions.",
            "Review uncertain Latin-only messages for Romanized Nepali versus English; do not relabel based only on these heuristics.",
            "Review exact and near-duplicate candidates in pairs before any future deduplication decision.",
            "Review repeated/generic, very short/long, prompt-echo, and incomplete-response candidates as quality signals, not automatic exclusions.",
        ],
        "outputs": {
            "json": "dataset_audit.json",
            "markdown": "dataset_audit.md",
            "review_jsonl": "review_examples.jsonl",
        },
    }
    return report, review_entries


def write_reports(
    report: dict[str, Any],
    review_entries: list[dict[str, Any]],
    split_paths: dict[str, str | Path],
    output_dir: str | Path,
) -> tuple[Path, Path, Path]:
    destination = Path(output_dir)
    resolved_destination = destination.resolve()
    for path in split_paths.values():
        source_parent = Path(path).resolve().parent
        if (
            resolved_destination == source_parent
            or source_parent in resolved_destination.parents
        ):
            raise ValueError("Audit reports must be written outside dataset directories.")
    output_files = (
        destination / "dataset_audit.json",
        destination / "dataset_audit.md",
        destination / "review_examples.jsonl",
    )
    existing = [path for path in output_files if path.exists()]
    if existing:
        raise FileExistsError(
            "Refusing to overwrite existing audit report(s): "
            + ", ".join(str(path) for path in existing)
        )
    destination.mkdir(parents=True, exist_ok=True)

    json_path, markdown_path, review_path = output_files
    json_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    markdown_path.write_text(_render_markdown(report), encoding="utf-8")

    review_map = {
        (entry["split"], entry["line_number"]): entry
        for entry in review_entries
    }
    with review_path.open("w", encoding="utf-8", newline="\n") as review_file:
        for split, path in split_paths.items():
            with Path(path).open("r", encoding="utf-8") as source:
                for line_number, raw_line in enumerate(source, start=1):
                    entry = review_map.get((split, line_number))
                    if entry is None:
                        continue
                    output_entry = dict(entry)
                    try:
                        output_entry["record"] = json.loads(raw_line)
                    except json.JSONDecodeError:
                        output_entry["raw_excerpt"] = raw_line[:500]
                    review_file.write(
                        json.dumps(output_entry, ensure_ascii=False) + "\n"
                    )
    return json_path, markdown_path, review_path


def _markdown_table(headers: list[str], rows: list[list[Any]]) -> list[str]:
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in rows:
        cells = [str(value).replace("|", "\\|").replace("\n", " ") for value in row]
        lines.append("| " + " | ".join(cells) + " |")
    return lines


def _render_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# Bilingual SFT Dataset Audit v2",
        "",
        f"Generated: {report['generated_at_utc']}",
        "",
        "## Dataset totals",
        "",
    ]
    totals = report["dataset_totals"]
    lines += _markdown_table(
        ["Split", "Records", "Parsed", "Malformed", "SFT-usable"],
        [
            [
                split,
                values["records"],
                values["parsed_records"],
                values["malformed_records"],
                values["structurally_usable_for_sft"],
            ]
            for split, values in totals["by_split"].items()
        ]
        + [[
            "Overall",
            totals["total_records"],
            totals["total_parsed_records"],
            totals["total_malformed_records"],
            totals["structurally_usable_for_sft"],
        ]],
    )
    lines += [
        "",
        "Source SHA-256 values:",
        "",
    ]
    lines.extend(
        f"- `{split}`: `{values['sha256']}`"
        for split, values in report["source_files"].items()
    )
    language = report["language_diagnostics"]
    lines += ["", "## Message language distribution", ""]
    for split, distributions in language["message_distributions"].items():
        lines += [f"### {split}", ""]
        for role in ("user", "assistant"):
            lines += [f"**{role.title()} messages**", ""]
            lines += _markdown_table(
                ["Heuristic class", "Count", "Percent"],
                [
                    [label, values["count"], f"{values['percentage']:.2f}%"]
                    for label, values in distributions[role].items()
                ],
            )
            lines.append("")

    lines += ["## Conversation language distribution", ""]
    lines += _markdown_table(
        ["Split", "Class", "Count", "Percent"],
        [
            [split, label, values["count"], f"{values['percentage']:.2f}%"]
            for split, values in language["conversation_distributions"].items()
            for label, values in values.items()
        ],
    )
    lines += ["", "## Assistant supervised-token distribution", ""]
    lines += _markdown_table(
        ["Split", "Class", "Tokens", "Percent"],
        [
            [
                split,
                label,
                token_report["total_supervised_tokens_by_language"].get(label, 0),
                f"{token_report['language_percentages'][label]['percentage']:.2f}%",
            ]
            for split, token_report in language["assistant_token_distribution"].items()
            for label in LANGUAGE_LABELS
        ],
    )
    lines += [
        "",
        "Supervised totals include assistant-content GPT-2 BPE tokens and the closing EOT label where the usable conversation ends with an assistant message.",
        "",
        "## Language comparisons and candidates",
        "",
        f"- Language mismatch candidates: **{language['language_mismatch_candidates']['count']:,}** paired messages across **{language['language_mismatch_candidates']['unique_flagged_conversations']:,}** conversations.",
        f"- Translation-task candidates: **{language['translation_task_candidates']['user_messages']:,}** user messages across **{language['translation_task_candidates']['unique_flagged_conversations']:,}** conversations.",
        f"- Possible broken translations by target-language heuristic: **{language['translation_task_candidates']['broken_translation_candidates']:,}**.",
        f"- Uncertain messages: **{language['uncertain_message_count']:,}**; uncertain conversations: **{language['uncertain_conversation_count']:,}**.",
        "- Translation-task user/assistant pairs are excluded from ordinary language-mismatch counts.",
        "",
        "### Existing metadata labels (not used as language ground truth)",
        "",
    ]
    lines += _markdown_table(
        ["Split", "Metadata label", "Count", "Percent"],
        [
            [split, label, values["count"], f"{values['percentage']:.2f}%"]
            for split, values in language["existing_metadata_language_categories"].items()
            for label, values in values.items()
        ],
    )
    lines += ["", "## Structure and duplicate candidates", ""]
    lines += _markdown_table(
        ["Split", "Metric", "Count"],
        [
            [split, metric, count]
            for split, metrics in report["structure_audit"]["counts_by_split"].items()
            for metric, count in sorted(metrics.items())
        ],
    )
    duplicates = report["structure_audit"]
    lines += [
        "",
        f"- Exact duplicate groups: **{duplicates['exact_duplicate_candidates']['groups']:,}**; extra duplicate records: **{duplicates['exact_duplicate_candidates']['duplicate_records_beyond_first']:,}**.",
        f"- Case/whitespace-normalized near-duplicate pairs: **{duplicates['near_duplicate_candidates']['case_whitespace_normalized_candidate_pairs']:,}**.",
        f"- SimHash near-duplicate candidate pairs: **{duplicates['near_duplicate_candidates']['simhash_candidate_pairs']:,}**.",
        f"- Repeated assistant-response groups (at least twice): **{duplicates['repeated_assistant_responses']['response_groups_repeated_at_least_twice']:,}**; extra repeated instances: **{duplicates['repeated_assistant_responses']['repeated_instances_beyond_first']:,}**.",
        "",
        "## Response-quality heuristic flags",
        "",
    ]
    quality_counts = report["response_quality"]["heuristic_flag_counts_by_reason"]
    lines += _markdown_table(
        ["Candidate reason", "Conversations flagged"],
        [[reason, count] for reason, count in quality_counts.items()],
    )
    marker_rows = []
    marker_totals = Counter()
    for split, roles in report["response_quality"][
        "dataset_marker_message_counts_by_split"
    ].items():
        for role, counts in roles.items():
            for marker, count in counts.items():
                marker_rows.append([split, role, marker, count])
                marker_totals[(role, marker)] += count
    marker_rows.extend(
        ["Overall", role, marker, count]
        for (role, marker), count in sorted(marker_totals.items())
    )
    lines += [
        "",
        "### Dataset marker counts by message role",
        "",
    ]
    lines += _markdown_table(
        ["Split", "Role", "Marker", "Messages"],
        marker_rows,
    )
    lines += ["", "## Representative uncertain examples", ""]
    for example in language["uncertain_examples"][:10]:
        excerpt = example["text"].replace("\n", " ").replace("`", "'")
        lines.append(
            f"- `{example['split']}` ID `{example['conversation_id']}` "
            f"({example['role']}): “{excerpt}”"
        )
    lines += ["", "## Known limitations", ""]
    lines.extend(f"- {limitation}" for limitation in report["known_limitations"])
    lines += ["", "## Manual review priorities", ""]
    lines.extend(
        f"{index}. {priority}"
        for index, priority in enumerate(report["manual_review_priorities"], start=1)
    )
    lines += [
        "",
        "No examples were removed, duplicated, relabeled, or edited. All automatic flags are candidates for human review, not verified quality errors.",
        "",
        f"Review rows with original records: `{report['outputs']['review_jsonl']}`.",
        "",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> dict[str, Any]:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--train-path",
        type=Path,
        default=Path("data/bilingual_sft/train.jsonl"),
    )
    parser.add_argument(
        "--validation-path",
        type=Path,
        default=Path("data/bilingual_sft/validation.jsonl"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/dataset_audit_v2"),
    )
    parser.add_argument("--example-limit", type=int, default=EXAMPLE_LIMIT)
    args = parser.parse_args(argv)
    split_paths = {
        "train": args.train_path,
        "validation": args.validation_path,
    }
    report, review_entries = analyze_splits(
        split_paths,
        example_limit=args.example_limit,
    )
    output_paths = write_reports(
        report,
        review_entries,
        split_paths,
        args.output_dir,
    )
    report["outputs"]["absolute_paths"] = {
        "json": str(output_paths[0].resolve()),
        "markdown": str(output_paths[1].resolve()),
        "review_jsonl": str(output_paths[2].resolve()),
    }
    output_paths[0].write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "output_dir": str(args.output_dir),
                "records": report["dataset_totals"]["total_records"],
                "uncertain_messages": report["language_diagnostics"]["uncertain_message_count"],
                "language_mismatch_candidates": report["language_diagnostics"]["language_mismatch_candidates"]["count"],
                "flagged_conversations": report["review"]["flagged_conversations"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return report


if __name__ == "__main__":
    main()
