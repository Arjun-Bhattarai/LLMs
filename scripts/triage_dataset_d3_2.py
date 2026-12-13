"""Generate non-decisional, traceable Stage D3.2 review-triage reports."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sqlite3
import sys
import tempfile
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

import dataset_review_d2 as d2  # noqa: E402
import review_dataset_d3_1 as d3_1  # noqa: E402
from audit_bilingual_sft import LANGUAGE_LABELS  # noqa: E402

DEFAULT_QUEUE_DIR = ROOT / "results" / "dataset_review_d2"
DEFAULT_D3_DIR = ROOT / "data" / "experiments" / "stage_d3"
DEFAULT_SESSION_DIR = ROOT / "results" / "stage_d3_1_human_review"
DEFAULT_AUDIT_DIR = ROOT / "results" / "dataset_audit_v2"
DEFAULT_OUTPUT_DIR = ROOT / "results" / "stage_d3_2_triage_review_ready"
UNFLAGGED_SAMPLE_SIZE = 100
UNFLAGGED_SEED = 1729

QUEUE_FILES = {
    "language_mismatch": "language_mismatch_candidates.jsonl",
    "translation": "broken_translation_candidates.jsonl",
    "structural_quality": "structural_quality_candidates.jsonl",
}

FLAG_GUIDANCE = {
    "language_mismatch_candidate": (
        "Compare the system instruction and explicit user request with the assistant's "
        "full response; the B1 language label is only a heuristic."
    ),
    "possible_broken_translation": (
        "Check the requested source and target languages, target script, and whether the "
        "answer preserves the source meaning."
    ),
    "possible_prompt_echo": (
        "Check whether the assistant answers the request or merely repeats the prompt."
    ),
    "possible_incomplete_answer": (
        "Check whether the answer ends abruptly or omits a requested part."
    ),
    "possible_nonsensical_or_corrupted_text": (
        "Inspect for corrupted or incoherent text; this marker is not itself proof."
    ),
    "unicode_replacement_character": (
        "Check whether the replacement character represents actual text damage or is "
        "intentional content."
    ),
    "standalone_nan_marker": (
        "Check whether the standalone marker is accidental source noise or meaningful "
        "conversation content."
    ),
    "possible_repetitive_or_nonsensical_pattern": (
        "Inspect the complete response for repetition and relevance; repetition alone "
        "does not establish that it should be excluded."
    ),
    "repeated_assistant_response_candidate": (
        "Compare the response with other occurrences and determine whether repetition is "
        "appropriate in context."
    ),
    "suspiciously_generic_response_candidate": (
        "Check whether the answer addresses the specific user request."
    ),
    "extremely_long_response_candidate": (
        "Check whether the response remains relevant, complete, and non-repetitive."
    ),
    "unusually_short_response_candidate": (
        "Check whether the response is sufficient for the request."
    ),
    "conversation_ends_with_user": (
        "Check whether the conversation is incomplete or follows a valid turn boundary."
    ),
    "adjacent_assistant_messages": (
        "Check whether adjacent assistant messages are valid in this conversation format."
    ),
    "adjacent_user_messages": (
        "Check whether adjacent user messages are valid in this conversation format."
    ),
    "missing_system_message": (
        "Review the conversation without assuming a system instruction was required."
    ),
    "control_character_candidate": (
        "Check whether control characters damage readability or meaning."
    ),
    "exact_duplicate_candidate": (
        "Compare the complete records before deciding whether duplication is harmful."
    ),
    "near_duplicate_candidate": (
        "Compare the records side by side; similarity is a candidate signal, not proof "
        "that one should be removed."
    ),
}

HIGH_PRIORITY_FLAGS = {
    "possible_broken_translation",
    "possible_prompt_echo",
    "possible_incomplete_answer",
    "possible_nonsensical_or_corrupted_text",
    "unicode_replacement_character",
    "standalone_nan_marker",
    "conversation_ends_with_user",
    "adjacent_assistant_messages",
    "adjacent_user_messages",
    "control_character_candidate",
    "language_mismatch_candidate",
}
MEDIUM_PRIORITY_FLAGS = {
    "repeated_assistant_response_candidate",
    "suspiciously_generic_response_candidate",
    "extremely_long_response_candidate",
    "unusually_short_response_candidate",
    "possible_repetitive_or_nonsensical_pattern",
    "exact_duplicate_candidate",
    "near_duplicate_candidate",
    "missing_system_message",
}
PRIMARY_FLAG_ORDER = (
    "possible_broken_translation",
    "language_mismatch_candidate",
    "unicode_replacement_character",
    "possible_nonsensical_or_corrupted_text",
    "possible_incomplete_answer",
    "possible_prompt_echo",
    "standalone_nan_marker",
    "conversation_ends_with_user",
    "adjacent_assistant_messages",
    "adjacent_user_messages",
    "control_character_candidate",
    "possible_repetitive_or_nonsensical_pattern",
    "repeated_assistant_response_candidate",
    "suspiciously_generic_response_candidate",
    "extremely_long_response_candidate",
    "unusually_short_response_candidate",
    "exact_duplicate_candidate",
    "near_duplicate_candidate",
    "missing_system_message",
)


class TriageError(ValueError):
    """Raised when an input or output violates the non-destructive triage contract."""


def _resolve(path: str | Path) -> Path:
    value = Path(path)
    return (ROOT / value).resolve() if not value.is_absolute() else value.resolve()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def _iter_jsonl(path: Path) -> Iterator[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise TriageError(f"Malformed JSONL at {path}:{line_number}") from exc
            if not isinstance(row, dict):
                raise TriageError(f"Expected an object at {path}:{line_number}")
            yield row


def _source_dataset(row: dict[str, Any]) -> str:
    metadata = row.get("original_metadata")
    if not isinstance(metadata, dict):
        record = row.get("record")
        metadata = record.get("metadata") if isinstance(record, dict) else None
    if isinstance(metadata, dict):
        for key in ("source_dataset", "dataset", "dataset_name", "source"):
            value = metadata.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()
    return row.get("source_file", "unknown")


def _labels_by_role(row: dict[str, Any]) -> dict[str, list[str]]:
    output = {"user": set(), "assistant": set()}
    labels = row.get("heuristic_message_language_labels", [])
    for label in labels if isinstance(labels, list) else []:
        if (
            isinstance(label, dict)
            and label.get("role") in output
            and label.get("label") in LANGUAGE_LABELS
        ):
            output[label["role"]].add(label["label"])
    return {role: sorted(values) for role, values in output.items()}


def _primary_flag(flags: set[str]) -> str:
    for flag in PRIMARY_FLAG_ORDER:
        if flag in flags:
            return flag
    return "unflagged_sample"


def _priority(flags: set[str]) -> tuple[str, str, str]:
    if flags & HIGH_PRIORITY_FLAGS:
        return "high", "1", "At least one high-impact review signal is present."
    if flags & MEDIUM_PRIORITY_FLAGS:
        return "medium", "2", "A quality or duplication signal needs contextual review."
    return "low", "3", "No high-impact audit signal is present."


def assess_candidate(
    row: dict[str, Any],
    flags: set[str] | None = None,
    baseline_decision: dict[str, Any] | None = None,
    human_event: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Attach cautious, non-decisional guidance to a complete source record."""
    audit_flags = set(flags if flags is not None else row.get("reasons", []))
    labels = _labels_by_role(row)
    priority, priority_rank, priority_reason = _priority(audit_flags)
    primary = _primary_flag(audit_flags)
    guidance = [
        FLAG_GUIDANCE[flag]
        for flag in sorted(audit_flags)
        if flag in FLAG_GUIDANCE
    ]
    if not guidance:
        guidance = [
            "This record was sampled from the unflagged pool. Absence of an audit flag "
            "does not establish quality or approve it."
        ]
    record = row.get("record", {})
    messages = record.get("messages", []) if isinstance(record, dict) else []
    system_instructions = [
        message.get("content", "")
        for message in messages
        if isinstance(message, dict) and message.get("role") == "system"
    ] if isinstance(messages, list) else []
    user_messages = [
        message.get("content", "")
        for message in messages
        if isinstance(message, dict) and message.get("role") == "user"
    ] if isinstance(messages, list) else []
    assistant_responses = [
        message.get("content", "")
        for message in messages
        if isinstance(message, dict) and message.get("role") == "assistant"
    ] if isinstance(messages, list) else []
    signal_confidence = (
        "high" if audit_flags & HIGH_PRIORITY_FLAGS
        else "medium" if audit_flags & MEDIUM_PRIORITY_FLAGS
        else "low"
    )
    existing = baseline_decision or {"decision": None, "reason": None}
    human_status = (
        {
            "decision": human_event["decision"],
            "reason": human_event["reason"],
            "timestamp_utc": human_event["timestamp_utc"],
        }
        if human_event else None
    )
    return {
        "stable_conversation_id": row["stable_conversation_id"],
        "conversation_id": row.get("conversation_id"),
        "split": row.get("split"),
        "source_file": row.get("source_file"),
        "source_line_number": row.get("line_number"),
        "source_dataset": _source_dataset(row),
        "original_language_metadata": row.get("original_metadata"),
        "system_instructions": system_instructions,
        "user_requests": user_messages,
        "assistant_responses": assistant_responses,
        "record": record,
        "heuristic_message_language_labels": row.get(
            "heuristic_message_language_labels", []
        ),
        "language_categories_by_role": labels,
        "audit_flags": sorted(audit_flags),
        "candidate_queues": sorted(row.get("_queues", [])),
        "pattern_group": row.get("_pattern_group"),
        "baseline_d3_decision": existing["decision"],
        "baseline_d3_reason": existing["reason"],
        "d3_1_human_decision": human_status,
        "triage_assessment": {
            "summary": (
                f"Review signal: {primary}. Compare system instructions, user requests, "
                "and all assistant turns before deciding."
            ),
            "review_questions": guidance,
            "semantic_quality_verified": False,
            "decision_recommendation": None,
        },
        "confidence": {
            "level": signal_confidence,
            "scope": "confidence in the presence of a review signal only, not response correctness",
            "semantic_confidence": "not_assessed",
        },
        "human_review_priority": priority,
        "priority_sort_rank": priority_rank,
        "priority_rationale": priority_reason,
        "human_review_required": not bool(human_status),
    }


def pattern_group(row: dict[str, Any], flags: set[str]) -> tuple[str, dict[str, Any]]:
    labels = _labels_by_role(row)
    messages = row.get("record", {}).get("messages", [])
    system = [
        str(item.get("content", "")).strip().casefold()
        for item in messages
        if isinstance(messages, list)
        and isinstance(item, dict)
        and item.get("role") == "system"
    ] if isinstance(messages, list) else []
    system_signature = hashlib.sha256(
        json.dumps(system, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    ).hexdigest()[:10]
    primary = _primary_flag(flags)
    pattern = {
        "primary_review_signal": primary,
        "source_dataset": _source_dataset(row),
        "split": row.get("split"),
        "system_instruction_signature": system_signature,
        "user_language_heuristics": labels["user"],
        "assistant_language_heuristics": labels["assistant"],
    }
    key = json.dumps(pattern, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    group_id = hashlib.sha256(key.encode("utf-8")).hexdigest()[:16]
    return group_id, pattern


def _merge_queues(database: sqlite3.Connection, queue_dir: Path) -> dict[str, set[str]]:
    queue_ids: dict[str, set[str]] = {name: set() for name in QUEUE_FILES}
    database.execute(
        """CREATE TABLE candidates (
            stable_id TEXT PRIMARY KEY,
            payload TEXT NOT NULL,
            queues TEXT NOT NULL,
            flags TEXT NOT NULL,
            response_hashes TEXT NOT NULL,
            group_id TEXT,
            pattern_json TEXT,
            priority TEXT,
            priority_rank TEXT
        )"""
    )
    for queue_name, filename in QUEUE_FILES.items():
        seen = set()
        for row in _iter_jsonl(queue_dir / filename):
            sid = row.get("stable_conversation_id")
            if not isinstance(sid, str) or not sid:
                raise TriageError(f"Missing stable key in {filename}")
            if sid in seen:
                raise TriageError(f"Duplicate stable key in {filename}: {sid}")
            seen.add(sid)
            queue_ids[queue_name].add(sid)
            if not isinstance(row.get("record"), dict):
                raise TriageError(f"Missing original record for {sid}")
            row.setdefault("_queues", [])
            row["_queues"] = [queue_name]
            flags = set(row.get("reasons", []))
            response_hashes = set(row.get("normalized_assistant_response_hashes", []))
            existing = database.execute(
                "SELECT payload, queues, flags, response_hashes FROM candidates WHERE stable_id=?",
                (sid,),
            ).fetchone()
            if existing is None:
                database.execute(
                    "INSERT INTO candidates VALUES (?, ?, ?, ?, ?, NULL, NULL, NULL, NULL)",
                    (
                        sid,
                        json.dumps(row, ensure_ascii=False, sort_keys=True),
                        json.dumps([queue_name]),
                        json.dumps(sorted(flags)),
                        json.dumps(sorted(response_hashes)),
                    ),
                )
            else:
                previous = json.loads(existing[0])
                if previous.get("record") != row.get("record"):
                    raise TriageError(f"Queue copies disagree on original record {sid}")
                queues = set(json.loads(existing[1])) | {queue_name}
                flags.update(json.loads(existing[2]))
                response_hashes.update(json.loads(existing[3]))
                database.execute(
                    "UPDATE candidates SET queues=?, flags=?, response_hashes=? WHERE stable_id=?",
                    (
                        json.dumps(sorted(queues)),
                        json.dumps(sorted(flags)),
                        json.dumps(sorted(response_hashes)),
                        sid,
                    ),
                )
    database.commit()
    return queue_ids


def _insert_unflagged_sample(
    database: sqlite3.Connection,
    queue_ids: dict[str, set[str]],
    session: dict[str, Any],
    size: int,
    seed: int,
) -> list[str]:
    sample = d3_1.select_batch(
        session,
        group="unflagged",
        limit=size,
        status="remaining",
        seed=seed,
    )
    sample_ids = []
    for row in sample:
        sid = row["stable_conversation_id"]
        if any(sid in ids for ids in queue_ids.values()):
            raise TriageError(f"Unflagged sample overlaps a flagged queue: {sid}")
        row["_queues"] = ["unflagged_sample"]
        payload = json.dumps(row, ensure_ascii=False, sort_keys=True)
        database.execute(
            "INSERT INTO candidates VALUES (?, ?, ?, ?, ?, NULL, NULL, NULL, NULL)",
            (sid, payload, '["unflagged_sample"]', "[]", "[]"),
        )
        sample_ids.append(sid)
    database.commit()
    return sample_ids


def _load_translation_d3_notes(
    d3_dir: Path,
    translation_ids: set[str],
) -> dict[str, dict[str, Any]]:
    path = d3_dir / "review_decisions.jsonl"
    if not path.is_file() or not translation_ids:
        return {}
    notes = {}
    for row in _iter_jsonl(path):
        sid = row.get("stable_conversation_id")
        if sid in translation_ids:
            notes[sid] = {
                "decision": row.get("decision"),
                "reason": row.get("reason"),
                "issue_category": row.get("issue_category"),
                "confidence": row.get("confidence"),
                "human_verification_required": row.get("human_verification_required"),
                "note": "Existing Stage D3 AI triage, not a human decision.",
            }
    return notes


def _append_jsonl(stream: Any, row: dict[str, Any]) -> None:
    stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def _group_summary_update(
    groups: dict[str, dict[str, Any]],
    assessment: dict[str, Any],
) -> None:
    group_id = assessment["pattern_group"]["id"]
    group = groups.setdefault(group_id, {
        "group_id": group_id,
        "pattern": assessment["pattern_group"]["fields"],
        "count": 0,
        "baseline_status_counts": Counter(),
        "human_review_pending": 0,
        "representative_records": [],
        "group_is_semantic_equivalence": False,
    })
    group["count"] += 1
    group["baseline_status_counts"][
        assessment["baseline_d3_decision"] or "unreviewed"
    ] += 1
    if assessment["human_review_required"]:
        group["human_review_pending"] += 1
    if len(group["representative_records"]) < 3:
        group["representative_records"].append({
            "stable_conversation_id": assessment["stable_conversation_id"],
            "system_instructions": assessment["system_instructions"],
            "user_request_preview": [
                str(text)[:220] for text in assessment["user_requests"][:2]
            ],
            "assistant_response_preview": [
                str(text)[:220] for text in assessment["assistant_responses"][:2]
            ],
            "audit_flags": assessment["audit_flags"],
        })


def _protected_paths(
    queue_dir: Path,
    d3_dir: Path,
    session: dict[str, Any],
    audit_dir: Path,
) -> dict[str, Path]:
    paths = {
        "train": Path(session["config"]["inputs"]["train"]),
        "validation": Path(session["config"]["inputs"]["validation"]),
        "checkpoint_pretrained": ROOT / "kaggle_upload" / "checkpoints" / "gpt2_wikitext_1M.pt",
        "checkpoint_10k": ROOT / "checkpoints" / "gpt2_bilingual_sft_10k.pt",
        "checkpoint_100k": ROOT / "checkpoints" / "gpt2_bilingual_sft_100k.pt",
        "d3_manifest": d3_dir / "review_manifest.jsonl",
        "d3_decisions": d3_dir / "review_decisions.jsonl",
        "d3_1_history": session["directory"] / "decision_history.jsonl",
        "b1_audit": audit_dir / "dataset_audit.json",
    }
    for name, filename in QUEUE_FILES.items():
        paths[f"queue_{name}"] = queue_dir / filename
    return paths


def generate_triage_bundle(
    queue_dir: str | Path = DEFAULT_QUEUE_DIR,
    d3_dir: str | Path = DEFAULT_D3_DIR,
    session_dir: str | Path = DEFAULT_SESSION_DIR,
    audit_dir: str | Path = DEFAULT_AUDIT_DIR,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
    unflagged_sample_size: int = UNFLAGGED_SAMPLE_SIZE,
    unflagged_seed: int = UNFLAGGED_SEED,
) -> dict[str, Any]:
    queue_root = _resolve(queue_dir)
    d3_root = _resolve(d3_dir)
    audit_root = _resolve(audit_dir)
    destination = _resolve(output_dir)
    if destination.is_symlink():
        raise TriageError(f"Refusing output symlink: {destination}")
    if destination.exists():
        raise FileExistsError(f"Refusing to overwrite existing triage output: {destination}")
    if unflagged_sample_size < 0:
        raise TriageError("Unflagged sample size cannot be negative")

    session = d3_1.load_session(session_dir)
    protected = _protected_paths(queue_root, d3_root, session, audit_root)
    for path in protected.values():
        if not path.is_file():
            raise FileNotFoundError(f"Required protected input missing: {path}")
    before = {name: _sha256_file(path) for name, path in protected.items()}

    temporary_root = Path(tempfile.mkdtemp(prefix="d3_2_triage-"))
    database_path = temporary_root / "triage.sqlite3"
    destination.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=".d3_2-output-", dir=destination.parent))
    try:
        database = sqlite3.connect(database_path)
        queue_ids = _merge_queues(database, queue_root)
        sample_ids = _insert_unflagged_sample(
            database, queue_ids, session, unflagged_sample_size, unflagged_seed
        )
        candidate_ids = set().union(*queue_ids.values()) | set(sample_ids)
        translation_notes = _load_translation_d3_notes(
            d3_root, queue_ids["translation"]
        )
        groups: dict[str, dict[str, Any]] = {}
        coverage_by_split: dict[str, Counter[str]] = defaultdict(Counter)
        coverage_by_source: dict[str, Counter[str]] = defaultdict(Counter)
        coverage_by_flag: Counter[str] = Counter()
        baseline_status_counts: Counter[str] = Counter()
        human_status_counts: Counter[str] = Counter()
        current_pending = 0
        assessments_path = stage / "triage_assessments.jsonl"
        remaining_path = stage / "remaining_human_review_queue.jsonl"
        repeat_groups: dict[str, dict[str, Any]] = {}
        with assessments_path.open("w", encoding="utf-8", newline="\n") as all_out, \
                remaining_path.open("w", encoding="utf-8", newline="\n") as remaining_out:
            cursor = database.execute(
                "SELECT stable_id, payload, queues, flags, response_hashes FROM candidates"
            )
            for stable_id, payload, queues_json, flags_json, response_hashes_json in cursor:
                row = json.loads(payload)
                flags = set(json.loads(flags_json))
                row["_queues"] = json.loads(queues_json)
                baseline = session["current"][stable_id]
                human_event = session["latest_events"].get(stable_id)
                group_id, fields = pattern_group(row, flags)
                row["_pattern_group"] = {"id": group_id, "fields": fields}
                assessment = assess_candidate(row, flags, baseline, human_event)
                if stable_id in translation_notes:
                    assessment["existing_d3_ai_triage_note"] = translation_notes[stable_id]
                _append_jsonl(all_out, assessment)
                is_pending = human_event is None
                if is_pending:
                    _append_jsonl(remaining_out, assessment)
                    current_pending += 1
                _group_summary_update(groups, assessment)
                split = assessment["split"]
                source = assessment["source_dataset"]
                coverage_by_split[split][assessment["human_review_priority"]] += 1
                coverage_by_source[source][assessment["human_review_priority"]] += 1
                baseline_status_counts[baseline["decision"] or "unreviewed"] += 1
                if human_event:
                    human_status_counts[human_event["decision"]] += 1
                for flag in flags:
                    coverage_by_flag[flag] += 1
                for response_hash in json.loads(response_hashes_json):
                    group = repeat_groups.setdefault(response_hash, {
                        "response_hash": response_hash,
                        "candidate_records": 0,
                        "sample_record_keys": [],
                    })
                    group["candidate_records"] += 1
                    if len(group["sample_record_keys"]) < 5:
                        group["sample_record_keys"].append(stable_id)
        database.commit()

        group_rows = []
        for group in groups.values():
            group["baseline_status_counts"] = dict(group["baseline_status_counts"])
            group_rows.append(group)
        group_rows.sort(
            key=lambda row: (
                -row["count"],
                row["pattern"]["primary_review_signal"],
                row["group_id"],
            )
        )
        with (stage / "review_groups.jsonl").open("w", encoding="utf-8", newline="\n") as stream:
            for group in group_rows:
                _append_jsonl(stream, group)

        repeated_group_rows = sorted(
            repeat_groups.values(),
            key=lambda row: (-row["candidate_records"], row["response_hash"]),
        )
        with (stage / "repeated_response_groups.jsonl").open(
            "w", encoding="utf-8", newline="\n"
        ) as stream:
            for group in repeated_group_rows:
                _append_jsonl(stream, group)

        source_distribution_path = queue_root / "source_language_distribution.json"
        source_distribution = json.loads(source_distribution_path.read_text(encoding="utf-8"))
        audit_report = json.loads((audit_root / "dataset_audit.json").read_text(encoding="utf-8"))
        progress = d3_1.build_progress_report(session)
        candidate_human_events = {
            sid: event
            for sid, event in session["latest_events"].items()
            if sid in candidate_ids
        }
        progress["d3_1_session_total_candidates"] = progress["total_candidates"]
        progress["d3_2_triage_records"] = len(candidate_ids)
        progress["d3_2_unflagged_sample_records"] = len(sample_ids)
        progress["decisions_made_by_d3_2_triage"] = 0
        progress["scope"] = (
            "unique flagged records plus records in the saved representative "
            "unflagged sample"
        )
        progress["total_candidates"] = len(candidate_ids)
        progress["reviewed"] = len(candidate_human_events)
        progress["remaining"] = len(candidate_ids) - len(candidate_human_events)
        human_decision_counts = Counter({
            decision: 0 for decision in ("include", "exclude", "needs_review")
        })
        human_decision_counts.update(
            event["decision"] for event in candidate_human_events.values()
        )
        progress["human_decisions"] = dict(human_decision_counts)
        all_manifest_statuses = Counter(
            row["decision"] or "unreviewed" for row in session["baseline_rows"]
        )
        coverage = {
            "schema_version": 1,
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "source_records": len(session["baseline_rows"]),
            "queue_counts": {name: len(ids) for name, ids in queue_ids.items()},
            "unique_flagged_records": len(set().union(*queue_ids.values())),
            "overlaps": {
                "mismatch_and_translation": len(queue_ids["language_mismatch"] & queue_ids["translation"]),
                "mismatch_and_structural_quality": len(queue_ids["language_mismatch"] & queue_ids["structural_quality"]),
                "translation_and_structural_quality": len(queue_ids["translation"] & queue_ids["structural_quality"]),
                "all_three_queues": len(set.intersection(*queue_ids.values())),
            },
            "unflagged_sample": {
                "records": len(sample_ids),
                "seed": unflagged_seed,
                "method": "deterministic SHA-256-ranked sample from unflagged records still pending review",
            },
            "remaining_queue_records": current_pending,
            "unique_groups": len(group_rows),
            "baseline_decisions_over_all_source_records": dict(all_manifest_statuses),
            "candidate_baseline_statuses": dict(baseline_status_counts),
            "candidate_human_decisions_in_d3_1": dict(human_status_counts),
            "human_decisions_made_during_triage": 0,
            "counts_by_split_and_priority": {
                split: dict(counts) for split, counts in coverage_by_split.items()
            },
            "counts_by_source_dataset_and_priority": {
                source: dict(counts) for source, counts in coverage_by_source.items()
            },
            "counts_by_audit_flag": dict(coverage_by_flag),
            "all_queue_records_have_individual_stable_keys": True,
            "automated_decisions_made": 0,
            "validation_records_added_to_training": 0,
        }
        language_report = {
            "schema_version": 1,
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "source_assistant_token_distribution": source_distribution[
                "assistant_token_distribution"
            ],
            "source_supervised_tokens_by_category": audit_report["language_diagnostics"][
                "assistant_token_distribution"
            ]["train"],
            "d3_1_human_approved_training_records": progress[
                "explicitly_approved_training_records"
            ],
            "d3_1_human_approved_training_tokens": progress[
                "approved_training_assistant_supervised_tokens_by_heuristic_language"
            ],
            "heuristically_mixed_tokens_are_not_verified_mixed_data": True,
            "human_verified_language_labels_available": sum(
                len(row.get("assistant_message_language_reviews", []))
                for row in session["baseline_rows"]
            ),
            "language_categories": list(LANGUAGE_LABELS),
            "target_reference_percent": {
                "nepali_devanagari": 70,
                "english": 25,
                "nepali_english_mixed": 4,
                "romanized_nepali": 0.5,
                "uncertain_max": 0.5,
            },
            "note": (
                "B1 assistant-token labels are heuristic. D3.1 decisions are review status, "
                "not proof of language correctness or quality. No distribution is forced."
            ),
        }
        decision_stats = {
            "schema_version": 1,
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "baseline_d3_decisions": dict(all_manifest_statuses),
            "d3_1_human_decisions": {
                "include": human_status_counts["include"],
                "exclude": human_status_counts["exclude"],
                "needs_review": human_status_counts["needs_review"],
            },
            "triage_assessments_are_not_decisions": True,
            "no_decisions_changed_or_added": True,
        }
        readiness = {
            "schema_version": 1,
            "status": "blocked_pending_human_dataset_approval",
            "training_started": False,
            "evaluation_started": False,
            "checkpoint_loading_or_gpu_preflight_performed": False,
            "reason": (
                "No D3.1 human review decisions exist and the derived set has not been "
                "approved. Run the required readiness checks only after dataset approval."
            ),
            "planned_experiment_arms": [
                {"initialization": "10K SFT checkpoint", "successful_optimizer_updates": 300},
                {"initialization": "100K SFT checkpoint", "successful_optimizer_updates": 300},
            ],
            "launch_requires_explicit_user_approval": True,
        }
        config = {
            "schema_version": 1,
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "queue_sources": {
                name: str(queue_root / filename) for name, filename in QUEUE_FILES.items()
            },
            "baseline_manifest": str(d3_root / "review_manifest.jsonl"),
            "d3_1_session": str(session["directory"]),
            "unflagged_sample_size": len(sample_ids),
            "unflagged_seed": unflagged_seed,
            "assessment_method": (
                "B1 flags, existing D3 notes, source metadata, and language-label evidence "
                "are summarized into non-decisional review prompts. No model inference, "
                "semantic verification, approval, or rejection is performed."
            ),
        }
        (stage / "review_coverage.json").write_text(
            json.dumps(coverage, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        (stage / "language_quality_report.json").write_text(
            json.dumps(language_report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        (stage / "decision_statistics.json").write_text(
            json.dumps(decision_stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        (stage / "review_progress.json").write_text(
            json.dumps(progress, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        (stage / "training_readiness_report.json").write_text(
            json.dumps(readiness, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        (stage / "triage_config.json").write_text(
            json.dumps(config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )

        top_groups = group_rows[:12]
        markdown = [
            "# Stage D3.2 AI-assisted triage",
            "",
            f"Generated: {coverage['generated_at_utc']}",
            "",
            "## Coverage",
            "",
            f"- Source records: **{coverage['source_records']:,}**.",
            f"- Unique flagged records covered: **{coverage['unique_flagged_records']:,}**.",
            f"- Candidate rows in language-mismatch queue: **{coverage['queue_counts']['language_mismatch']:,}**.",
            f"- Candidate rows in translation queue: **{coverage['queue_counts']['translation']:,}**.",
            f"- Candidate rows in structural/quality queue: **{coverage['queue_counts']['structural_quality']:,}**.",
            f"- Unflagged deterministic sample: **{coverage['unflagged_sample']['records']:,}** (seed `{unflagged_seed}`).",
            f"- Remaining records in the human queue: **{coverage['remaining_queue_records']:,}**.",
            f"- New human or automated decisions: **0**.",
            "",
            "Queues overlap. Every record remains traceable by its composite key in `triage_assessments.jsonl`.",
            "Review groups organize shared signals and context; they do not establish semantic equivalence or justify bulk decisions.",
            "",
            "## Highest-volume review patterns",
            "",
            "| Count | Signal | Source | Split | Assistant language heuristic | Example key |",
            "|---:|---|---|---|---|---|",
        ]
        for group in top_groups:
            pattern = group["pattern"]
            examples = group["representative_records"]
            example_key = examples[0]["stable_conversation_id"] if examples else ""
            markdown.append(
                f"| {group['count']:,} | {pattern['primary_review_signal']} | "
                f"{pattern['source_dataset']} | {pattern['split']} | "
                f"{', '.join(pattern['assistant_language_heuristics']) or 'uncertain'} | "
                f"`{example_key}` |"
            )
        markdown.extend([
            "",
            "These are triage clusters, not approvals or exclusions. Detailed representative examples and all per-record messages are in `review_groups.jsonl` and `triage_assessments.jsonl`.",
            "",
            "## Language and decisions",
            "",
            "- Source token distribution is the existing B1 heuristic; it is not semantic ground truth.",
            "- No human D3.1 decisions existed at report time.",
            "- D3 baseline decisions remain unchanged. The single D3 include still requires human verification.",
            "- No final curation dataset was built; training readiness remains blocked.",
            "",
            "## Method and limitations",
            "",
            "The per-record assessment is a conservative review checklist derived from audit flags, source metadata, and B1 message-language labels. It does not evaluate factual correctness, Nepali grammar, translation accuracy, safety, or conversational quality. Confidence describes the presence of a triage signal only. No model checkpoint was loaded, no training or evaluation was run, and no dataset or checkpoint was modified.",
            "",
            "The unflagged sample is deterministic and useful for spot-checking, but is not claimed to represent the corpus. Heuristic mixed-language counts are not verified mixed examples.",
        ])
        (stage / "triage_summary.md").write_text(
            "\n".join(markdown) + "\n", encoding="utf-8"
        )

        after = {name: _sha256_file(path) for name, path in protected.items()}
        integrity = {
            "schema_version": 1,
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "protected_inputs_unchanged": before == after,
            "training_started": False,
            "evaluation_started": False,
            "files": [
                {
                    "name": name,
                    "path": str(path),
                    "sha256_before": before[name],
                    "sha256_after": after[name],
                    "unchanged": before[name] == after[name],
                }
                for name, path in protected.items()
            ],
        }
        if not integrity["protected_inputs_unchanged"]:
            raise TriageError("A protected input changed during triage; output not published")
        (stage / "integrity_report.json").write_text(
            json.dumps(integrity, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        database.close()
        os.replace(stage, destination)
    except Exception:
        if "database" in locals():
            database.close()
        import shutil
        shutil.rmtree(stage, ignore_errors=True)
        raise
    finally:
        import shutil
        shutil.rmtree(temporary_root, ignore_errors=True)

    return {
        "output_dir": str(destination),
        "unique_flagged_records": len(set().union(*queue_ids.values())),
        "unflagged_sample_records": len(sample_ids),
        "remaining_human_review_records": current_pending,
        "group_count": len(group_rows),
        "decisions_made": 0,
        "protected_inputs_unchanged": True,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--queue-dir", type=Path, default=DEFAULT_QUEUE_DIR)
    parser.add_argument("--d3-dir", type=Path, default=DEFAULT_D3_DIR)
    parser.add_argument("--session-dir", type=Path, default=DEFAULT_SESSION_DIR)
    parser.add_argument("--audit-dir", type=Path, default=DEFAULT_AUDIT_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--unflagged-sample-size", type=int, default=UNFLAGGED_SAMPLE_SIZE)
    parser.add_argument("--unflagged-seed", type=int, default=UNFLAGGED_SEED)
    args = parser.parse_args(argv)
    try:
        result = generate_triage_bundle(
            args.queue_dir,
            args.d3_dir,
            args.session_dir,
            args.audit_dir,
            args.output_dir,
            args.unflagged_sample_size,
            args.unflagged_seed,
        )
    except (TriageError, d3_1.HumanReviewError, d2.DatasetReviewError,
            FileNotFoundError, FileExistsError) as exc:
        parser.exit(2, f"error: {exc}\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
