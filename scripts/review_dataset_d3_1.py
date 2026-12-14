"""Human review workflow for Stage D3.1 bilingual SFT curation."""

from __future__ import annotations

import argparse
import hashlib
import heapq
import json
import os
import re
import sys
import tempfile
import uuid
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterator

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

import dataset_review_d2 as d2  # noqa: E402
from audit_bilingual_sft import LANGUAGE_LABELS, classify_message_language  # noqa: E402
from llm.preprocessing.bpe import GPT2Tokenizer  # noqa: E402

DEFAULT_QUEUE_DIR = ROOT / "results" / "dataset_review_d2"
DEFAULT_BASELINE_MANIFEST = ROOT / "data" / "experiments" / "stage_d3" / "review_manifest.jsonl"
DEFAULT_TRAIN = ROOT / "data" / "bilingual_sft" / "train.jsonl"
DEFAULT_VALIDATION = ROOT / "data" / "bilingual_sft" / "validation.jsonl"
DEFAULT_SESSION = ROOT / "results" / "stage_d3_1_human_review"
SESSION_SCHEMA_VERSION = 1
DECISIONS = {"include", "exclude", "needs_review"}
GROUP_FILES = {
    "mismatch": "language_mismatch_candidates.jsonl",
    "translations": "broken_translation_candidates.jsonl",
    "quality": "structural_quality_candidates.jsonl",
}
PRIORITY_GROUPS = ("mismatch", "translations", "quality", "unflagged")
# Flags that make a record a poor early-review candidate under nepali-first
# ordering. This is an ordering aid only: flagged records remain reviewable,
# and ordering never implies a quality judgment or a decision.
_HARD_FLAG_PENALTY = {
    "standalone_nan_marker",
    "unicode_replacement_character",
    "control_character_candidate",
    "possible_broken_translation",
    "conversation_ends_with_user",
    "adjacent_assistant_messages",
    "adjacent_user_messages",
    "possible_nonsensical_or_corrupted_text",
}
class HumanReviewError(ValueError):
    """Raised when review input or persisted session state is unsafe."""


def _resolve(path: str | Path) -> Path:
    value = Path(path)
    return (ROOT / value).resolve() if not value.is_absolute() else value.resolve()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _jsonl_rows(path: Path) -> Iterator[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise HumanReviewError(f"Malformed JSONL at {path}:{line_number}") from exc
            if not isinstance(row, dict):
                raise HumanReviewError(f"Expected an object at {path}:{line_number}")
            yield row


def _write_new_file(path: Path, content: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o666)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
    except Exception:
        if path.exists():
            path.unlink()
        raise


def _atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(prefix=".review-state-", dir=path.parent)
    temporary_path = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary_path, path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()


def _atomic_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    content = "".join(
        json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows
    ).encode("utf-8")
    descriptor, temporary_name = tempfile.mkstemp(prefix=".review-state-", dir=path.parent)
    temporary_path = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary_path, path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()


def _append_jsonl(path: Path, row: dict[str, Any]) -> None:
    encoded = (
        json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n"
    ).encode("utf-8")
    with path.open("ab") as stream:
        stream.write(encoded)
        stream.flush()
        os.fsync(stream.fileno())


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


def _assistant_language_categories(row: dict[str, Any]) -> list[str]:
    labels = row.get("heuristic_message_language_labels")
    if not isinstance(labels, list):
        record = row.get("record")
        messages = record.get("messages") if isinstance(record, dict) else None
        labels = []
        if isinstance(messages, list):
            for index, message in enumerate(messages):
                if isinstance(message, dict):
                    role = message.get("role")
                    text = message.get("content")
                    if role == "assistant" and isinstance(text, str):
                        label, _ = classify_message_language(text)
                        labels.append({"role": role, "label": label, "message_index": index})
    return sorted({
        item["label"]
        for item in labels
        if isinstance(item, dict)
        and item.get("role") == "assistant"
        and item.get("label") in LANGUAGE_LABELS
    })


def _metadata_matches(row: dict[str, Any], query: str | None) -> bool:
    if not query:
        return True
    return query.casefold() in _source_dataset(row).casefold()


def _validate_input_files(inputs: dict[str, str], expected_hashes: dict[str, str]) -> None:
    for key, raw_path in inputs.items():
        path = Path(raw_path)
        if not path.is_file():
            raise FileNotFoundError(f"Review input no longer exists: {path}")
        if _sha256_file(path) != expected_hashes.get(key):
            raise HumanReviewError(
                f"Review input changed since session initialization: {path}"
            )


def initialize_session(
    session_dir: str | Path = DEFAULT_SESSION,
    queue_dir: str | Path = DEFAULT_QUEUE_DIR,
    baseline_manifest: str | Path = DEFAULT_BASELINE_MANIFEST,
    train_path: str | Path = DEFAULT_TRAIN,
    validation_path: str | Path = DEFAULT_VALIDATION,
) -> Path:
    destination = _resolve(session_dir)
    if destination.is_symlink():
        raise HumanReviewError(f"Refusing to initialize through a symlink: {destination}")
    if destination.exists():
        raise FileExistsError(f"Session already exists; resume it instead: {destination}")

    queue_root = _resolve(queue_dir)
    manifest_path = _resolve(baseline_manifest)
    train = _resolve(train_path)
    validation = _resolve(validation_path)
    input_paths = {
        "baseline_manifest": str(manifest_path),
        "mismatch_queue": str(queue_root / GROUP_FILES["mismatch"]),
        "translation_queue": str(queue_root / GROUP_FILES["translations"]),
        "quality_queue": str(queue_root / GROUP_FILES["quality"]),
        "train": str(train),
        "validation": str(validation),
    }
    for path in input_paths.values():
        if not Path(path).is_file():
            raise FileNotFoundError(f"Required review input not found: {path}")

    baseline_rows = d2._read_manifest(manifest_path)
    if not baseline_rows:
        raise HumanReviewError("Baseline manifest is empty")
    baseline_by_id = {row["stable_conversation_id"]: row for row in baseline_rows}
    if len(baseline_by_id) != len(baseline_rows):
        raise HumanReviewError("Duplicate stable record keys in the baseline manifest")

    expected_source_hashes = {
        split: _sha256_file(path) for split, path in (("train", train), ("validation", validation))
    }
    for row in baseline_rows:
        if row["source_sha256"] != expected_source_hashes[row["split"]]:
            raise HumanReviewError(
                f"Source hash mismatch for {row['stable_conversation_id']}"
            )

    for protected in map(Path, input_paths.values()):
        try:
            destination.relative_to(protected.parent.resolve())
        except ValueError:
            continue
        raise HumanReviewError(
            f"Session directory must not be inside an input directory: {protected.parent}"
        )

    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.mkdir(parents=False, exist_ok=False)
    config = {
        "schema_version": SESSION_SCHEMA_VERSION,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "inputs": input_paths,
        "input_sha256": {
            key: _sha256_file(Path(path)) for key, path in input_paths.items()
        },
        "source_record_count": len(baseline_rows),
        "reviewer": "reviewer",
    }
    try:
        _write_new_file(
            destination / "session.json",
            (json.dumps(config, ensure_ascii=False, indent=2) + "\n").encode("utf-8"),
        )
        _write_new_file(destination / "decision_history.jsonl", b"")
        _write_new_file(destination / "sampled_unflagged.jsonl", b"")
        _write_new_file(
            destination / "active_batch.json",
            b'{"active": false, "schema_version": 1}\n',
        )
        session = load_session(destination)
        report = build_progress_report(session)
        _write_new_file(
            destination / "progress_initial.json",
            (json.dumps(report, ensure_ascii=False, indent=2) + "\n").encode("utf-8"),
        )
    except Exception:
        import shutil
        shutil.rmtree(destination, ignore_errors=True)
        raise
    return destination


def load_session(session_dir: str | Path) -> dict[str, Any]:
    directory = _resolve(session_dir)
    config_path = directory / "session.json"
    if not config_path.is_file():
        raise FileNotFoundError(f"Review session not initialized: {directory}")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if config.get("schema_version") != SESSION_SCHEMA_VERSION:
        raise HumanReviewError("Unsupported review session schema")
    _validate_input_files(config["inputs"], config["input_sha256"])

    baseline_rows = d2._read_manifest(Path(config["inputs"]["baseline_manifest"]))
    baseline_by_id = {row["stable_conversation_id"]: row for row in baseline_rows}
    if len(baseline_by_id) != len(baseline_rows):
        raise HumanReviewError("Duplicate stable record keys in baseline manifest")

    current = {
        key: {"decision": row["decision"], "reason": row["reason"]}
        for key, row in baseline_by_id.items()
    }
    events: list[dict[str, Any]] = []
    latest_events: dict[str, dict[str, Any]] = {}
    seen_event_ids = set()
    history_path = directory / "decision_history.jsonl"
    for event in _jsonl_rows(history_path):
        event_id = event.get("event_id")
        sid = event.get("stable_conversation_id")
        if not isinstance(event_id, str) or not event_id or event_id in seen_event_ids:
            raise HumanReviewError("Missing or duplicate review-history event ID")
        if sid not in baseline_by_id:
            raise HumanReviewError(f"Unknown record key in decision history: {sid}")
        if event.get("decision") not in DECISIONS:
            raise HumanReviewError(f"Invalid decision in history for {sid}")
        if not isinstance(event.get("reason"), str) or not event["reason"].strip():
            raise HumanReviewError(f"Missing decision reason in history for {sid}")
        previous = current[sid]
        if (
            event.get("previous_decision") != previous["decision"]
            or event.get("previous_reason") != previous["reason"]
        ):
            raise HumanReviewError(
                f"Decision history chain is inconsistent for {sid}"
            )
        if event.get("sequence") != len(events) + 1:
            raise HumanReviewError("Review-history sequence is not contiguous")
        current[sid] = {
            "decision": event["decision"],
            "reason": event["reason"],
        }
        latest_events[sid] = event
        seen_event_ids.add(event_id)
        events.append(event)

    return {
        "directory": directory,
        "config": config,
        "baseline_rows": baseline_rows,
        "baseline_by_id": baseline_by_id,
        "current": current,
        "events": events,
        "latest_events": latest_events,
        "history_sha256": _sha256_file(history_path),
    }


def save_decision(
    session: dict[str, Any],
    stable_id: str,
    decision: str,
    reason: str,
    reviewer: str = "reviewer",
    allow_replace: bool = False,
) -> dict[str, Any]:
    if decision not in DECISIONS:
        raise HumanReviewError(f"Invalid decision: {decision}")
    if not isinstance(reason, str) or not reason.strip():
        raise HumanReviewError("A non-empty reason is required for every decision")
    if not isinstance(reviewer, str) or not reviewer.strip():
        raise HumanReviewError("Reviewer name cannot be empty")
    if stable_id not in session["baseline_by_id"]:
        raise HumanReviewError(f"Unknown stable record key: {stable_id}")

    current = session["current"][stable_id]
    if current["decision"] is not None and not allow_replace:
        raise HumanReviewError(
            f"{stable_id} already has decision {current['decision']!r}; "
            "explicit replacement confirmation is required"
        )
    history_path = session["directory"] / "decision_history.jsonl"
    if _sha256_file(history_path) != session["history_sha256"]:
        raise HumanReviewError("Review history changed in another process; reload the session")

    manifest_row = session["baseline_by_id"][stable_id]
    event = {
        "event_id": str(uuid.uuid4()),
        "sequence": len(session["events"]) + 1,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "stable_conversation_id": stable_id,
        "split": manifest_row["split"],
        "source_file": manifest_row["source_file"],
        "previous_decision": current["decision"],
        "previous_reason": current["reason"],
        "decision": decision,
        "reason": reason.strip(),
        "reviewer": reviewer.strip(),
    }
    _append_jsonl(history_path, event)
    session["history_sha256"] = _sha256_file(history_path)
    session["events"].append(event)
    session["latest_events"][stable_id] = event
    session["current"][stable_id] = {
        "decision": decision,
        "reason": reason.strip(),
    }
    return event


def _status_matches(
    status: str,
    current: dict[str, Any],
    has_human_event: bool,
) -> bool:
    decision = current["decision"]
    if status == "pending":
        return not has_human_event and decision in (None, "needs_review")
    if status == "remaining":
        return not has_human_event
    if status == "reviewed":
        return has_human_event
    if status == "undecided":
        return decision is None
    if status in DECISIONS:
        return decision == status
    return status == "any"


def _matches_filters(
    row: dict[str, Any],
    session: dict[str, Any],
    split: str | None,
    language: str | None,
    audit_flags: list[str],
    status: str,
    source_dataset: str | None,
) -> bool:
    sid = row["stable_conversation_id"]
    manifest = session["baseline_by_id"][sid]
    if split and manifest["split"] != split:
        return False
    if language and language not in _assistant_language_categories(row):
        return False
    if audit_flags and not set(audit_flags).intersection(row.get("reasons", [])):
        return False
    if not _metadata_matches(row, source_dataset):
        return False
    return _status_matches(
        status,
        session["current"][sid],
        sid in session["latest_events"],
    )


def _queue_rows(session: dict[str, Any], group: str) -> Iterator[dict[str, Any]]:
    path_key = {
        "mismatch": "mismatch_queue",
        "translations": "translation_queue",
        "quality": "quality_queue",
    }[group]
    path = Path(session["config"]["inputs"][path_key])
    seen = set()
    for row in _jsonl_rows(path):
        sid = row.get("stable_conversation_id")
        if not isinstance(sid, str) or sid not in session["baseline_by_id"]:
            raise HumanReviewError(f"Queue contains unknown record key: {sid!r}")
        if sid in seen:
            raise HumanReviewError(f"Duplicate record key in {group} queue: {sid}")
        seen.add(sid)
        manifest = session["baseline_by_id"][sid]
        if (
            row.get("split") != manifest["split"]
            or row.get("line_number") != manifest["source_line_number"]
            or row.get("source_sha256") != manifest["source_sha256"]
            or row.get("conversation_id") != manifest["conversation_id"]
        ):
            raise HumanReviewError(f"Queue source identity mismatch for {sid}")
        if not isinstance(row.get("record"), dict):
            raise HumanReviewError(f"Queue row has no original record for {sid}")
        yield row


def _flagged_ids(session: dict[str, Any]) -> set[str]:
    result = set()
    for group in GROUP_FILES:
        for row in _queue_rows(session, group):
            result.add(row["stable_conversation_id"])
    return result


def _sampled_unflagged(session: dict[str, Any]) -> set[str]:
    path = session["directory"] / "sampled_unflagged.jsonl"
    return {
        row["stable_conversation_id"]
        for row in _jsonl_rows(path)
    }


def _nepali_first_key(row: dict[str, Any]) -> tuple[int, int, str]:
    """Deterministic ordering key for ``--order nepali-first`` (smaller is earlier).

    Tier order follows the dataset priorities: natural Nepali Devanagari,
    then genuine-looking code-switching candidates, Romanized Nepali,
    English, then uncertain. Records carrying hard corruption/structure
    flags are penalized (+10 tiers) so they surface later in a batch.
    Within a tier, more assistant turns come first. This is presentation
    ordering for human review only; it is not a quality score and never
    creates a decision.
    """
    categories = set(_assistant_language_categories(row))
    if "nepali_devanagari" in categories:
        tier = 0
    elif "nepali_english_mixed" in categories:
        tier = 1
    elif "romanized_nepali" in categories:
        tier = 2
    elif "english" in categories:
        tier = 3
    else:
        tier = 4
    if set(row.get("reasons", [])) & _HARD_FLAG_PENALTY:
        tier += 10
    record = row.get("record")
    messages = record.get("messages") if isinstance(record, dict) else None
    assistant_turns = (
        sum(
            1 for message in messages
            if isinstance(message, dict) and message.get("role") == "assistant"
        )
        if isinstance(messages, list) else 0
    )
    return (tier, -assistant_turns, row["stable_conversation_id"])


def _top_by_nepali_first(
    candidates: Iterator[dict[str, Any]], limit: int
) -> list[dict[str, Any]]:
    """Stream ``candidates`` keeping only the best ``limit`` by nepali-first key."""
    heap: list[tuple[int, int, int, dict[str, Any]]] = []
    counter = 0
    for row in candidates:
        tier, negative_turns, _sid = _nepali_first_key(row)
        entry = (-tier, -negative_turns, counter, row)
        counter += 1
        if len(heap) < limit:
            heapq.heappush(heap, entry)
            continue
        worst_tier, worst_turns = -heap[0][0], heap[0][1]
        if (tier, negative_turns) < (worst_tier, -worst_turns):
            heapq.heapreplace(heap, entry)
    return sorted((entry[3] for entry in heap), key=_nepali_first_key)


def _iter_unflagged_candidates(
    session: dict[str, Any],
    filters: dict[str, Any],
) -> Iterator[dict[str, Any]]:
    flagged = _flagged_ids(session)
    sampled = _sampled_unflagged(session)
    line_ids = {
        (row["split"], row["source_line_number"]): row["stable_conversation_id"]
        for row in session["baseline_rows"]
    }
    for split, key in (("train", "train"), ("validation", "validation")):
        if filters["split"] and filters["split"] != split:
            continue
        path = Path(session["config"]["inputs"][key])
        with path.open("r", encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, start=1):
                if not line.strip():
                    continue
                sid = line_ids.get((split, line_number))
                if sid is None:
                    raise HumanReviewError(f"Source row missing from manifest: {split}:{line_number}")
                if sid in flagged or sid in sampled:
                    continue
                if not _status_matches(
                    filters["status"],
                    session["current"][sid],
                    sid in session["latest_events"],
                ):
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise HumanReviewError(f"Malformed source JSON at {path}:{line_number}") from exc
                manifest = session["baseline_by_id"][sid]
                row = {
                    "stable_conversation_id": sid,
                    "split": split,
                    "line_number": line_number,
                    "source_file": manifest["source_file"],
                    "source_sha256": manifest["source_sha256"],
                    "conversation_id": manifest["conversation_id"],
                    "reasons": [],
                    "original_metadata": record.get("metadata"),
                    "heuristic_message_language_labels": d2._message_language_labels(record),
                    "record": record,
                }
                if not _matches_filters(
                    row,
                    session,
                    filters["split"],
                    filters["language"],
                    filters["audit_flags"],
                    filters["status"],
                    filters["source_dataset"],
                ):
                    continue
                yield row


def _iter_unflagged(
    session: dict[str, Any],
    limit: int,
    seed: int,
    filters: dict[str, Any],
    order: str = "file",
) -> list[dict[str, Any]]:
    if order == "nepali-first":
        return _top_by_nepali_first(_iter_unflagged_candidates(session, filters), limit)
    best: list[tuple[int, str, dict[str, Any]]] = []
    for row in _iter_unflagged_candidates(session, filters):
        sid = row["stable_conversation_id"]
        rank = int.from_bytes(
            hashlib.sha256(f"{seed}:{sid}".encode("utf-8")).digest(),
            "big",
        )
        item = (-rank, sid, row)
        if len(best) < limit:
            heapq.heappush(best, item)
        elif rank < -best[0][0]:
            heapq.heapreplace(best, item)
    return [item[2] for item in sorted(best, key=lambda value: (-value[0], value[1]))]


def select_batch(
    session: dict[str, Any],
    group: str = "priority",
    limit: int = 50,
    split: str | None = None,
    language: str | None = None,
    audit_flags: list[str] | None = None,
    status: str = "pending",
    source_dataset: str | None = None,
    seed: int = 1729,
    order: str = "file",
) -> list[dict[str, Any]]:
    if group not in {*PRIORITY_GROUPS, "priority", "all"}:
        raise HumanReviewError(f"Invalid review group: {group}")
    if order not in {"file", "nepali-first"}:
        raise HumanReviewError(f"Invalid batch order: {order}")
    if not 1 <= limit <= 100:
        raise HumanReviewError("Batch size must be between 1 and 100")
    if split not in (None, "train", "validation"):
        raise HumanReviewError(f"Invalid split: {split}")
    if language not in (None, *LANGUAGE_LABELS):
        raise HumanReviewError(f"Invalid language category: {language}")
    if status not in {"pending", "remaining", "reviewed", "undecided", *DECISIONS, "any"}:
        raise HumanReviewError(f"Invalid review status: {status}")
    flags = audit_flags or []
    filters = {
        "split": split,
        "language": language,
        "audit_flags": flags,
        "status": status,
        "source_dataset": source_dataset,
    }
    groups = PRIORITY_GROUPS if group in {"priority", "all"} else (group,)
    if order == "nepali-first":
        def _nepali_candidates() -> Iterator[dict[str, Any]]:
            seen_ids: set[str] = set()
            for current_group in groups:
                if current_group == "unflagged":
                    yield from _iter_unflagged_candidates(session, filters)
                    continue
                for row in _queue_rows(session, current_group):
                    sid = row["stable_conversation_id"]
                    if sid in seen_ids:
                        continue
                    seen_ids.add(sid)
                    if _matches_filters(
                        row, session, split, language, flags, status, source_dataset,
                    ):
                        yield row
        return _top_by_nepali_first(_nepali_candidates(), limit)
    selected = []
    seen = set()
    for current_group in groups:
        remaining = limit - len(selected)
        if remaining <= 0:
            break
        if current_group == "unflagged":
            selected.extend(_iter_unflagged(session, remaining, seed, filters))
            continue
        for row in _queue_rows(session, current_group):
            sid = row["stable_conversation_id"]
            if sid in seen:
                continue
            if _matches_filters(
                row,
                session,
                split,
                language,
                flags,
                status,
                source_dataset,
            ):
                selected.append(row)
                seen.add(sid)
                if len(selected) == limit:
                    break
    return selected


def _decision_provenance(session: dict[str, Any], sid: str) -> tuple[str, str]:
    """Label whose decision is currently shown: D3.1 human vs D3 AI baseline."""
    event = session["latest_events"].get(sid)
    if event is not None:
        return (
            "D3.1 HUMAN decision",
            f"reviewer={event.get('reviewer')}, timestamp_utc={event.get('timestamp_utc')}",
        )
    baseline = session["baseline_by_id"].get(sid, {})
    if baseline.get("decision") is not None:
        return (
            "D3 BASELINE (AI/heuristic suggestion, NOT a human decision)",
            "from the Stage D3 baseline manifest",
        )
    return ("undecided (no D3 baseline or human decision)", "")


def _render_record(row: dict[str, Any], session: dict[str, Any], emit: Callable[[str], None]) -> None:
    sid = row["stable_conversation_id"]
    manifest = session["baseline_by_id"][sid]
    current = session["current"][sid]
    labels = row.get("heuristic_message_language_labels", [])
    label_by_index = {
        item.get("message_index"): item.get("label")
        for item in labels
        if isinstance(item, dict)
    }
    emit("=" * 88)
    emit(f"Key: {sid}")
    emit(f"Conversation ID: {row.get('conversation_id')}")
    emit(f"Source dataset: {_source_dataset(row)}")
    emit(f"Split: {manifest['split'].upper()} (validation is never copied to training)")
    emit(f"Source file/line: {manifest['source_file']}:{manifest['source_line_number']}")
    emit("Heuristic assistant language labels (not ground truth): " +
         (", ".join(_assistant_language_categories(row)) or "uncertain/none"))
    emit("Audit flags: " + (", ".join(row.get("reasons", [])) or "none (unflagged sample)"))
    emit(f"Existing decision: {current['decision'] or 'undecided'}")
    provenance, provenance_detail = _decision_provenance(session, sid)
    emit(f"Decision source: {provenance}" + (f" ({provenance_detail})" if provenance_detail else ""))
    emit(f"Existing reason: {current['reason'] or '(none)'}")
    record = row.get("record", {})
    messages = record.get("messages", [])
    systems = [
        message.get("content", "")
        for message in messages
        if isinstance(message, dict) and message.get("role") == "system"
    ] if isinstance(messages, list) else []
    emit("System instructions:")
    emit("\n".join(systems) if systems else "(none)")
    emit("Complete conversation:")
    if isinstance(messages, list):
        for index, message in enumerate(messages):
            if not isinstance(message, dict):
                emit(f"[{index}] <malformed message>: {message!r}")
                continue
            role = message.get("role", "<missing role>")
            emit(f"[{index}] {role} [{label_by_index.get(index, 'unknown')}]:")
            emit(str(message.get("content", "")))
    emit(
        "Check the system instruction, user request, and answer together: Nepali/English "
        "quality, code-switching, translation direction/script, relevance/completeness, "
        "repetition, structure, conflicting instructions, and safety."
    )


def _read_active(session: dict[str, Any]) -> dict[str, Any]:
    return json.loads((session["directory"] / "active_batch.json").read_text(encoding="utf-8"))


def _write_active(session: dict[str, Any], active: dict[str, Any]) -> None:
    _atomic_json(session["directory"] / "active_batch.json", active)


def _mark_unflagged_sampled(session: dict[str, Any], rows: list[dict[str, Any]]) -> None:
    path = session["directory"] / "sampled_unflagged.jsonl"
    existing = list(_jsonl_rows(path))
    seen = {row["stable_conversation_id"] for row in existing}
    for row in rows:
        sid = row["stable_conversation_id"]
        if row.get("reasons") or sid in seen:
            continue
        existing.append({
            "stable_conversation_id": sid,
            "split": row["split"],
            "source_file": row["source_file"],
            "source_dataset": _source_dataset(row),
            "language_categories": _assistant_language_categories(row),
        })
        seen.add(sid)
    _atomic_jsonl(path, existing)


def begin_batch(
    session: dict[str, Any],
    rows: list[dict[str, Any]],
    group: str,
    filters: dict[str, Any],
) -> dict[str, Any]:
    old = _read_active(session)
    if old.get("active"):
        raise HumanReviewError("An active batch exists; resume it before starting another")
    active = {
        "schema_version": 1,
        "active": True,
        "group": group,
        "filters": filters,
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "start_event_count": len(session["events"]),
        "position": 0,
        "items": rows,
    }
    _write_active(session, active)
    _mark_unflagged_sampled(session, rows)
    return active


def _recover_active_position(active: dict[str, Any], session: dict[str, Any]) -> bool:
    changed = False
    completed_since_start = {
        event["stable_conversation_id"]
        for event in session["events"][active["start_event_count"]:]
    }
    while active["position"] < len(active["items"]):
        sid = active["items"][active["position"]]["stable_conversation_id"]
        if sid not in completed_since_start:
            break
        active["position"] += 1
        changed = True
    return changed


def review_active_batch(
    session: dict[str, Any],
    input_fn: Callable[[str], str] = input,
    emit: Callable[[str], None] = print,
    reviewer: str = "reviewer",
) -> dict[str, Any]:
    active = _read_active(session)
    if not active.get("active"):
        raise HumanReviewError("There is no interrupted batch to resume")
    if _recover_active_position(active, session):
        _write_active(session, active)

    while active["position"] < len(active["items"]):
        row = active["items"][active["position"]]
        sid = row["stable_conversation_id"]
        _render_record(row, session, emit)
        answer = input_fn("Decision [i=include/e=exclude/n=needs_review/s=skip/q=quit]: ").strip().lower()
        if answer == "q":
            _write_active(session, active)
            emit("Paused. Decisions are saved; resume with the session's resume command.")
            return active
        if answer == "s":
            active["position"] += 1
            _write_active(session, active)
            continue
        mapped = {"i": "include", "e": "exclude", "n": "needs_review"}
        if answer not in mapped:
            emit("Choose i, e, n, s, or q.")
            continue
        reason = ""
        while not reason.strip():
            reason = input_fn("Reason (required): ")
            if not reason.strip():
                emit("A non-empty reason is required.")
        previous = session["current"][sid]
        if previous["decision"] is not None:
            provenance_label, _detail = _decision_provenance(session, sid)
            confirm = input_fn(
                f"Current decision is {previous['decision']!r} ({provenance_label}). "
                "Replace it? [y/N]: "
            ).strip().lower()
            if confirm not in {"y", "yes"}:
                active["position"] += 1
                _write_active(session, active)
                emit("Kept the previous decision.")
                continue
            allow_replace = True
        else:
            allow_replace = False
        save_decision(
            session,
            sid,
            mapped[answer],
            reason,
            reviewer=reviewer,
            allow_replace=allow_replace,
        )
        active["position"] += 1
        _write_active(session, active)

    active.update(active=False, completed_at_utc=datetime.now(timezone.utc).isoformat())
    _write_active(session, active)
    emit(f"Batch complete: {len(active['items'])} records presented.")
    return active


def _candidate_info(session: dict[str, Any]) -> dict[str, dict[str, Any]]:
    info: dict[str, dict[str, Any]] = {}
    for group in GROUP_FILES:
        for row in _queue_rows(session, group):
            sid = row["stable_conversation_id"]
            entry = info.setdefault(sid, {
                "stable_conversation_id": sid,
                "split": row["split"],
                "source_file": row["source_file"],
                "source_dataset": _source_dataset(row),
                "flags": set(),
                "languages": set(),
            })
            entry["flags"].update(row.get("reasons", []))
            entry["languages"].update(_assistant_language_categories(row))
    for row in _jsonl_rows(session["directory"] / "sampled_unflagged.jsonl"):
        sid = row["stable_conversation_id"]
        info.setdefault(sid, {
            "stable_conversation_id": sid,
            "split": row["split"],
            "source_file": row["source_file"],
            "source_dataset": row["source_dataset"],
            "flags": set(),
            "languages": set(row["language_categories"]),
        })
    return info


def _load_records_for_token_count(
    session: dict[str, Any],
    split: str,
    stable_ids: set[str],
) -> Iterator[tuple[str, dict[str, Any]]]:
    if not stable_ids:
        return
    path = Path(session["config"]["inputs"][split])
    wanted_lines = {
        row["source_line_number"]: row["stable_conversation_id"]
        for row in session["baseline_rows"]
        if row["split"] == split and row["stable_conversation_id"] in stable_ids
    }
    with path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            sid = wanted_lines.get(line_number)
            if sid is None:
                continue
            yield sid, json.loads(line)


def build_progress_report(session: dict[str, Any]) -> dict[str, Any]:
    info = _candidate_info(session)
    candidates = set(info)
    human_ids = candidates.intersection(session["latest_events"])
    human_counts = Counter(
        session["latest_events"][sid]["decision"] for sid in human_ids
    )
    by_source_split: dict[str, dict[str, Any]] = {}
    by_language: dict[str, dict[str, int]] = {
        label: {"candidates": 0, "human_reviewed": 0, "remaining": 0}
        for label in LANGUAGE_LABELS
    }
    by_flag: dict[str, dict[str, int]] = defaultdict(
        lambda: {"candidates": 0, "human_reviewed": 0, "remaining": 0}
    )
    for sid, row in info.items():
        source_key = f"{row['source_dataset']}|{row['split']}"
        aggregate = by_source_split.setdefault(source_key, {
            "source_dataset": row["source_dataset"],
            "split": row["split"],
            "candidates": 0,
            "human_reviewed": 0,
            "remaining": 0,
            "human_decisions": {decision: 0 for decision in DECISIONS},
        })
        aggregate["candidates"] += 1
        event = session["latest_events"].get(sid)
        if event:
            aggregate["human_reviewed"] += 1
            aggregate["human_decisions"][event["decision"]] += 1
        else:
            aggregate["remaining"] += 1
        for label in row["languages"]:
            by_language[label]["candidates"] += 1
            if event:
                by_language[label]["human_reviewed"] += 1
            else:
                by_language[label]["remaining"] += 1
        for flag in row["flags"]:
            by_flag[flag]["candidates"] += 1
            if event:
                by_flag[flag]["human_reviewed"] += 1
            else:
                by_flag[flag]["remaining"] += 1

    exclusions = Counter(
        event["reason"]
        for sid, event in session["latest_events"].items()
        if sid in candidates and event["decision"] == "exclude"
    )
    approved_train = {
        sid for sid in candidates
        if sid in session["latest_events"]
        and session["latest_events"][sid]["decision"] == "include"
        and session["baseline_by_id"][sid]["split"] == "train"
    }
    token_counts = Counter({label: 0 for label in LANGUAGE_LABELS})
    tokenizer = GPT2Tokenizer()
    for sid, record in _load_records_for_token_count(session, "train", approved_train):
        messages = record.get("messages")
        if not isinstance(messages, list):
            continue
        for message in messages:
            if (
                isinstance(message, dict)
                and message.get("role") == "assistant"
                and isinstance(message.get("content"), str)
            ):
                label, _ = classify_message_language(message["content"])
                token_counts[label] += len(tokenizer.encode(message["content"]))
        if messages and isinstance(messages[-1], dict) and messages[-1].get("role") == "assistant":
            content = messages[-1].get("content")
            if isinstance(content, str):
                label, _ = classify_message_language(content)
                token_counts[label] += 1
    validation_includes = sum(
        sid in session["latest_events"]
        and session["latest_events"][sid]["decision"] == "include"
        and session["baseline_by_id"][sid]["split"] == "validation"
        for sid in candidates
    )
    baseline_counts = Counter(
        session["baseline_by_id"][sid]["decision"] or "unreviewed"
        for sid in candidates
    )
    return {
        "schema_version": 1,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "scope": "unique flagged records plus records in the saved representative unflagged sample",
        "total_candidates": len(candidates),
        "reviewed": len(human_ids),
        "remaining": len(candidates) - len(human_ids),
        "human_decisions": {
            "include": human_counts["include"],
            "exclude": human_counts["exclude"],
            "needs_review": human_counts["needs_review"],
        },
        "baseline_d3_decisions_not_counted_as_human_review": dict(baseline_counts),
        "counts_by_source_and_split": by_source_split,
        "counts_by_heuristic_language_category": by_language,
        "counts_by_audit_flag": dict(by_flag),
        "human_exclusion_reasons": dict(exclusions),
        "explicitly_approved_training_records": len(approved_train),
        "approved_training_assistant_supervised_tokens_by_heuristic_language": dict(token_counts),
        "human_included_validation_records_not_used_for_training": validation_includes,
        "validation_used_for_training": False,
        "classification_note": (
            "Language categories are the existing B1 heuristic, not ground truth. "
            "Counts across language categories can overlap when assistant turns differ."
        ),
        "representativeness_note": (
            "The unflagged set is only the deterministically sampled records listed in "
            "sampled_unflagged.jsonl; this report does not represent the full corpus."
        ),
    }


def export_decisions(
    session: dict[str, Any],
    output_prefix: str | Path | None = None,
) -> tuple[Path, Path]:
    if output_prefix is None:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        prefix = session["directory"] / "exports" / f"review_{stamp}"
    else:
        prefix = _resolve(output_prefix)
    rich_path = Path(str(prefix) + "_review.jsonl")
    d2_path = Path(str(prefix) + "_d2.jsonl")
    latest = sorted(
        session["latest_events"].values(),
        key=lambda event: event["sequence"],
    )
    rich_rows = [
        {
            "stable_conversation_id": event["stable_conversation_id"],
            "split": event["split"],
            "decision": event["decision"],
            "reason": event["reason"],
            "timestamp_utc": event["timestamp_utc"],
            "reviewer": event["reviewer"],
            "previous_decision": event["previous_decision"],
            "previous_reason": event["previous_reason"],
            "event_id": event["event_id"],
        }
        for event in latest
    ]
    d2_rows = [
        {
            "stable_conversation_id": row["stable_conversation_id"],
            "decision": row["decision"],
            "reason": row["reason"],
        }
        for row in rich_rows
    ]
    if rich_path.exists() or d2_path.exists():
        raise FileExistsError("Export path already exists; choose a new output prefix")
    rich_content = "".join(
        json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rich_rows
    ).encode("utf-8")
    d2_content = "".join(
        json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in d2_rows
    ).encode("utf-8")
    _write_new_file(rich_path, rich_content)
    try:
        _write_new_file(d2_path, d2_content)
    except Exception:
        rich_path.unlink(missing_ok=True)
        raise
    return rich_path, d2_path


_PACKET_META_RE = re.compile(
    r"history_sha256=([0-9A-Fa-f]{64})\s+start_position=(\d+)\s+events=(\d+)"
)
_PACKET_DECISION_RE = re.compile(
    r"^DECISION:\s*(\S+)\s*\|\s*decision:\s*([A-Za-z_]*)\s*(?:\|\s*reason:\s*(.*))?$"
)


def render_review_packet(
    session: dict[str, Any], rows: list[dict[str, Any]], start_position: int
) -> str:
    """Render an editable Markdown review packet for ``rows`` (no decisions made)."""
    header = [
        "# D3.1 human review packet",
        "",
        f"<!-- d3.1-packet:v1 history_sha256={session['history_sha256']} "
        f"start_position={start_position} events={len(session['events'])} -->",
        "",
        "Fill in each DECISION line **in order**, starting from the first record:",
        "`DECISION: <key> | decision: include|exclude|needs_review | reason: <why>`",
        "A meaningful reason is required for every filled decision. Leave a line as",
        "`decision: pending` to stop the import there (later lines are ignored this",
        "round and the records stay pending). Blank/`pending` never approves anything.",
        "Then run: python scripts/review_dataset_d3_1.py import-packet <this file>",
        "The packet is refused if the session history changed since generation.",
        "",
    ]
    sections = []
    for row in rows:
        rendered: list[str] = []
        _render_record(row, session, rendered.append)
        sections.append("\n".join(rendered))
        sections.append(
            f"DECISION: {row['stable_conversation_id']} | decision: pending | reason: "
        )
        sections.append("")
    return "\n".join(header + sections)


def write_review_packet(
    session: dict[str, Any],
    rows: list[dict[str, Any]],
    output_path: str | Path,
    start_position: int,
) -> Path:
    path = _resolve(output_path)
    if path.exists():
        raise FileExistsError(f"Review packet already exists: {path}")
    content = render_review_packet(session, rows, start_position).encode("utf-8")
    _write_new_file(path, content)
    return path


def parse_review_packet(text: str) -> tuple[dict[str, Any], list[tuple[str, str, str]]]:
    meta_match = _PACKET_META_RE.search(text)
    if meta_match is None:
        raise HumanReviewError("Not a D3.1 review packet (missing packet metadata header)")
    meta = {
        "history_sha256": meta_match.group(1).upper(),
        "start_position": int(meta_match.group(2)),
        "events": int(meta_match.group(3)),
    }
    entries: list[tuple[str, str, str]] = []
    for line in text.splitlines():
        match = _PACKET_DECISION_RE.match(line.strip())
        if match:
            entries.append((match.group(1), match.group(2).strip(), (match.group(3) or "").strip()))
    if not entries:
        raise HumanReviewError("Review packet contains no DECISION lines")
    return meta, entries


def import_review_packet(
    session: dict[str, Any], packet_path: str | Path, reviewer: str = "reviewer"
) -> dict[str, Any]:
    """Append the filled contiguous prefix of a packet through ``save_decision``.

    Safety: the packet header must match the live session (history hash,
    event count, active position), rows must match the active batch items at
    that position in order, and no filled record may already have a human
    decision. All filled rows are validated before the first append.
    """
    if not isinstance(reviewer, str) or not reviewer.strip():
        raise HumanReviewError("Reviewer name cannot be empty")
    path = _resolve(packet_path)
    meta, entries = parse_review_packet(path.read_text(encoding="utf-8"))
    if meta["history_sha256"] != session["history_sha256"].upper():
        raise HumanReviewError(
            "Review history changed since this packet was generated; "
            "generate a fresh packet instead of importing a stale one"
        )
    if meta["events"] != len(session["events"]):
        raise HumanReviewError("Packet event count does not match the live session")
    active = _read_active(session)
    if not active.get("active"):
        raise HumanReviewError("There is no active batch to import a packet into")
    start = meta["start_position"]
    if start != active["position"]:
        raise HumanReviewError(
            f"Packet start position {start} does not match active position {active['position']}"
        )
    expected_keys = [
        item["stable_conversation_id"] for item in active["items"][start:start + len(entries)]
    ]
    if [entry[0] for entry in entries] != expected_keys:
        raise HumanReviewError("Packet records do not match the next active batch records in order")

    prefix: list[tuple[str, str, str]] = []
    for sid, decision, reason in entries:
        if decision in ("", "pending"):
            break
        if decision not in DECISIONS:
            raise HumanReviewError(f"Invalid packet decision {decision!r} for {sid}")
        if not reason:
            raise HumanReviewError(f"Packet decision for {sid} is missing its reason")
        if sid in session["latest_events"]:
            raise HumanReviewError(f"{sid} already has a human decision; refusing duplicate import")
        prefix.append((sid, decision, reason))

    imported = []
    for sid, decision, reason in prefix:
        allow_replace = session["current"][sid]["decision"] is not None
        event = save_decision(
            session, sid, decision, reason, reviewer=reviewer.strip(),
            allow_replace=allow_replace,
        )
        imported.append({
            "stable_conversation_id": sid,
            "decision": decision,
            "sequence": event["sequence"],
        })
    if imported:
        active = _read_active(session)
        if _recover_active_position(active, session):
            _write_active(session, active)
    active = _read_active(session)
    return {
        "imported": imported,
        "imported_count": len(imported),
        "stopped_at": entries[len(prefix)][0] if len(prefix) < len(entries) else None,
        "active_position": active["position"],
        "events_total": len(session["events"]),
    }


def _display_batch_row(row: dict[str, Any], session: dict[str, Any]) -> None:
    _render_record(row, session, print)


def _add_filter_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--group", choices=(*PRIORITY_GROUPS, "priority", "all"), default="priority")
    parser.add_argument("--limit", type=int, default=50)
    parser.add_argument("--split", choices=("train", "validation"))
    parser.add_argument("--language", choices=LANGUAGE_LABELS)
    parser.add_argument("--audit-flag", action="append", default=[])
    parser.add_argument(
        "--status",
        choices=("pending", "remaining", "reviewed", "include", "exclude", "needs_review", "undecided", "any"),
        default="pending",
    )
    parser.add_argument("--source-dataset")
    parser.add_argument("--seed", type=int, default=1729)
    parser.add_argument(
        "--order",
        choices=("file", "nepali-first"),
        default="file",
        help=(
            "Batch ordering: 'file' (queue order; unflagged uses the seeded "
            "sample) or 'nepali-first' (Nepali Devanagari, then mixed, "
            "Romanized, English, uncertain; hard corruption flags last; "
            "more assistant turns first). Ordering only -- never a decision."
        ),
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    init = subparsers.add_parser("init", help="Create a new, non-destructive review session")
    init.add_argument("--session-dir", type=Path, default=DEFAULT_SESSION)
    init.add_argument("--queue-dir", type=Path, default=DEFAULT_QUEUE_DIR)
    init.add_argument("--manifest", type=Path, default=DEFAULT_BASELINE_MANIFEST)
    init.add_argument("--train", type=Path, default=DEFAULT_TRAIN)
    init.add_argument("--validation", type=Path, default=DEFAULT_VALIDATION)

    review = subparsers.add_parser("review", help="Select and review a new batch")
    review.add_argument("--session-dir", type=Path, default=DEFAULT_SESSION)
    review.add_argument("--reviewer", default="reviewer")
    review.add_argument("--preview-only", action="store_true")
    _add_filter_arguments(review)

    resume = subparsers.add_parser("resume", help="Resume the saved active batch")
    resume.add_argument("--session-dir", type=Path, default=DEFAULT_SESSION)
    resume.add_argument("--reviewer", default="reviewer")

    progress = subparsers.add_parser("progress", help="Show or save review progress")
    progress.add_argument("--session-dir", type=Path, default=DEFAULT_SESSION)
    progress.add_argument("--write", action="store_true")

    export = subparsers.add_parser("export", help="Export latest decisions and D2-compatible JSONL")
    export.add_argument("--session-dir", type=Path, default=DEFAULT_SESSION)
    export.add_argument("--output-prefix", type=Path)

    packet = subparsers.add_parser(
        "packet",
        help="Write an editable Markdown review packet for the next batch (no decisions made)",
    )
    packet.add_argument("--session-dir", type=Path, default=DEFAULT_SESSION)
    packet.add_argument("--output", type=Path)
    _add_filter_arguments(packet)

    import_packet = subparsers.add_parser(
        "import-packet",
        help="Append decisions filled into a review packet via the official workflow",
    )
    import_packet.add_argument("packet", type=Path)
    import_packet.add_argument("--session-dir", type=Path, default=DEFAULT_SESSION)
    import_packet.add_argument("--reviewer", default="reviewer")

    args = parser.parse_args(argv)
    try:
        if args.command == "init":
            directory = initialize_session(
                args.session_dir,
                args.queue_dir,
                args.manifest,
                args.train,
                args.validation,
            )
            result = {
                "session_dir": str(directory),
                "decisions_made": 0,
                "progress_report": str(directory / "progress_initial.json"),
            }
        elif args.command == "review":
            session = load_session(args.session_dir)
            active = _read_active(session)
            if active.get("active"):
                raise HumanReviewError("An active batch exists; use the resume command")
            if not args.preview_only and not 50 <= args.limit <= 100:
                raise HumanReviewError("Interactive batch size must be between 50 and 100")
            rows = select_batch(
                session, args.group, args.limit, args.split, args.language,
                args.audit_flag, args.status, args.source_dataset, args.seed,
                order=args.order,
            )
            if not rows:
                result = {"selected": 0, "message": "No matching records"}
            elif args.preview_only:
                for row in rows:
                    _display_batch_row(row, session)
                result = {"selected": len(rows), "decisions_saved": 0, "preview_only": True}
            else:
                filters = {
                    "group": args.group, "split": args.split, "language": args.language,
                    "audit_flags": args.audit_flag, "status": args.status,
                    "source_dataset": args.source_dataset, "seed": args.seed,
                    "order": args.order,
                }
                begin_batch(session, rows, args.group, filters)
                result = review_active_batch(session, reviewer=args.reviewer)
        elif args.command == "resume":
            session = load_session(args.session_dir)
            result = review_active_batch(session, reviewer=args.reviewer)
        elif args.command == "progress":
            session = load_session(args.session_dir)
            result = build_progress_report(session)
            if args.write:
                stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
                output = session["directory"] / f"progress_{stamp}.json"
                _write_new_file(
                    output,
                    (json.dumps(result, ensure_ascii=False, indent=2) + "\n").encode("utf-8"),
                )
                result["saved_to"] = str(output)
        elif args.command == "packet":
            session = load_session(args.session_dir)
            active = _read_active(session)
            if active.get("active"):
                start = active["position"]
                rows = active["items"][start:start + args.limit]
            else:
                rows = select_batch(
                    session, args.group, args.limit, args.split, args.language,
                    args.audit_flag, args.status, args.source_dataset, args.seed,
                    order=args.order,
                )
                start = 0
                if rows:
                    filters = {
                        "group": args.group, "split": args.split, "language": args.language,
                        "audit_flags": args.audit_flag, "status": args.status,
                        "source_dataset": args.source_dataset, "seed": args.seed,
                        "order": args.order,
                    }
                    begin_batch(session, rows, args.group, filters)
            if not rows:
                result = {"selected": 0, "message": "No matching records"}
            else:
                if args.output is not None:
                    output_path = args.output
                else:
                    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
                    output_path = session["directory"] / "packets" / f"packet_{stamp}.md"
                written = write_review_packet(session, rows, output_path, start)
                result = {
                    "packet": str(written),
                    "records": len(rows),
                    "start_position": start,
                    "decisions_saved": 0,
                    "message": (
                        "Fill DECISION lines in order, then run import-packet. "
                        "Generating a packet makes no decisions."
                    ),
                }
        elif args.command == "import-packet":
            session = load_session(args.session_dir)
            result = import_review_packet(session, args.packet, reviewer=args.reviewer)
        else:
            session = load_session(args.session_dir)
            rich, d2_path = export_decisions(session, args.output_prefix)
            result = {"review_export": str(rich), "d2_compatible_export": str(d2_path)}
    except (HumanReviewError, d2.DatasetReviewError, FileNotFoundError, FileExistsError) as exc:
        parser.exit(2, f"error: {exc}\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
