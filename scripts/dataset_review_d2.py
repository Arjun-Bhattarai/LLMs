"""Create non-destructive, human-reviewed queues and approved SFT data."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import quote

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from audit_bilingual_sft import (  # noqa: E402
    LANGUAGE_LABELS,
    _normalize_text,
    analyze_splits,
    classify_message_language,
)
from llm.preprocessing.bpe import GPT2Tokenizer  # noqa: E402

DEFAULT_TRAIN = ROOT / "data" / "bilingual_sft" / "train.jsonl"
DEFAULT_VALIDATION = ROOT / "data" / "bilingual_sft" / "validation.jsonl"
DEFAULT_AUDIT_JSON = ROOT / "results" / "dataset_audit_v2" / "dataset_audit.json"
DEFAULT_AUDIT_REVIEW = ROOT / "results" / "dataset_audit_v2" / "review_examples.jsonl"
DEFAULT_REVIEW_OUTPUT = ROOT / "results" / "dataset_review_d2"
DEFAULT_DERIVED_OUTPUT = ROOT / "data" / "experiments" / "stage_d2_approved"
MANIFEST_NAME = "review_manifest.jsonl"

STRUCTURE_QUALITY_REASONS = {
    "adjacent_assistant_messages",
    "adjacent_user_messages",
    "conversation_ends_with_user",
    "missing_system_message",
    "malformed_json",
    "malformed_message_structure",
    "empty_conversation",
    "empty_message",
    "unusually_short_response_candidate",
    "extremely_long_response_candidate",
    "exact_duplicate_candidate",
    "near_duplicate_candidate",
    "standalone_nan_marker",
    "unicode_replacement_character",
    "control_character_candidate",
    "possible_incomplete_answer",
    "possible_repetitive_or_nonsensical_pattern",
    "possible_nonsensical_or_corrupted_text",
    "possible_prompt_echo",
    "repeated_assistant_response_candidate",
    "suspiciously_generic_response_candidate",
}

QUEUE_FILES = {
    "language_mismatch_candidates.jsonl",
    "broken_translation_candidates.jsonl",
    "structural_quality_candidates.jsonl",
    MANIFEST_NAME,
    "review_queue_report.json",
    "source_language_distribution.json",
    "integrity_report.json",
}
DERIVED_FILES = {"train.jsonl", "language_distribution.json", "build_report.json"}


class DatasetReviewError(ValueError):
    """Raised when source data, review records, or output state is unsafe."""


def _json_text(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _resolve_path(path: str | Path) -> Path:
    value = Path(path)
    return (ROOT / value).resolve() if not value.is_absolute() else value.resolve()


def _resolve_manifest_path(path: str | Path) -> Path:
    value = Path(path)
    if not value.is_absolute():
        value = ROOT / value
    if value.is_symlink():
        raise DatasetReviewError(f"Refusing to edit a manifest symlink: {value}")
    return value.resolve()


def _source_name(path: Path) -> str:
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def stable_conversation_id(split: str, line_number: int, conversation_id: Any) -> str:
    """Disambiguate repeated source IDs without changing the original ID."""
    if isinstance(conversation_id, str):
        source_id = conversation_id
    elif conversation_id is None:
        source_id = "missing"
    else:
        source_id = _json_text(conversation_id)
    return f"d2|{split}|{line_number}|{quote(source_id, safe='')}"


def _read_sources(split_paths: dict[str, Path]) -> tuple[dict[tuple[str, int], dict[str, Any]], dict[str, str]]:
    records: dict[tuple[str, int], dict[str, Any]] = {}
    hashes: dict[str, str] = {}
    for split, path in split_paths.items():
        if split not in {"train", "validation"}:
            raise DatasetReviewError(f"Unsupported source split: {split}")
        if not path.is_file():
            raise FileNotFoundError(f"Dataset split not found: {path}")
        digest = hashlib.sha256()
        split_keys = []
        with path.open("rb") as stream:
            for line_number, raw_line in enumerate(stream, start=1):
                digest.update(raw_line)
                if not raw_line.strip():
                    continue
                try:
                    record = json.loads(raw_line.decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                    raise DatasetReviewError(
                        f"Invalid UTF-8 JSON at {path}:{line_number}: {exc}"
                    ) from exc
                if not isinstance(record, dict):
                    raise DatasetReviewError(
                        f"Expected a JSON object at {path}:{line_number}"
                    )
                records[(split, line_number)] = {
                    "split": split,
                    "line_number": line_number,
                    "record": record,
                    "raw_line": raw_line,
                    "source_path": path,
                    "source_file": _source_name(path),
                    "source_sha256": "",
                    "conversation_id": record.get("id"),
                    "stable_conversation_id": stable_conversation_id(
                        split, line_number, record.get("id")
                    ),
                }
                split_keys.append((split, line_number))
        hashes[split] = digest.hexdigest()
        for key in split_keys:
            records[key]["source_sha256"] = hashes[split]
    return records, hashes


def _validate_audit(
    audit_json: Path,
    audit_review: Path,
    source_records: dict[tuple[str, int], dict[str, Any]],
    source_hashes: dict[str, str],
) -> tuple[dict[str, Any], dict[tuple[str, int], dict[str, Any]]]:
    if not audit_json.is_file():
        raise FileNotFoundError(f"B1 audit JSON not found: {audit_json}")
    if not audit_review.is_file():
        raise FileNotFoundError(f"B1 review JSONL not found: {audit_review}")
    report = json.loads(audit_json.read_text(encoding="utf-8"))
    report_sources = report.get("source_files", {})
    for split, digest in source_hashes.items():
        audited = report_sources.get(split, {}).get("sha256")
        if not audited or audited.lower() != digest.lower():
            raise DatasetReviewError(
                f"B1 audit hash for {split} does not match the current source file"
            )

    review_rows: dict[tuple[str, int], dict[str, Any]] = {}
    with audit_review.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise DatasetReviewError(
                    f"Malformed B1 review JSON at {audit_review}:{line_number}"
                ) from exc
            key = (row.get("split"), row.get("line_number"))
            if key in review_rows:
                raise DatasetReviewError(f"Duplicate B1 review row for {key}")
            source = source_records.get(key)
            if source is None:
                raise DatasetReviewError(f"B1 review row points to missing source row: {key}")
            if row.get("record") != source["record"]:
                raise DatasetReviewError(f"B1 embedded record changed at source row {key}")
            if row.get("conversation_id") != source["conversation_id"]:
                raise DatasetReviewError(f"B1 ID does not match source row {key}")
            reasons = row.get("reasons")
            if not isinstance(reasons, list) or not reasons or not all(
                isinstance(reason, str) for reason in reasons
            ):
                raise DatasetReviewError(f"B1 row has invalid reasons at {key}")
            review_rows[key] = row
    return report, review_rows


def _message_language_labels(record: dict[str, Any]) -> list[dict[str, Any]]:
    messages = record.get("messages")
    if not isinstance(messages, list):
        return []
    labels = []
    for index, message in enumerate(messages):
        if not isinstance(message, dict):
            labels.append({
                "message_index": index,
                "role": None,
                "label": None,
                "evidence": {"reason": "malformed_message"},
            })
            continue
        role = message.get("role")
        content = message.get("content")
        if role == "system":
            label, evidence = "excluded_system", {"reason": "B1 excludes system messages"}
        elif role in {"user", "assistant"} and isinstance(content, str):
            label, evidence = classify_message_language(content)
        else:
            label, evidence = None, {"reason": "unsupported_role_or_non_string_content"}
        labels.append({
            "message_index": index,
            "role": role,
            "label": label,
            "evidence": evidence,
        })
    return labels


def _repeated_response_hashes(record: dict[str, Any]) -> list[str]:
    messages = record.get("messages")
    if not isinstance(messages, list):
        return []
    response_hashes = set()
    for message in messages:
        if (
            isinstance(message, dict)
            and message.get("role") == "assistant"
            and isinstance(message.get("content"), str)
        ):
            normalized = _normalize_text(message["content"])
            if normalized:
                response_hashes.add(
                    hashlib.sha256(normalized.encode("utf-8")).hexdigest()
                )
    return sorted(response_hashes)


def _duplicate_id_summary(
    source_records: dict[tuple[str, int], dict[str, Any]],
) -> dict[str, Any]:
    grouped: dict[str, dict[str, list[tuple[str, int]]]] = defaultdict(
        lambda: defaultdict(list)
    )
    missing_ids = Counter()
    for (split, line_number), source in source_records.items():
        identifier = source["conversation_id"]
        if identifier is None or identifier == "":
            missing_ids[split] += 1
            continue
        grouped[_json_text(identifier)][split].append((split, line_number))
    by_split = {}
    for split in ("train", "validation"):
        groups = [rows[split] for rows in grouped.values() if len(rows[split]) > 1]
        by_split[split] = {
            "duplicate_id_groups": len(groups),
            "extra_records_in_duplicate_groups": sum(len(rows) - 1 for rows in groups),
        }
    cross_split = sum(
        bool(rows["train"]) and bool(rows["validation"])
        for rows in grouped.values()
    )
    all_groups = [rows for rows in grouped.values() if sum(map(len, rows.values())) > 1]
    return {
        "duplicate_id_groups_overall": len(all_groups),
        "extra_records_in_duplicate_groups_overall": sum(
            sum(map(len, rows.values())) - 1 for rows in all_groups
        ),
        "duplicate_id_groups_by_split": by_split,
        "id_values_present_in_both_splits": cross_split,
        "missing_or_empty_ids_by_split": dict(missing_ids),
        "handling": (
            "Original IDs are preserved. Review decisions use a composite "
            "stable_conversation_id containing split and source line number, "
            "so duplicate original IDs never overwrite each other."
        ),
    }


def _manifest_row(source: dict[str, Any]) -> dict[str, Any]:
    return {
        "stable_conversation_id": source["stable_conversation_id"],
        "conversation_id": source["conversation_id"],
        "split": source["split"],
        "source_file": source["source_file"],
        "source_line_number": source["line_number"],
        "source_sha256": source["source_sha256"],
        "decision": None,
        "reason": None,
        "assistant_message_language_reviews": [],
    }


def _jsonl_text(rows: list[dict[str, Any]]) -> str:
    return "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows)


def _write_outputs_safely(
    output_dir: Path,
    outputs: dict[str, bytes],
    allowed_files: set[str],
    overwrite: bool,
    source_paths: list[Path],
) -> None:
    requested_output = Path(output_dir)
    if not requested_output.is_absolute():
        requested_output = ROOT / requested_output
    if requested_output.is_symlink():
        raise DatasetReviewError(f"Refusing to write through output symlink: {requested_output}")
    output_dir = requested_output.resolve()
    for source_path in source_paths:
        try:
            output_dir.relative_to(source_path.resolve().parent)
        except ValueError:
            continue
        raise DatasetReviewError(
            f"Output directory must not be inside a protected source directory: {source_path.parent}"
        )
    if output_dir.exists() and not output_dir.is_dir():
        raise DatasetReviewError(f"Output path is not a directory: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    existing = {child.name for child in output_dir.iterdir()}
    unexpected = existing - allowed_files
    if unexpected:
        raise DatasetReviewError(
            f"Output directory contains files not owned by this command: {sorted(unexpected)}"
        )
    existing_outputs = existing & set(outputs)
    if existing_outputs and not overwrite:
        raise FileExistsError(
            f"Refusing to overwrite existing outputs: {sorted(existing_outputs)}; "
            "pass --overwrite to replace only known D2 output files."
        )

    temporary_paths: list[Path] = []
    try:
        for name, content in outputs.items():
            descriptor, temporary_name = tempfile.mkstemp(
                prefix=".d2-write-", dir=str(output_dir)
            )
            temporary_path = Path(temporary_name)
            temporary_paths.append(temporary_path)
            with os.fdopen(descriptor, "wb") as stream:
                stream.write(content)
                stream.flush()
                os.fsync(stream.fileno())
        for temporary_path, name in zip(temporary_paths, outputs):
            os.replace(temporary_path, output_dir / name)
    finally:
        for temporary_path in temporary_paths:
            if temporary_path.exists():
                temporary_path.unlink()


def generate_review_artifacts(
    train_path: str | Path = DEFAULT_TRAIN,
    validation_path: str | Path = DEFAULT_VALIDATION,
    audit_json_path: str | Path = DEFAULT_AUDIT_JSON,
    audit_review_path: str | Path = DEFAULT_AUDIT_REVIEW,
    output_dir: str | Path = DEFAULT_REVIEW_OUTPUT,
    overwrite: bool = False,
) -> dict[str, Any]:
    split_paths = {
        "train": _resolve_path(train_path),
        "validation": _resolve_path(validation_path),
    }
    source_records, source_hashes = _read_sources(split_paths)
    if overwrite:
        requested_output = Path(output_dir)
        if not requested_output.is_absolute():
            requested_output = ROOT / requested_output
        if requested_output.is_symlink():
            raise DatasetReviewError(
                f"Refusing to write through output symlink: {requested_output}"
            )
        existing_manifest = requested_output / MANIFEST_NAME
        if existing_manifest.exists():
            existing_rows = _read_manifest(existing_manifest)
            has_review_progress = any(
                row["decision"] is not None
                or row.get("assistant_message_language_reviews")
                for row in existing_rows
            )
            if has_review_progress:
                raise DatasetReviewError(
                    "Refusing to overwrite a manifest containing review decisions or "
                    "language labels; use a new --output-dir to preserve review progress."
                )
    audit_report, audit_rows = _validate_audit(
        _resolve_path(audit_json_path),
        _resolve_path(audit_review_path),
        source_records,
        source_hashes,
    )

    mismatch_rows = []
    translation_rows = []
    structure_rows = []
    manifest_rows = []
    for key, source in source_records.items():
        manifest_rows.append(_manifest_row(source))
        audit_row = audit_rows.get(key)
        if audit_row is None:
            continue
        reasons = set(audit_row["reasons"])
        output_row = {
            "stable_conversation_id": source["stable_conversation_id"],
            "split": source["split"],
            "line_number": source["line_number"],
            "source_file": source["source_file"],
            "source_sha256": source["source_sha256"],
            "conversation_id": source["conversation_id"],
            "reasons": audit_row["reasons"],
            "related_ids": audit_row.get("related_ids", []),
            "original_metadata": source["record"].get("metadata"),
            "heuristic_message_language_labels": _message_language_labels(
                source["record"]
            ),
            "record": source["record"],
        }
        if "repeated_assistant_response_candidate" in reasons:
            output_row["normalized_assistant_response_hashes"] = (
                _repeated_response_hashes(source["record"])
            )
        if "language_mismatch_candidate" in reasons:
            mismatch_rows.append(output_row)
        if "possible_broken_translation" in reasons:
            translation_rows.append(output_row)
        if reasons & STRUCTURE_QUALITY_REASONS:
            structure_rows.append(output_row)

    expected_mismatch_count = audit_report["language_diagnostics"][
        "language_mismatch_candidates"
    ]["unique_flagged_conversations"]
    expected_translation_count = audit_report["language_diagnostics"][
        "translation_task_candidates"
    ]["broken_translation_candidates"]
    if len(mismatch_rows) != expected_mismatch_count:
        raise DatasetReviewError(
            f"Mismatch queue count {len(mismatch_rows)} does not match B1 report "
            f"count {expected_mismatch_count}"
        )
    if len(translation_rows) != expected_translation_count:
        raise DatasetReviewError(
            f"Translation queue count {len(translation_rows)} does not match B1 report "
            f"count {expected_translation_count}"
        )

    duplicate_summary = _duplicate_id_summary(source_records)
    queue_report = {
        "schema_version": 1,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_files": {
            split: {"path": _source_name(path), "sha256": source_hashes[split]}
            for split, path in split_paths.items()
        },
        "source_record_count": len(source_records),
        "b1_flagged_record_count": len(audit_rows),
        "queues": {
            "language_mismatch_candidates": {
                "count": len(mismatch_rows),
                "source_b1_count": expected_mismatch_count,
            },
            "broken_translation_candidates": {
                "count": len(translation_rows),
                "source_b1_count": expected_translation_count,
            },
            "structural_quality_candidates": {
                "count": len(structure_rows),
                "reasons_included": sorted(STRUCTURE_QUALITY_REASONS),
            },
        },
        "duplicate_original_ids": duplicate_summary,
        "decision_policy": (
            "All manifest decisions begin undecided. Only explicit include decisions "
            "on train records can enter the derived training file."
        ),
        "heuristic_flags_are_not_verified_errors": True,
    }
    source_distribution = {
        "schema_version": 1,
        "source_files": queue_report["source_files"],
        "method": "B1 assistant-token distribution from actual assistant text and the existing B1 classifier.",
        "assistant_token_distribution": audit_report["language_diagnostics"][
            "assistant_token_distribution"
        ],
        "known_limitations": audit_report.get("known_limitations", []),
        "derived_dataset": False,
    }

    output_bytes = {
        "language_mismatch_candidates.jsonl": _jsonl_text(mismatch_rows).encode("utf-8"),
        "broken_translation_candidates.jsonl": _jsonl_text(translation_rows).encode("utf-8"),
        "structural_quality_candidates.jsonl": _jsonl_text(structure_rows).encode("utf-8"),
        MANIFEST_NAME: _jsonl_text(manifest_rows).encode("utf-8"),
        "review_queue_report.json": (
            json.dumps(queue_report, ensure_ascii=False, indent=2) + "\n"
        ).encode("utf-8"),
        "source_language_distribution.json": (
            json.dumps(source_distribution, ensure_ascii=False, indent=2) + "\n"
        ).encode("utf-8"),
    }
    _write_outputs_safely(
        output_dir,
        output_bytes,
        QUEUE_FILES,
        overwrite,
        list(split_paths.values()),
    )
    return queue_report


def _read_manifest(path: Path) -> list[dict[str, Any]]:
    path = _resolve_manifest_path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Review manifest not found: {path}")
    rows = []
    seen = set()
    with path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise DatasetReviewError(
                    f"Malformed manifest JSON at {path}:{line_number}"
                ) from exc
            if not isinstance(row, dict):
                raise DatasetReviewError(f"Manifest row {line_number} must be an object")
            stable_id = row.get("stable_conversation_id")
            if not isinstance(stable_id, str) or not stable_id:
                raise DatasetReviewError(
                    f"Manifest row {line_number} has no stable_conversation_id"
                )
            if stable_id in seen:
                raise DatasetReviewError(f"Duplicate manifest ID: {stable_id}")
            seen.add(stable_id)
            if "decision" not in row or "reason" not in row:
                raise DatasetReviewError(
                    f"Manifest row {line_number} must explicitly contain decision and reason"
                )
            decision = row["decision"]
            reason = row["reason"]
            if decision is None:
                if reason is not None:
                    raise DatasetReviewError(
                        f"Undecided record {stable_id} must have a null reason"
                    )
            elif decision not in {"include", "exclude", "needs_review"}:
                raise DatasetReviewError(f"Invalid decision {decision!r} for {stable_id}")
            elif not isinstance(reason, str) or not reason.strip():
                raise DatasetReviewError(f"Decision {decision!r} requires a reason for {stable_id}")
            rows.append(row)
    return rows


def _write_manifest_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    temporary_path = None
    try:
        descriptor, temporary_name = tempfile.mkstemp(
            prefix=".d2-manifest-", dir=str(path.parent)
        )
        temporary_path = Path(temporary_name)
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as stream:
            stream.write(_jsonl_text(rows))
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary_path, path)
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()


def set_manifest_decision(
    manifest_path: str | Path,
    stable_id: str,
    decision: str,
    reason: str,
    replace_existing: bool = False,
) -> None:
    if decision not in {"include", "exclude", "needs_review"}:
        raise DatasetReviewError(f"Invalid decision: {decision}")
    if not isinstance(reason, str) or not reason.strip():
        raise DatasetReviewError("A non-empty reason is required for every decision")
    path = _resolve_manifest_path(manifest_path)
    rows = _read_manifest(path)
    matches = [row for row in rows if row["stable_conversation_id"] == stable_id]
    if len(matches) != 1:
        raise DatasetReviewError(f"Expected one manifest row for ID {stable_id}, found {len(matches)}")
    row = matches[0]
    if row.get("decision") is not None and not replace_existing:
        raise DatasetReviewError(
            f"{stable_id} already has decision {row['decision']!r}; "
            "pass --replace-existing to change it explicitly."
        )
    row["decision"] = decision
    row["reason"] = reason.strip()
    _write_manifest_rows(path, rows)


def apply_manifest_decisions(
    manifest_path: str | Path,
    decisions_path: str | Path,
    replace_existing: bool = False,
) -> int:
    path = _resolve_manifest_path(manifest_path)
    manifest_rows = _read_manifest(path)
    manifest_by_id = {row["stable_conversation_id"]: row for row in manifest_rows}
    decision_rows = []
    seen = set()
    decision_file = _resolve_path(decisions_path)
    if not decision_file.is_file():
        raise FileNotFoundError(f"Decision JSONL not found: {decision_file}")
    with decision_file.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                decision_row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise DatasetReviewError(
                    f"Malformed decision JSON at {decision_file}:{line_number}"
                ) from exc
            if not isinstance(decision_row, dict):
                raise DatasetReviewError(
                    f"Decision row {line_number} must be a JSON object"
                )
            if set(decision_row) != {"stable_conversation_id", "decision", "reason"}:
                raise DatasetReviewError(
                    f"Decision row {line_number} must contain exactly "
                    "stable_conversation_id, decision, and reason"
                )
            stable_id = decision_row.get("stable_conversation_id")
            decision = decision_row.get("decision")
            reason = decision_row.get("reason")
            if not isinstance(stable_id, str) or not stable_id:
                raise DatasetReviewError(
                    f"Decision row {line_number} has no stable_conversation_id"
                )
            if stable_id in seen:
                raise DatasetReviewError(f"Duplicate decision for {stable_id}")
            if decision not in {"include", "exclude", "needs_review"}:
                raise DatasetReviewError(f"Invalid decision {decision!r} for {stable_id}")
            if not isinstance(reason, str) or not reason.strip():
                raise DatasetReviewError(f"Decision for {stable_id} requires a reason")
            if stable_id not in manifest_by_id:
                raise DatasetReviewError(f"Unknown stable_conversation_id: {stable_id}")
            if manifest_by_id[stable_id]["decision"] is not None and not replace_existing:
                raise DatasetReviewError(
                    f"{stable_id} already has decision "
                    f"{manifest_by_id[stable_id]['decision']!r}; "
                    "pass --replace-existing to change it explicitly."
                )
            seen.add(stable_id)
            decision_rows.append((stable_id, decision, reason.strip()))

    for stable_id, decision, reason in decision_rows:
        manifest_by_id[stable_id]["decision"] = decision
        manifest_by_id[stable_id]["reason"] = reason
    if decision_rows:
        _write_manifest_rows(path, manifest_rows)
    return len(decision_rows)


def set_manifest_language_review(
    manifest_path: str | Path,
    stable_id: str,
    message_index: int,
    label: str,
    reason: str,
    replace_existing: bool = False,
) -> None:
    if label not in LANGUAGE_LABELS:
        raise DatasetReviewError(f"Invalid reviewed language label: {label}")
    if not isinstance(reason, str) or not reason.strip():
        raise DatasetReviewError("A non-empty reason is required for every language review")
    path = _resolve_manifest_path(manifest_path)
    rows = _read_manifest(path)
    matches = [row for row in rows if row["stable_conversation_id"] == stable_id]
    if len(matches) != 1:
        raise DatasetReviewError(f"Expected one manifest row for ID {stable_id}, found {len(matches)}")
    row = matches[0]
    source_path = _resolve_path(row["source_file"])
    source_rows, source_hashes = _read_sources({row["split"]: source_path})
    source = source_rows.get((row["split"], row["source_line_number"]))
    if (
        source is None
        or source["stable_conversation_id"] != stable_id
        or source_hashes[row["split"]] != row["source_sha256"]
    ):
        raise DatasetReviewError(f"Manifest source no longer matches {stable_id}")
    messages = source["record"].get("messages")
    if (
        not isinstance(message_index, int)
        or not isinstance(messages, list)
        or message_index < 0
        or message_index >= len(messages)
        or not isinstance(messages[message_index], dict)
        or messages[message_index].get("role") != "assistant"
    ):
        raise DatasetReviewError("Language review must reference an assistant message")
    reviews = row.get("assistant_message_language_reviews")
    if not isinstance(reviews, list):
        raise DatasetReviewError(f"Invalid language reviews for {stable_id}")
    matches = [
        review for review in reviews
        if isinstance(review, dict) and review.get("message_index") == message_index
    ]
    if matches and not replace_existing:
        raise DatasetReviewError(
            f"Message {message_index} in {stable_id} already has a language review; "
            "pass --replace-existing to change it explicitly."
        )
    reviews[:] = [
        review for review in reviews
        if not isinstance(review, dict) or review.get("message_index") != message_index
    ]
    reviews.append({
        "message_index": message_index,
        "label": label,
        "reason": reason.strip(),
    })
    reviews.sort(key=lambda review: review["message_index"])
    _write_manifest_rows(path, rows)


def _validate_manifest_rows(
    rows: list[dict[str, Any]],
    source_records: dict[tuple[str, int], dict[str, Any]],
    source_hashes: dict[str, str],
) -> dict[str, dict[str, Any]]:
    by_id = {}
    seen_source_rows = set()
    for row in rows:
        split = row.get("split")
        line_number = row.get("source_line_number")
        if split not in {"train", "validation"} or not isinstance(line_number, int):
            raise DatasetReviewError(
                f"Invalid source split or line number for {row['stable_conversation_id']}"
            )
        source_key = (split, line_number)
        source = source_records.get(source_key)
        if source is None:
            raise DatasetReviewError(f"Manifest points to missing source row: {source_key}")
        if source_key in seen_source_rows:
            raise DatasetReviewError(f"Duplicate source row in manifest: {source_key}")
        seen_source_rows.add(source_key)
        if row["stable_conversation_id"] != source["stable_conversation_id"]:
            raise DatasetReviewError(f"Stable ID does not match source row {source_key}")
        if row.get("conversation_id") != source["conversation_id"]:
            raise DatasetReviewError(f"Original ID does not match source row {source_key}")
        if row.get("source_file") != source["source_file"]:
            raise DatasetReviewError(f"Source file does not match source row {source_key}")
        if row.get("source_sha256") != source_hashes[split]:
            raise DatasetReviewError(f"Source hash does not match source row {source_key}")

        decision = row.get("decision")
        reason = row.get("reason")
        if decision is None:
            if reason is not None:
                raise DatasetReviewError(
                    f"Undecided record {row['stable_conversation_id']} must have a null reason"
                )
        elif decision not in {"include", "exclude", "needs_review"}:
            raise DatasetReviewError(
                f"Invalid decision {decision!r} for {row['stable_conversation_id']}"
            )
        elif not isinstance(reason, str) or not reason.strip():
            raise DatasetReviewError(
                f"Decision {decision!r} requires a reason for {row['stable_conversation_id']}"
            )

        language_reviews = row.get("assistant_message_language_reviews")
        if not isinstance(language_reviews, list):
            raise DatasetReviewError(
                f"Invalid language reviews for {row['stable_conversation_id']}"
            )
        messages = source["record"].get("messages")
        reviewed_indexes = set()
        for review in language_reviews:
            if not isinstance(review, dict):
                raise DatasetReviewError("Language-review entries must be objects")
            message_index = review.get("message_index")
            label = review.get("label")
            language_reason = review.get("reason")
            if (
                not isinstance(message_index, int)
                or not isinstance(messages, list)
                or message_index < 0
                or message_index >= len(messages)
                or not isinstance(messages[message_index], dict)
                or messages[message_index].get("role") != "assistant"
            ):
                raise DatasetReviewError(
                    f"Language review must reference an assistant message in "
                    f"{row['stable_conversation_id']}"
                )
            if message_index in reviewed_indexes:
                raise DatasetReviewError(
                    f"Duplicate language-review message index in {row['stable_conversation_id']}"
                )
            if label not in LANGUAGE_LABELS:
                raise DatasetReviewError(f"Invalid reviewed language label: {label!r}")
            if not isinstance(language_reason, str) or not language_reason.strip():
                raise DatasetReviewError("A reason is required for every language review")
            reviewed_indexes.add(message_index)
        by_id[row["stable_conversation_id"]] = row

    if seen_source_rows != set(source_records):
        missing = sorted(set(source_records) - seen_source_rows)[:5]
        raise DatasetReviewError(
            f"Manifest does not cover every source record; first missing rows: {missing}"
        )
    return by_id


def _human_reviewed_token_counts(
    included_sources: list[dict[str, Any]],
    manifest_by_id: dict[str, dict[str, Any]],
    tokenizer: GPT2Tokenizer,
) -> dict[str, Any]:
    content_counts = Counter({label: 0 for label in LANGUAGE_LABELS})
    supervised_counts = Counter({label: 0 for label in LANGUAGE_LABELS})
    reviewed_content_tokens = 0
    closing_eot_tokens = Counter({label: 0 for label in LANGUAGE_LABELS})
    for source in included_sources:
        entry = manifest_by_id[source["stable_conversation_id"]]
        messages = source["record"].get("messages")
        reviewed = {
            review["message_index"]: review
            for review in entry["assistant_message_language_reviews"]
        }
        if not isinstance(messages, list):
            continue
        for message_index, review in reviewed.items():
            text = messages[message_index]["content"]
            token_count = len(tokenizer.encode(text))
            content_counts[review["label"]] += token_count
            supervised_counts[review["label"]] += token_count
            reviewed_content_tokens += token_count
        if messages and isinstance(messages[-1], dict) and messages[-1].get("role") == "assistant":
            final_review = reviewed.get(len(messages) - 1)
            if final_review is not None:
                supervised_counts[final_review["label"]] += 1
                closing_eot_tokens[final_review["label"]] += 1
    return {
        "content_tokens_by_human_reviewed_language": dict(content_counts),
        "human_reviewed_content_token_total": reviewed_content_tokens,
        "closing_eot_tokens_by_human_reviewed_language": dict(closing_eot_tokens),
        "supervised_tokens_by_human_reviewed_language": dict(supervised_counts),
        "human_reviewed_mixed_language_content_tokens": content_counts[
            "nepali_english_mixed"
        ],
        "human_reviewed_mixed_language_supervised_tokens": supervised_counts[
            "nepali_english_mixed"
        ],
        "note": (
            "Only assistant messages explicitly labeled in the review manifest are counted; "
            "the labels are not written into the original or derived records."
        ),
    }


def build_approved_dataset(
    manifest_path: str | Path,
    train_path: str | Path = DEFAULT_TRAIN,
    validation_path: str | Path = DEFAULT_VALIDATION,
    output_dir: str | Path = DEFAULT_DERIVED_OUTPUT,
    overwrite: bool = False,
) -> dict[str, Any]:
    split_paths = {
        "train": _resolve_path(train_path),
        "validation": _resolve_path(validation_path),
    }
    source_records, source_hashes = _read_sources(split_paths)
    manifest_rows = _read_manifest(manifest_path)
    manifest_by_id = _validate_manifest_rows(manifest_rows, source_records, source_hashes)
    decisions = Counter(
        row["decision"] or "unreviewed" for row in manifest_rows
    )
    included_train = [
        source
        for source in source_records.values()
        if source["split"] == "train"
        and manifest_by_id[source["stable_conversation_id"]]["decision"] == "include"
    ]
    included_validation = sum(
        source["split"] == "validation"
        and manifest_by_id[source["stable_conversation_id"]]["decision"] == "include"
        for source in source_records.values()
    )
    if not included_train:
        raise DatasetReviewError(
            "No training records have an explicit include decision; no derived dataset was written."
        )

    tokenizer = GPT2Tokenizer()
    with tempfile.TemporaryDirectory(prefix="d2-approved-validation-") as temporary_dir:
        staged_train = Path(temporary_dir) / "train.jsonl"
        staged_train.write_bytes(b"".join(source["raw_line"] for source in included_train))
        analysis, _ = analyze_splits({"train": staged_train}, tokenizer=tokenizer)
        structurally_usable = analysis["dataset_totals"]["structurally_usable_for_sft"]
        if structurally_usable != len(included_train):
            raise DatasetReviewError(
                f"{len(included_train) - structurally_usable} explicitly included train "
                "records are not structurally usable for SFT; no derived dataset was written."
            )
        token_distribution = analysis["language_diagnostics"][
            "assistant_token_distribution"
        ]["train"]
        human_tokens = _human_reviewed_token_counts(
            included_train, manifest_by_id, tokenizer
        )
        staged_hash = _sha256_file(staged_train)

    build_report = {
        "schema_version": 1,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "derived_dataset": True,
        "source_files": {
            split: {"path": _source_name(path), "sha256": source_hashes[split]}
            for split, path in split_paths.items()
        },
        "manifest_path": _source_name(_resolve_manifest_path(manifest_path)),
        "source_records": len(source_records),
        "decisions_by_split": {
            split: dict(Counter(
                row["decision"] or "unreviewed"
                for row in manifest_rows if row["split"] == split
            ))
            for split in ("train", "validation")
        },
        "included_train_records": len(included_train),
        "included_validation_decisions_not_used_for_training": included_validation,
        "excluded_or_unreviewed_records_not_used": (
            len(source_records) - len(included_train) - included_validation
        ),
        "validation_data_used_for_training": False,
        "original_record_content_preserved": True,
        "derived_train_sha256": staged_hash,
        "sft_structurally_usable_included_records": structurally_usable,
        "source_duplicate_ids": _duplicate_id_summary(source_records),
        "explicit_review_decisions_only": True,
    }
    distribution_report = {
        "schema_version": 1,
        "source_train_sha256": source_hashes["train"],
        "derived_train_sha256": staged_hash,
        "derived_train_records": len(included_train),
        "total_supervised_assistant_tokens": token_distribution[
            "total_supervised_tokens"
        ],
        "assistant_token_distribution": token_distribution,
        "human_reviewed_language_token_counts": human_tokens,
        "classifier": (
            "Existing B1 classify_message_language heuristic applied to actual assistant "
            "message text; it is not semantic language identification."
        ),
        "limitations": [
            "B1 script/lexical classes are heuristic and can misclassify code-switching, loanwords, or Romanized Nepali.",
            "Only labels entered with a reason in the separate manifest count as human-reviewed language labels.",
            "Assistant-token totals follow B1: assistant text BPE tokens plus the final EOT label for structurally usable records ending in an assistant message.",
        ],
    }
    output_bytes = {
        "train.jsonl": b"".join(source["raw_line"] for source in included_train),
        "language_distribution.json": (
            json.dumps(distribution_report, ensure_ascii=False, indent=2) + "\n"
        ).encode("utf-8"),
        "build_report.json": (
            json.dumps(build_report, ensure_ascii=False, indent=2) + "\n"
        ).encode("utf-8"),
    }
    _write_outputs_safely(
        output_dir,
        output_bytes,
        DERIVED_FILES,
        overwrite,
        list(split_paths.values()),
    )
    return build_report


def _add_source_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--train", type=Path, default=DEFAULT_TRAIN)
    parser.add_argument("--validation", type=Path, default=DEFAULT_VALIDATION)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    generate = subparsers.add_parser(
        "generate", help="Generate candidate queues, distribution, and undecided manifest"
    )
    _add_source_arguments(generate)
    generate.add_argument("--audit-json", type=Path, default=DEFAULT_AUDIT_JSON)
    generate.add_argument("--audit-review-jsonl", type=Path, default=DEFAULT_AUDIT_REVIEW)
    generate.add_argument("--output-dir", type=Path, default=DEFAULT_REVIEW_OUTPUT)
    generate.add_argument("--overwrite", action="store_true")

    decide = subparsers.add_parser("set-decision", help="Record one explicit manifest decision")
    decide.add_argument("manifest", type=Path)
    decide.add_argument("stable_conversation_id")
    decide.add_argument("decision", choices=("include", "exclude", "needs_review"))
    decide.add_argument("--reason", required=True)
    decide.add_argument("--replace-existing", action="store_true")

    batch_decide = subparsers.add_parser(
        "apply-decisions",
        help="Apply a JSONL batch of reasoned decisions to the manifest",
    )
    batch_decide.add_argument("manifest", type=Path)
    batch_decide.add_argument("decisions_jsonl", type=Path)
    batch_decide.add_argument("--replace-existing", action="store_true")

    language_review = subparsers.add_parser(
        "set-language-review",
        help="Record a reasoned human language label for one assistant message",
    )
    language_review.add_argument("manifest", type=Path)
    language_review.add_argument("stable_conversation_id")
    language_review.add_argument("message_index", type=int)
    language_review.add_argument("label", choices=LANGUAGE_LABELS)
    language_review.add_argument("--reason", required=True)
    language_review.add_argument("--replace-existing", action="store_true")

    build = subparsers.add_parser(
        "build-derived", help="Build train data from explicitly included train records"
    )
    _add_source_arguments(build)
    build.add_argument("--manifest", type=Path, default=DEFAULT_REVIEW_OUTPUT / MANIFEST_NAME)
    build.add_argument("--output-dir", type=Path, default=DEFAULT_DERIVED_OUTPUT)
    build.add_argument("--overwrite", action="store_true")

    args = parser.parse_args(argv)
    try:
        if args.command == "generate":
            result = generate_review_artifacts(
                args.train,
                args.validation,
                args.audit_json,
                args.audit_review_jsonl,
                args.output_dir,
                args.overwrite,
            )
        elif args.command == "set-decision":
            set_manifest_decision(
                args.manifest,
                args.stable_conversation_id,
                args.decision,
                args.reason,
                args.replace_existing,
            )
            result = {"updated_manifest": str(_resolve_path(args.manifest))}
        elif args.command == "apply-decisions":
            applied = apply_manifest_decisions(
                args.manifest,
                args.decisions_jsonl,
                args.replace_existing,
            )
            result = {
                "updated_manifest": str(_resolve_manifest_path(args.manifest)),
                "decisions_applied": applied,
            }
        elif args.command == "set-language-review":
            set_manifest_language_review(
                args.manifest,
                args.stable_conversation_id,
                args.message_index,
                args.label,
                args.reason,
                args.replace_existing,
            )
            result = {"updated_manifest": str(_resolve_path(args.manifest))}
        else:
            result = build_approved_dataset(
                args.manifest,
                args.train,
                args.validation,
                args.output_dir,
                args.overwrite,
            )
    except (DatasetReviewError, FileNotFoundError, FileExistsError) as exc:
        parser.exit(2, f"error: {exc}\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
