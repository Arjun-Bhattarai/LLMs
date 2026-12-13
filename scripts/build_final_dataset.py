"""Build the final bilingual SFT dataset from explicitly human-approved records only.

This builder layers provenance enforcement on top of the D2 manifest/source
validation in ``dataset_review_d2``:

- A record enters the final dataset only when the *latest* event in the
  append-only human decision history (D3.1) is ``include`` with a reason.
- Manifest ``include`` decisions with no human include (Stage D3 AI-baseline
  suggestions) are excluded and reported separately. They are never treated
  as human approval.
- Training records come only from the train split and validation records
  only from the validation split. Original source lines are preserved
  byte-for-byte, in source order.
- Duplicate conversation content (within or across splits) and Unicode
  replacement characters in approved records fail the build.
- The build writes a full report set into a new output directory and then
  exits non-zero when readiness thresholds are not met. A NOT READY build
  is an inspection artifact; it must not be used for training.

No source dataset, manifest, history, or checkpoint is modified.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tempfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

import dataset_review_d2 as d2  # noqa: E402
from audit_bilingual_sft import LANGUAGE_LABELS, analyze_splits, classify_message_language  # noqa: E402
from llm.preprocessing.bpe import GPT2Tokenizer  # noqa: E402

DEFAULT_MANIFEST = (
    ROOT / "data" / "experiments" / "final_training_readiness" / "review_manifest.jsonl"
)
DEFAULT_BASELINE_MANIFEST = (
    ROOT / "data" / "experiments" / "final_training_readiness" / "baseline_review_manifest.jsonl"
)
DEFAULT_HUMAN_HISTORY = (
    ROOT / "data" / "experiments" / "final_training_readiness" / "human_decision_history.jsonl"
)
DEFAULT_OUTPUT_DIR = ROOT / "data" / "experiments" / "final_dataset"
EXPECTED_SOURCE_SHA256 = {
    "train": "3939BEE6762EF2CA310D9BEFDC3D235E05DCB703B352F834DA34617BEB2EBCB9",
    "validation": "C31700517E6C154DA238F2FE53317097CF861103281E04201498396022B1AC49",
}
FINAL_FILES = {
    "train.jsonl",
    "validation.jsonl",
    "approval_manifest.jsonl",
    "sha256_manifest.json",
    "language_distribution.json",
    "token_distribution.json",
    "exclusion_report.json",
    "readiness_report.json",
    "readiness_report.md",
    "build_report.json",
}
DECISIONS = {"include", "exclude", "needs_review"}


class FinalDatasetError(ValueError):
    """Raised when provenance, source, or output state is unsafe."""


def _jsonl_rows(path: Path) -> Iterator[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise FinalDatasetError(f"Malformed JSONL at {path}:{line_number}: {exc}") from exc
            if not isinstance(row, dict):
                raise FinalDatasetError(f"Expected a JSON object at {path}:{line_number}")
            yield row


def _sha256_bytes(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest().upper()


def load_human_history(path: str | Path) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    """Validate the append-only human history and return (events, latest_by_id)."""
    events = list(_jsonl_rows(Path(path)))
    seen_event_ids: set[str] = set()
    latest: dict[str, dict[str, Any]] = {}
    for index, event in enumerate(events, start=1):
        if event.get("sequence") != index:
            raise FinalDatasetError(
                f"Human history sequence is not contiguous at event {index}: {event.get('sequence')!r}"
            )
        event_id = event.get("event_id")
        if not isinstance(event_id, str) or not event_id or event_id in seen_event_ids:
            raise FinalDatasetError(f"Missing or duplicate event_id at history event {index}")
        seen_event_ids.add(event_id)
        if event.get("decision") not in DECISIONS:
            raise FinalDatasetError(f"Invalid decision at history event {index}")
        if not isinstance(event.get("reason"), str) or not event["reason"].strip():
            raise FinalDatasetError(f"Missing reason at history event {index}")
        if not isinstance(event.get("reviewer"), str) or not event["reviewer"].strip():
            raise FinalDatasetError(f"Missing reviewer at history event {index}")
        if event.get("split") not in {"train", "validation"}:
            raise FinalDatasetError(f"Invalid split at history event {index}")
        if not isinstance(event.get("stable_conversation_id"), str) or not event["stable_conversation_id"]:
            raise FinalDatasetError(f"Missing stable_conversation_id at history event {index}")
        timestamp = event.get("timestamp_utc")
        try:
            datetime.fromisoformat(str(timestamp))
        except ValueError as exc:
            raise FinalDatasetError(f"Invalid timestamp at history event {index}") from exc
        latest[event["stable_conversation_id"]] = event
    return events, latest


def _validate_history_chain(
    baseline_rows: list[dict[str, Any]], events: list[dict[str, Any]]
) -> None:
    """Replay events against baseline decisions, verifying previous-state links."""
    current = {
        row["stable_conversation_id"]: (row.get("decision"), row.get("reason"))
        for row in baseline_rows
    }
    for event in events:
        sid = event["stable_conversation_id"]
        if sid not in current:
            raise FinalDatasetError(f"Human history references unknown record: {sid}")
        expected_previous = current[sid]
        actual_previous = (event.get("previous_decision"), event.get("previous_reason"))
        if actual_previous != expected_previous:
            raise FinalDatasetError(
                f"Human history chain is inconsistent for {sid} at sequence {event.get('sequence')}"
            )
        current[sid] = (event["decision"], event["reason"])


def _assistant_heuristic_category(record: dict[str, Any]) -> str:
    messages = record.get("messages")
    if not isinstance(messages, list):
        return "uncertain"
    texts = [
        message["content"]
        for message in messages
        if isinstance(message, dict)
        and message.get("role") == "assistant"
        and isinstance(message.get("content"), str)
    ]
    if not texts:
        return "uncertain"
    label, _evidence = classify_message_language("\n".join(texts))
    return label if label in LANGUAGE_LABELS else "uncertain"


def _content_key(record: dict[str, Any]) -> str:
    return d2._json_text(record.get("messages"))


def _empty_token_distribution() -> dict[str, Any]:
    zeros = {label: 0 for label in LANGUAGE_LABELS}
    return {
        "assistant_content_tokens_by_language": dict(zeros),
        "closing_eot_tokens_by_language": dict(zeros),
        "total_supervised_tokens_by_language": dict(zeros),
        "total_supervised_tokens": 0,
        "language_percentages": {
            label: {"count": 0, "percentage": 0.0} for label in LANGUAGE_LABELS
        },
        "assistant_content_token_total": 0,
        "closing_eot_token_total": 0,
        "structurally_usable_conversations": 0,
    }


def _split_analysis(
    split: str, sources: list[dict[str, Any]], tokenizer: GPT2Tokenizer
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return (B1 token distribution, content-token length stats) for one split."""
    if not sources:
        return _empty_token_distribution(), {
            "records": 0,
            "content_tokens_min": 0,
            "content_tokens_mean": 0.0,
            "content_tokens_max": 0,
            "records_over_1024_content_tokens": 0,
        }
    with tempfile.TemporaryDirectory(prefix="final-dataset-analysis-") as temporary_dir:
        staged = Path(temporary_dir) / f"{split}.jsonl"
        staged.write_bytes(b"".join(source["raw_line"] for source in sources))
        analysis, _ = analyze_splits({split: staged}, tokenizer=tokenizer)
    usable = analysis["dataset_totals"]["by_split"][split]["structurally_usable_for_sft"]
    if usable != len(sources):
        raise FinalDatasetError(
            f"{len(sources) - usable} human-approved {split} records are not "
            "structurally usable for SFT; no dataset was written."
        )
    distribution = analysis["language_diagnostics"]["assistant_token_distribution"][split]
    lengths = [
        sum(
            len(tokenizer.encode(message["content"]))
            for message in source["record"].get("messages", [])
            if isinstance(message, dict) and isinstance(message.get("content"), str)
        )
        for source in sources
    ]
    return distribution, {
        "records": len(lengths),
        "content_tokens_min": min(lengths),
        "content_tokens_mean": round(sum(lengths) / len(lengths), 2),
        "content_tokens_max": max(lengths),
        "records_over_1024_content_tokens": sum(1 for value in lengths if value > 1024),
        "note": (
            "Content-token lengths sum GPT-2 BPE tokens over all message "
            "contents. The trainer's serialized context enforcement remains "
            "authoritative; counts over 1024 are reported, not silently kept "
            "as trainable."
        ),
    }


def build_final_dataset(
    manifest_path: str | Path = DEFAULT_MANIFEST,
    human_history_path: str | Path = DEFAULT_HUMAN_HISTORY,
    baseline_manifest_path: str | Path | None = DEFAULT_BASELINE_MANIFEST,
    train_path: str | Path = d2.DEFAULT_TRAIN,
    validation_path: str | Path = d2.DEFAULT_VALIDATION,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
    *,
    min_train: int = 2000,
    min_validation: int = 250,
    expected_source_sha256: dict[str, str] | None = None,
    overwrite: bool = False,
) -> dict[str, Any]:
    if min_train < 1 or min_validation < 1:
        raise FinalDatasetError("Readiness thresholds must be at least 1")
    expected = {k: v.upper() for k, v in (expected_source_sha256 or EXPECTED_SOURCE_SHA256).items()}

    split_paths = {
        "train": d2._resolve_path(train_path),
        "validation": d2._resolve_path(validation_path),
    }
    source_records, source_hashes = d2._read_sources(split_paths)
    for split, expected_hash in expected.items():
        if source_hashes.get(split, "").upper() != expected_hash:
            raise FinalDatasetError(
                f"Source {split} SHA-256 {source_hashes.get(split)} does not match "
                "the expected protected-source hash; refusing to build."
            )

    manifest_rows = d2._read_manifest(Path(manifest_path))
    manifest_by_id = d2._validate_manifest_rows(manifest_rows, source_records, source_hashes)

    events, latest_human = load_human_history(Path(human_history_path))
    if baseline_manifest_path is not None:
        baseline_rows = d2._read_manifest(Path(baseline_manifest_path))
        _validate_history_chain(baseline_rows, events)

    # The overlay manifest must agree with the latest human event per record.
    for sid, event in latest_human.items():
        row = manifest_by_id.get(sid)
        if row is None:
            raise FinalDatasetError(f"Human history references record absent from manifest: {sid}")
        if row["split"] != event["split"]:
            raise FinalDatasetError(f"Split mismatch between history and manifest for {sid}")
        if row.get("decision") != event["decision"] or row.get("reason") != event["reason"]:
            raise FinalDatasetError(
                f"Manifest decision/reason does not match latest human event for {sid}; "
                "rebuild the overlay manifest from the human history first."
            )

    approved_by_split: dict[str, list[dict[str, Any]]] = {"train": [], "validation": []}
    for source in source_records.values():
        event = latest_human.get(source["stable_conversation_id"])
        if event is not None and event["decision"] == "include":
            approved_by_split[source["split"]].append(source)
    for split in approved_by_split:
        approved_by_split[split].sort(key=lambda source: source["line_number"])

    # Provenance-based exclusion accounting over every source record.
    exclusion_counts: Counter = Counter()
    ai_baseline_includes: list[str] = []
    for source in source_records.values():
        sid = source["stable_conversation_id"]
        split = source["split"]
        event = latest_human.get(sid)
        manifest_decision = manifest_by_id[sid].get("decision")
        if event is not None:
            category = f"human_{event['decision']}"
        elif manifest_decision == "include":
            category = "ai_baseline_include_not_human_approved"
            ai_baseline_includes.append(sid)
        elif manifest_decision == "exclude":
            category = "ai_baseline_exclude_not_human"
        elif manifest_decision == "needs_review":
            category = "ai_baseline_needs_review"
        else:
            category = "unreviewed_no_decision"
        exclusion_counts[(split, category)] += 1
        exclusion_counts[("all", category)] += 1

    # Deduplication, cross-split leakage, and encoding checks on approved records.
    seen_content: dict[str, str] = {}
    duplicate_ids: Counter = Counter()
    for split in ("train", "validation"):
        ids = [
            source["conversation_id"]
            for source in approved_by_split[split]
            if source["conversation_id"] is not None
        ]
        duplicate_ids[split] = len(ids) - len(set(ids))
        for source in approved_by_split[split]:
            key = _content_key(source["record"])
            if key in seen_content:
                raise FinalDatasetError(
                    "Duplicate approved conversation content "
                    f"({source['stable_conversation_id']} duplicates "
                    f"{seen_content[key]}); refusing to build."
                )
            seen_content[key] = source["stable_conversation_id"]
            for message in source["record"].get("messages", []):
                if isinstance(message, dict) and "\ufffd" in str(message.get("content", "")):
                    raise FinalDatasetError(
                        "Unicode replacement character in approved record "
                        f"{source['stable_conversation_id']}; refusing to build."
                    )

    tokenizer = GPT2Tokenizer()
    distributions: dict[str, Any] = {}
    token_lengths: dict[str, Any] = {}
    for split in ("train", "validation"):
        distributions[split], token_lengths[split] = _split_analysis(
            split, approved_by_split[split], tokenizer
        )

    train_bytes = b"".join(s["raw_line"] for s in approved_by_split["train"])
    validation_bytes = b"".join(s["raw_line"] for s in approved_by_split["validation"])
    approval_rows = []
    for split in ("train", "validation"):
        for source in approved_by_split[split]:
            sid = source["stable_conversation_id"]
            event = latest_human[sid]
            approval_rows.append({
                "stable_conversation_id": sid,
                "conversation_id": source["conversation_id"],
                "split": split,
                "source_file": source["source_file"],
                "source_line_number": source["line_number"],
                "source_sha256": source_hashes[split].upper(),
                "decision": "include",
                "provenance": "human_d3_1_latest_event",
                "reviewer": event["reviewer"],
                "timestamp_utc": event["timestamp_utc"],
                "event_id": event["event_id"],
                "reason": event["reason"],
            })

    blockers: list[str] = []
    if len(approved_by_split["train"]) < min_train:
        blockers.append(
            f"human-approved train records {len(approved_by_split['train'])} < required {min_train}"
        )
    if len(approved_by_split["validation"]) < min_validation:
        blockers.append(
            "human-approved validation records "
            f"{len(approved_by_split['validation'])} < required {min_validation}"
        )
    unresolved = sum(
        count for (_split, category), count in exclusion_counts.items()
        if _split == "all" and not category.startswith("human_include")
    )
    status = "READY" if not blockers else "NOT READY"

    language_distribution = {
        "schema_version": 1,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "classifier": (
            "Existing B1 classify_message_language heuristic on actual assistant "
            "text; heuristic labels are not semantic language identification "
            "and do not prove fluency or quality."
        ),
        "records_by_split": {
            split: len(approved_by_split[split]) for split in ("train", "validation")
        },
        "records_by_assistant_heuristic_language": {
            split: dict(Counter(
                _assistant_heuristic_category(source["record"])
                for source in approved_by_split[split]
            ))
            for split in ("train", "validation")
        },
        "assistant_token_distribution_by_split": distributions,
        "human_reviewed_language_token_counts_by_split": {
            split: d2._human_reviewed_token_counts(
                approved_by_split[split], manifest_by_id, tokenizer
            )
            for split in ("train", "validation")
        },
        "tracked_separately": list(LANGUAGE_LABELS),
    }
    token_distribution = {
        "schema_version": 1,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "supervised_assistant_tokens_by_split": {
            split: {
                "total": distributions[split]["total_supervised_tokens"],
                "by_language": distributions[split]["total_supervised_tokens_by_language"],
            }
            for split in ("train", "validation")
        },
        "content_token_lengths_by_split": token_lengths,
        "context_limit": 1024,
        "note": (
            "Supervised totals follow B1: assistant content BPE tokens plus "
            "the closing EOT label for records ending in an assistant message."
        ),
    }
    exclusion_report = {
        "schema_version": 1,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "total_source_records": len(source_records),
        "unresolved_or_not_human_approved_records": unresolved,
        "counts_by_split_and_category": {
            f"{split}|{category}": count
            for (split, category), count in sorted(exclusion_counts.items())
        },
        "ai_baseline_include_record_ids_excluded": sorted(ai_baseline_includes),
        "duplicate_original_id_extras_in_approved": dict(duplicate_ids),
        "note": (
            "Only latest human include events enter the dataset. AI-baseline "
            "and heuristic candidate decisions are reported here, never "
            "converted into human approval."
        ),
    }
    readiness_report = {
        "schema_version": 1,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": status,
        "training_authorized": status == "READY",
        "thresholds": {"min_train": min_train, "min_validation": min_validation},
        "approved_records": {
            "train": len(approved_by_split["train"]),
            "validation": len(approved_by_split["validation"]),
            "provenance": "latest D3.1 human include events only",
        },
        "human_history_events": len(events),
        "unresolved_or_not_human_approved_records": unresolved,
        "checks": {
            "source_hashes_match_expected": True,
            "manifest_covers_all_source_records": True,
            "human_history_chain_valid": baseline_manifest_path is not None,
            "manifest_matches_latest_human_events": True,
            "no_duplicate_approved_content": True,
            "no_cross_split_content_overlap": True,
            "no_unicode_replacement_characters": True,
            "validation_isolated_from_training": True,
        },
        "blockers": blockers,
        "next_human_review_actions": [
            "Resume the D3.1 session (review_dataset_d3_1.py resume); finish the active batch first.",
            "Review separate train and validation batches with explicit include/exclude/needs_review reasons.",
            "Export D3.1 decisions, rebuild the overlay manifest, then rerun this builder into a fresh output directory.",
        ] if status != "READY" else [],
    }
    build_report = {
        "schema_version": 1,
        "generated_at_utc": readiness_report["generated_at_utc"],
        "status": status,
        "source_files": {
            split: {"path": d2._source_name(split_paths[split]), "sha256": source_hashes[split].upper()}
            for split in ("train", "validation")
        },
        "manifest_path": d2._source_name(Path(manifest_path)),
        "human_history_path": d2._source_name(Path(human_history_path)),
        "baseline_manifest_path": (
            d2._source_name(Path(baseline_manifest_path)) if baseline_manifest_path else None
        ),
        "source_records": len(source_records),
        "approved_train_records": len(approved_by_split["train"]),
        "approved_validation_records": len(approved_by_split["validation"]),
        "derived_train_sha256": _sha256_bytes(train_bytes),
        "derived_validation_sha256": _sha256_bytes(validation_bytes),
        "validation_data_used_for_training": False,
        "original_record_content_preserved": True,
        "explicit_human_approval_only": True,
    }
    readiness_markdown = (
        "# Final dataset readiness\n\n"
        f"Status: **{status}**\n\n"
        f"- Approved train: {len(approved_by_split['train'])} (required >= {min_train})\n"
        f"- Approved validation: {len(approved_by_split['validation'])} (required >= {min_validation})\n"
        f"- Human history events: {len(events)}\n"
        f"- Unresolved / not human-approved: {unresolved}\n\n"
        + (
            "Training is authorized by this report's thresholds only when "
            "status is READY and a separate launch decision is recorded.\n"
            if status == "READY"
            else "## Blockers\n\n"
            + "".join(f"- {blocker}\n" for blocker in blockers)
            + "\n**Do not train from this build.** Resume human review, export "
            "decisions, rebuild the overlay manifest, and rerun the builder "
            "into a fresh output directory.\n"
        )
    )

    def _json_bytes(payload: dict[str, Any]) -> bytes:
        return (json.dumps(payload, ensure_ascii=False, indent=2) + "\n").encode("utf-8")

    outputs: dict[str, bytes] = {
        "train.jsonl": train_bytes,
        "validation.jsonl": validation_bytes,
        "approval_manifest.jsonl": "".join(
            json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in approval_rows
        ).encode("utf-8"),
        "language_distribution.json": _json_bytes(language_distribution),
        "token_distribution.json": _json_bytes(token_distribution),
        "exclusion_report.json": _json_bytes(exclusion_report),
        "readiness_report.json": _json_bytes(readiness_report),
        "readiness_report.md": readiness_markdown.encode("utf-8"),
        "build_report.json": _json_bytes(build_report),
    }
    sha_manifest = {
        "schema_version": 1,
        "generated_at_utc": readiness_report["generated_at_utc"],
        "source_sha256": {split: source_hashes[split].upper() for split in ("train", "validation")},
        "input_sha256": {
            "manifest": d2._sha256_file(Path(manifest_path)).upper(),
            "human_history": d2._sha256_file(Path(human_history_path)).upper(),
            "baseline_manifest": (
                d2._sha256_file(Path(baseline_manifest_path)).upper()
                if baseline_manifest_path else None
            ),
        },
        "output_sha256": {
            name: _sha256_bytes(content) for name, content in sorted(outputs.items())
        },
        "note": "sha256_manifest.json is not listed inside itself.",
    }
    outputs["sha256_manifest.json"] = _json_bytes(sha_manifest)
    d2._write_outputs_safely(
        Path(output_dir), outputs, FINAL_FILES, overwrite, list(split_paths.values())
    )
    return {
        **build_report,
        "readiness_status": status,
        "blockers": blockers,
        "output_dir": str(output_dir),
        "unresolved_or_not_human_approved_records": unresolved,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--human-history", type=Path, default=DEFAULT_HUMAN_HISTORY)
    parser.add_argument("--baseline-manifest", type=Path, default=DEFAULT_BASELINE_MANIFEST)
    parser.add_argument("--train", type=Path, default=d2.DEFAULT_TRAIN)
    parser.add_argument("--validation", type=Path, default=d2.DEFAULT_VALIDATION)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--min-train", type=int, default=2000)
    parser.add_argument("--min-validation", type=int, default=250)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    try:
        report = build_final_dataset(
            manifest_path=args.manifest,
            human_history_path=args.human_history,
            baseline_manifest_path=args.baseline_manifest,
            train_path=args.train,
            validation_path=args.validation,
            output_dir=args.output_dir,
            min_train=args.min_train,
            min_validation=args.min_validation,
            overwrite=args.overwrite,
        )
    except (FinalDatasetError, d2.DatasetReviewError, FileNotFoundError, FileExistsError) as exc:
        parser.exit(2, f"error: {exc}\n")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if report["readiness_status"] != "READY":
        print(
            "error: dataset is NOT READY (thresholds unmet); "
            "reports were written for inspection -- do not train from this build.",
            file=sys.stderr,
        )
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
