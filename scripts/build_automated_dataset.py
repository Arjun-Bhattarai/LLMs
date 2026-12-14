"""Build an automated-validation dataset (owner-approved policy change, 2026-12-14).

This is the automated counterpart of ``build_final_dataset.py``. It exists
because the project owner explicitly chose an automated-only policy over
per-record human approval. Provenance is therefore labelled
``automated_validation_v1`` everywhere -- never ``human`` -- and the two
builders must never be mixed in one output directory.

Eligibility is deterministic and conservative. A record is excluded when
ANY rule fires:

- ``not_sft_structurally_usable`` -- role sequence fails the existing B1
  ``_sft_compatible`` check, messages are malformed/empty, or there is no
  non-empty assistant response.
- ``unicode_replacement_character`` / ``control_character`` /
  ``standalone_nan_marker`` -- encoding/corruption markers in any message.
- ``think_block_present`` -- assistant contains a ``<think`` block. The
  project has no agreed policy for training on internal reasoning text, so
  the automated pool excludes these records entirely.
- ``translation_task`` -- any user turn is a translation-task candidate
  (existing B1 detector). Automated rules cannot verify semantic
  translation correctness, so these are excluded rather than guessed.
- ``language_mismatch_candidate`` / ``broken_translation_candidate`` --
  per-turn B1 language-pair assessment (system instruction, explicit
  output target, and user language vs assistant language).
- ``uncertain_assistant_language`` -- any assistant message classifies as
  ``uncertain`` under the B1 heuristic.
- Quality flags from the existing B1 ``_quality_flags`` (incomplete,
  repetitive, prompt-echo, nonsensical/corrupted-text candidates).
- ``over_context_length`` -- summed GPT-2 BPE content tokens over all
  messages exceed the 1,024-token context limit.
- ``duplicate_content`` -- exact canonical message fingerprint already
  seen (within or across splits; first eligible occurrence wins).

Deterministic passing is NOT semantic quality proof: factual correctness,
natural Nepali phrasing, and translation adequacy are not established by
these rules. ``readiness_report`` states this explicitly. The CLI refuses
to run without ``--i-understand-this-is-automated-not-human``.

No source dataset, manifest, history, or checkpoint is modified. Outputs
are written only to a fresh output directory (refuses overwrites).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import tempfile
import unicodedata
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

import dataset_review_d2 as d2  # noqa: E402
from audit_bilingual_sft import (  # noqa: E402
    LANGUAGE_LABELS,
    _canonical_fingerprint,
    _quality_flags,
    _sft_compatible,
    analyze_splits,
    assess_language_pair,
    classify_message_language,
)
from llm.preprocessing.bpe import GPT2Tokenizer  # noqa: E402

VALIDATOR_VERSION = "automated_validation_v1"
PROVENANCE = "automated_validation_v1"
DEFAULT_OUTPUT_DIR = ROOT / "data" / "experiments" / "final_dataset_automated"
EXPECTED_SOURCE_SHA256 = {
    "train": "3939BEE6762EF2CA310D9BEFDC3D235E05DCB703B352F834DA34617BEB2EBCB9",
    "validation": "C31700517E6C154DA238F2FE53317097CF861103281E04201498396022B1AC49",
}
FINAL_FILES = {
    "train.jsonl",
    "validation.jsonl",
    "automated_approval_manifest.jsonl",
    "sha256_manifest.json",
    "language_distribution.json",
    "token_distribution.json",
    "exclusion_report.json",
    "validation_report.json",
    "readiness_report.json",
    "readiness_report.md",
    "build_report.json",
}
_STANDALONE_NAN_RE = re.compile(r"(?<![A-Za-z])nan(?![A-Za-z])", re.IGNORECASE)
_CONTEXT_LIMIT = 1024


class AutomatedDatasetError(ValueError):
    """Raised when automated-build inputs or output state are unsafe."""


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


def evaluate_record(
    record: dict[str, Any], tokenizer: GPT2Tokenizer
) -> tuple[bool, list[str], dict[str, Any]]:
    """Apply every cheap deterministic rule; tokenize only if cheap rules pass."""
    reasons: list[str] = []
    messages = record.get("messages")
    details: dict[str, Any] = {}
    if not isinstance(messages, list) or not messages:
        return False, ["not_sft_structurally_usable"], details
    roles: list[str | None] = []
    contents: list[str] = []
    malformed = False
    for message in messages:
        if not isinstance(message, dict):
            malformed = True
            break
        roles.append(message.get("role") if isinstance(message.get("role"), str) else None)
        content = message.get("content")
        if not isinstance(content, str):
            malformed = True
            break
        contents.append(content)
    if malformed or not _sft_compatible(roles):
        reasons.append("not_sft_structurally_usable")
    assistant_texts = [
        message["content"]
        for message in messages
        if isinstance(message, dict)
        and message.get("role") == "assistant"
        and isinstance(message.get("content"), str)
    ] if not malformed else []
    if not malformed and (not assistant_texts or any(not t.strip() for t in assistant_texts)):
        if "not_sft_structurally_usable" not in reasons:
            reasons.append("not_sft_structurally_usable")

    if not malformed:
        joined = "\n".join(contents)
        if "\ufffd" in joined:
            reasons.append("unicode_replacement_character")
        if any(
            unicodedata.category(char) == "Cc" and char not in "\n\r\t"
            for char in joined
        ):
            reasons.append("control_character")
        if _STANDALONE_NAN_RE.search(joined):
            reasons.append("standalone_nan_marker")
        if any("<think" in text.casefold() for text in assistant_texts):
            reasons.append("think_block_present")

        system_text = "\n".join(
            message["content"]
            for message in messages
            if isinstance(message, dict) and message.get("role") == "system"
        )
        categories = {
            classify_message_language(text)[0] for text in assistant_texts
        }
        details["assistant_language_categories"] = sorted(categories)
        if "uncertain" in categories:
            reasons.append("uncertain_assistant_language")

        last_user_text = ""
        for message in messages:
            if message["role"] == "user":
                last_user_text = message["content"]
            elif message["role"] == "assistant":
                pair = assess_language_pair(last_user_text, message["content"], system_text)
                if pair["translation_task_candidate"]:
                    reasons.append("translation_task")
                if pair["broken_translation_candidate"]:
                    reasons.append("broken_translation_candidate")
                if pair["language_mismatch_candidate"]:
                    reasons.append("language_mismatch_candidate")
                for flag in _quality_flags(message["content"], last_user_text):
                    reasons.append(flag)

    reasons = sorted(set(reasons))
    if reasons:
        return False, reasons, details
    total_tokens = sum(len(tokenizer.encode(content)) for content in contents)
    details["content_tokens"] = total_tokens
    if total_tokens > _CONTEXT_LIMIT:
        return False, ["over_context_length"], details
    return True, [], details


def _empty_token_distribution() -> dict[str, Any]:
    zeros = {label: 0 for label in LANGUAGE_LABELS}
    return {
        "assistant_content_tokens_by_language": dict(zeros),
        "closing_eot_tokens_by_language": dict(zeros),
        "total_supervised_tokens_by_language": dict(zeros),
        "total_supervised_tokens": 0,
        "language_percentages": {label: {"count": 0, "percentage": 0.0} for label in LANGUAGE_LABELS},
        "assistant_content_token_total": 0,
        "closing_eot_token_total": 0,
        "structurally_usable_conversations": 0,
    }


def _split_token_distribution(
    split: str, sources: list[dict[str, Any]], tokenizer: GPT2Tokenizer
) -> dict[str, Any]:
    if not sources:
        return _empty_token_distribution()
    with tempfile.TemporaryDirectory(prefix="automated-dataset-analysis-") as tmp:
        staged = Path(tmp) / f"{split}.jsonl"
        staged.write_bytes(b"".join(s["raw_line"] for s in sources))
        analysis, _ = analyze_splits({split: staged}, tokenizer=tokenizer)
    usable = analysis["dataset_totals"]["by_split"][split]["structurally_usable_for_sft"]
    if usable != len(sources):
        raise AutomatedDatasetError(
            f"{len(sources) - usable} automated-eligible {split} records failed "
            "structural re-check; refusing to write."
        )
    return analysis["language_diagnostics"]["assistant_token_distribution"][split]


def build_automated_dataset(
    train_path: str | Path = d2.DEFAULT_TRAIN,
    validation_path: str | Path = d2.DEFAULT_VALIDATION,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
    *,
    min_train: int = 2000,
    min_validation: int = 250,
    expected_source_sha256: dict[str, str] | None = None,
    acknowledge_automated: bool = False,
    overwrite: bool = False,
) -> dict[str, Any]:
    if not acknowledge_automated:
        raise AutomatedDatasetError(
            "Refusing to build: automated policy must be acknowledged with "
            "--i-understand-this-is-automated-not-human. Automated-validated "
            "records are never human approvals."
        )
    if min_train < 1 or min_validation < 1:
        raise AutomatedDatasetError("Readiness thresholds must be at least 1")
    expected = {k: v.upper() for k, v in (expected_source_sha256 or EXPECTED_SOURCE_SHA256).items()}
    split_paths = {
        "train": d2._resolve_path(train_path),
        "validation": d2._resolve_path(validation_path),
    }
    source_records, source_hashes = d2._read_sources(split_paths)
    for split, expected_hash in expected.items():
        if source_hashes.get(split, "").upper() != expected_hash:
            raise AutomatedDatasetError(
                f"Source {split} SHA-256 does not match the expected "
                "protected-source hash; refusing to build."
            )

    tokenizer = GPT2Tokenizer()
    eligible: dict[str, list[dict[str, Any]]] = {"train": [], "validation": []}
    eligible_details: dict[str, dict[str, Any]] = {}
    exclusion_counts: Counter = Counter()
    seen_fingerprints: dict[str, str] = {}
    duplicate_original_ids: Counter = Counter()
    ordered_sources = sorted(
        source_records.values(),
        key=lambda s: (0 if s["split"] == "train" else 1, s["line_number"]),
    )
    for source in ordered_sources:
        split = source["split"]
        passes, reasons, details = evaluate_record(source["record"], tokenizer)
        if passes:
            fingerprint = _canonical_fingerprint(source["record"]["messages"], normalize=False)
            if fingerprint in seen_fingerprints:
                passes, reasons = False, ["duplicate_content"]
            else:
                seen_fingerprints[fingerprint] = source["stable_conversation_id"]
                eligible[split].append(source)
                eligible_details[source["stable_conversation_id"]] = details
        if not passes:
            for reason in reasons:
                exclusion_counts[(split, reason)] += 1
                exclusion_counts[("all", reason)] += 1
            exclusion_counts[(split, "excluded_total")] += 1
            exclusion_counts[("all", "excluded_total")] += 1
    for split in ("train", "validation"):
        ids = [s["conversation_id"] for s in eligible[split] if s["conversation_id"] is not None]
        duplicate_original_ids[split] = len(ids) - len(set(ids))

    distributions = {
        split: _split_token_distribution(split, eligible[split], tokenizer)
        for split in ("train", "validation")
    }
    train_bytes = b"".join(s["raw_line"] for s in eligible["train"])
    validation_bytes = b"".join(s["raw_line"] for s in eligible["validation"])

    approval_rows = []
    for split in ("train", "validation"):
        for source in eligible[split]:
            approval_rows.append({
                "stable_conversation_id": source["stable_conversation_id"],
                "conversation_id": source["conversation_id"],
                "split": split,
                "source_file": source["source_file"],
                "source_line_number": source["line_number"],
                "source_sha256": source_hashes[split].upper(),
                "decision": "automated_include",
                "provenance": PROVENANCE,
                "validator_version": VALIDATOR_VERSION,
                "assistant_language_categories": eligible_details[source["stable_conversation_id"]].get(
                    "assistant_language_categories", []
                ),
                "content_tokens": eligible_details[source["stable_conversation_id"]].get("content_tokens"),
                "checks_passed": [
                    "sft_structurally_usable", "encoding_clean", "no_corruption_markers",
                    "no_think_block", "not_translation_task", "language_pair_consistent",
                    "assistant_language_certain", "no_b1_quality_flags",
                    "within_context_length", "not_duplicate_content",
                ],
            })

    blockers: list[str] = []
    if len(eligible["train"]) < min_train:
        blockers.append(f"automated-eligible train records {len(eligible['train'])} < required {min_train}")
    if len(eligible["validation"]) < min_validation:
        blockers.append(
            f"automated-eligible validation records {len(eligible['validation'])} < required {min_validation}"
        )
    status = "AUTOMATED_READY" if not blockers else "NOT READY"
    generated_at = datetime.now(timezone.utc).isoformat()

    language_distribution = {
        "schema_version": 1,
        "generated_at_utc": generated_at,
        "provenance": PROVENANCE,
        "classifier": (
            "Existing B1 classify_message_language heuristic on actual assistant "
            "text; heuristic labels are not semantic language identification."
        ),
        "records_by_split": {s: len(eligible[s]) for s in ("train", "validation")},
        "records_by_assistant_heuristic_language": {
            s: dict(Counter(_assistant_heuristic_category(x["record"]) for x in eligible[s]))
            for s in ("train", "validation")
        },
        "assistant_token_distribution_by_split": distributions,
        "tracked_separately": list(LANGUAGE_LABELS),
    }
    token_distribution = {
        "schema_version": 1,
        "generated_at_utc": generated_at,
        "provenance": PROVENANCE,
        "supervised_assistant_tokens_by_split": {
            s: {
                "total": distributions[s]["total_supervised_tokens"],
                "by_language": distributions[s]["total_supervised_tokens_by_language"],
            }
            for s in ("train", "validation")
        },
        "context_limit": _CONTEXT_LIMIT,
        "note": "B1 supervised totals: assistant content BPE tokens plus closing EOT for records ending in an assistant message.",
    }
    exclusion_report = {
        "schema_version": 1,
        "generated_at_utc": generated_at,
        "provenance": PROVENANCE,
        "total_source_records": len(source_records),
        "eligible_records": {s: len(eligible[s]) for s in ("train", "validation")},
        "counts_by_split_and_reason": {
            f"{split}|{reason}": count for (split, reason), count in sorted(exclusion_counts.items())
        },
        "duplicate_original_id_extras_in_eligible": dict(duplicate_original_ids),
        "note": (
            "A record may carry several exclusion reasons; excluded_total counts "
            "each excluded record once per split."
        ),
    }
    validation_report = {
        "schema_version": 1,
        "generated_at_utc": generated_at,
        "validator_version": VALIDATOR_VERSION,
        "provenance": PROVENANCE,
        "is_human_approval": False,
        "rules": [
            "sft_structurally_usable", "encoding_clean_no_replacement_or_control",
            "no_standalone_nan_marker", "no_think_block", "not_translation_task",
            "language_pair_consistent", "assistant_language_certain",
            "no_b1_quality_flags", "within_1024_content_tokens", "not_duplicate_content",
        ],
        "limitations": [
            "Deterministic rules do not establish factual correctness, natural Nepali phrasing, or translation adequacy.",
            "Language labels are B1 heuristics and can misclassify code-switching, loanwords, and Romanized Nepali.",
            "Translation-task and <think>-block records are excluded entirely under this policy.",
        ],
        "eligible_by_split": {s: len(eligible[s]) for s in ("train", "validation")},
        "exclusion_counts_by_split_and_reason": exclusion_report["counts_by_split_and_reason"],
    }
    readiness_report = {
        "schema_version": 1,
        "generated_at_utc": generated_at,
        "status": status,
        "provenance": PROVENANCE,
        "is_human_approval": False,
        "training_authorized_by_this_report": status == "AUTOMATED_READY",
        "thresholds": {"min_train": min_train, "min_validation": min_validation},
        "eligible_records": {s: len(eligible[s]) for s in ("train", "validation")},
        "checks": {
            "source_hashes_match_expected": True,
            "validation_isolated_from_training": True,
            "no_duplicate_content_within_or_across_splits": True,
            "no_unicode_replacement_characters_in_eligible": True,
            "human_builder_not_used": True,
        },
        "blockers": blockers,
    }
    build_report = {
        "schema_version": 1,
        "generated_at_utc": generated_at,
        "status": status,
        "provenance": PROVENANCE,
        "validator_version": VALIDATOR_VERSION,
        "source_files": {
            s: {"path": d2._source_name(split_paths[s]), "sha256": source_hashes[s].upper()}
            for s in ("train", "validation")
        },
        "source_records": len(source_records),
        "eligible_train_records": len(eligible["train"]),
        "eligible_validation_records": len(eligible["validation"]),
        "derived_train_sha256": hashlib.sha256(train_bytes).hexdigest().upper(),
        "derived_validation_sha256": hashlib.sha256(validation_bytes).hexdigest().upper(),
        "validation_data_used_for_training": False,
        "original_record_content_preserved": True,
        "explicit_human_approval_only": False,
        "automated_validation_only": True,
    }
    readiness_md = (
        "# Automated dataset readiness\n\n"
        f"Status: **{status}** (provenance: `{PROVENANCE}` — **not human approval**)\n\n"
        f"- Eligible train: {len(eligible['train'])} (required >= {min_train})\n"
        f"- Eligible validation: {len(eligible['validation'])} (required >= {min_validation})\n\n"
        + (
            "Deterministic rules do not prove semantic quality. Training requires a separate launch decision.\n"
            if status == "AUTOMATED_READY"
            else "## Blockers\n\n" + "".join(f"- {b}\n" for b in blockers)
            + "\n**Do not train from this build.**\n"
        )
    )

    def _json_bytes(payload: dict[str, Any]) -> bytes:
        return (json.dumps(payload, ensure_ascii=False, indent=2) + "\n").encode("utf-8")

    outputs: dict[str, bytes] = {
        "train.jsonl": train_bytes,
        "validation.jsonl": validation_bytes,
        "automated_approval_manifest.jsonl": "".join(
            json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in approval_rows
        ).encode("utf-8"),
        "language_distribution.json": _json_bytes(language_distribution),
        "token_distribution.json": _json_bytes(token_distribution),
        "exclusion_report.json": _json_bytes(exclusion_report),
        "validation_report.json": _json_bytes(validation_report),
        "readiness_report.json": _json_bytes(readiness_report),
        "readiness_report.md": readiness_md.encode("utf-8"),
        "build_report.json": _json_bytes(build_report),
    }
    outputs["sha256_manifest.json"] = _json_bytes({
        "schema_version": 1,
        "generated_at_utc": generated_at,
        "provenance": PROVENANCE,
        "source_sha256": {s: source_hashes[s].upper() for s in ("train", "validation")},
        "output_sha256": {
            n: hashlib.sha256(c).hexdigest().upper() for n, c in sorted(outputs.items())
        },
        "note": "sha256_manifest.json is not listed inside itself.",
    })
    d2._write_outputs_safely(
        Path(output_dir), outputs, FINAL_FILES, overwrite, list(split_paths.values())
    )
    return {
        **build_report,
        "readiness_status": status,
        "blockers": blockers,
        "output_dir": str(output_dir),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, default=d2.DEFAULT_TRAIN)
    parser.add_argument("--validation", type=Path, default=d2.DEFAULT_VALIDATION)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--min-train", type=int, default=2000)
    parser.add_argument("--min-validation", type=int, default=250)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--i-understand-this-is-automated-not-human", action="store_true",
        help="Required acknowledgment: output provenance is automated, never human approval.",
    )
    args = parser.parse_args(argv)
    try:
        report = build_automated_dataset(
            train_path=args.train,
            validation_path=args.validation,
            output_dir=args.output_dir,
            min_train=args.min_train,
            min_validation=args.min_validation,
            acknowledge_automated=args.i_understand_this_is_automated_not_human,
            overwrite=args.overwrite,
        )
    except (AutomatedDatasetError, d2.DatasetReviewError, FileNotFoundError, FileExistsError) as exc:
        parser.exit(2, f"error: {exc}\n")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if report["readiness_status"] != "AUTOMATED_READY":
        print("error: automated dataset is NOT READY (thresholds unmet); do not train from this build.", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
