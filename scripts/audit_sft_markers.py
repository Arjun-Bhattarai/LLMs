"""Report suspicious standalone `nan` and Unicode replacement markers in SFT JSONL."""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any


STANDALONE_NAN = re.compile(r"(?<!\w)nan(?!\w)", re.IGNORECASE)


def audit_jsonl(path: str | Path) -> tuple[int, list[dict[str, Any]]]:
    source_path = Path(path)
    findings: list[dict[str, Any]] = []
    record_count = 0

    with source_path.open("r", encoding="utf-8") as source:
        for line_number, line in enumerate(source, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"Invalid JSON in {source_path} at line {line_number}: {error}"
                ) from error
            if not isinstance(record, dict) or not isinstance(record.get("messages"), list):
                raise ValueError(
                    f"Expected a conversation with a messages list in "
                    f"{source_path} at line {line_number}"
                )
            record_count += 1

            for message_index, message in enumerate(record["messages"]):
                if not isinstance(message, dict):
                    raise ValueError(
                        f"Expected a message object in {source_path} at line "
                        f"{line_number}, message {message_index}"
                    )
                content = message.get("content")
                if not isinstance(content, str):
                    continue
                reasons = []
                if STANDALONE_NAN.search(content):
                    reasons.append("standalone_nan")
                if "\ufffd" in content:
                    reasons.append("unicode_replacement_character")
                if reasons:
                    findings.append(
                        {
                            "conversation_id": record.get(
                                "conversation_id",
                                record.get("id"),
                            ),
                            "line_number": line_number,
                            "message_index": message_index,
                            "role": message.get("role"),
                            "reasons": reasons,
                        }
                    )

    return record_count, findings


def audit_splits(split_paths: dict[str, str | Path]) -> dict[str, Any]:
    report: dict[str, Any] = {
        "inputs": {},
        "summary": {},
        "findings": [],
    }

    for split, path in split_paths.items():
        record_count, findings = audit_jsonl(path)
        reason_counts = Counter(
            reason for finding in findings for reason in finding["reasons"]
        )
        report["inputs"][split] = str(Path(path))
        report["summary"][split] = {
            "records_scanned": record_count,
            "records_flagged": len({finding["line_number"] for finding in findings}),
            "messages_flagged": len(findings),
            "reason_message_counts": dict(sorted(reason_counts.items())),
        }
        report["findings"].extend(
            {"split": split, **finding} for finding in findings
        )
    return report


def write_report(
    report: dict[str, Any],
    output_path: str | Path,
    input_paths: list[str | Path],
) -> None:
    destination = Path(output_path)
    resolved_inputs = {Path(path).resolve() for path in input_paths}
    if destination.resolve() in resolved_inputs:
        raise ValueError("Audit report output must not overwrite an input JSONL file.")
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def main(argv: list[str] | None = None) -> dict[str, Any]:
    parser = argparse.ArgumentParser(
        description="Create a non-destructive report of suspicious SFT message markers."
    )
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
        "--output",
        type=Path,
        default=Path("results/sft_marker_audit.json"),
    )
    args = parser.parse_args(argv)
    report = audit_splits(
        {
            "train": args.train_path,
            "validation": args.validation_path,
        }
    )
    write_report(
        report,
        args.output,
        [args.train_path, args.validation_path],
    )
    print(f"Marker audit report written to {args.output}")
    return report


if __name__ == "__main__":
    main()
