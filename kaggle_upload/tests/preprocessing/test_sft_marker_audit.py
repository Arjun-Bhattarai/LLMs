import json

import pytest

from scripts.audit_sft_markers import audit_jsonl, audit_splits, write_report


def _write_jsonl(path, records):
    path.write_text(
        "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records),
        encoding="utf-8",
    )


def test_audit_flags_standalone_nan_but_not_words_or_identifiers(tmp_path):
    source = tmp_path / "train.jsonl"
    _write_jsonl(
        source,
        [
            {
                "id": "nan-case",
                "messages": [
                    {"role": "user", "content": "The value is NaN."},
                    {
                        "role": "assistant",
                        "content": "banana nanometer nan_value",
                    },
                ],
            }
        ],
    )

    record_count, findings = audit_jsonl(source)

    assert record_count == 1
    assert findings == [
        {
            "conversation_id": "nan-case",
            "line_number": 1,
            "message_index": 0,
            "role": "user",
            "reasons": ["standalone_nan"],
        }
    ]


def test_audit_reports_replacement_and_multiple_flagged_messages(tmp_path):
    source = tmp_path / "train.jsonl"
    _write_jsonl(
        source,
        [
            {
                "conversation_id": "mixed-markers",
                "messages": [
                    {"role": "user", "content": "nan"},
                    {"role": "assistant", "content": "Text \ufffd and nan."},
                ],
            }
        ],
    )

    _, findings = audit_jsonl(source)

    assert [finding["conversation_id"] for finding in findings] == [
        "mixed-markers",
        "mixed-markers",
    ]
    assert [finding["role"] for finding in findings] == ["user", "assistant"]
    assert [finding["reasons"] for finding in findings] == [
        ["standalone_nan"],
        ["standalone_nan", "unicode_replacement_character"],
    ]


def test_audit_preserves_unflagged_input_and_writes_separate_report(tmp_path):
    source = tmp_path / "train.jsonl"
    _write_jsonl(
        source,
        [{"id": "clean", "messages": [{"role": "user", "content": "All good."}]}],
    )
    original_bytes = source.read_bytes()
    report_path = tmp_path / "report.json"

    report = audit_splits({"train": source})
    write_report(report, report_path, [source])

    assert report["summary"]["train"]["records_scanned"] == 1
    assert report["summary"]["train"]["records_flagged"] == 0
    assert report["findings"] == []
    assert json.loads(report_path.read_text(encoding="utf-8")) == report
    assert source.read_bytes() == original_bytes


def test_report_refuses_to_overwrite_an_input_jsonl(tmp_path):
    source = tmp_path / "train.jsonl"
    _write_jsonl(
        source,
        [{"id": "clean", "messages": [{"role": "user", "content": "All good."}]}],
    )
    original_bytes = source.read_bytes()

    with pytest.raises(ValueError, match="must not overwrite an input"):
        write_report({}, source, [source])

    assert source.read_bytes() == original_bytes
