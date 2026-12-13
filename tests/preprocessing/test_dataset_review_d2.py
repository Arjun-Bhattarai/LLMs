import json

import pytest

from llm.preprocessing.bpe import GPT2Tokenizer
from scripts.audit_bilingual_sft import analyze_splits, write_reports
from scripts.dataset_review_d2 import (
    DatasetReviewError,
    _read_manifest,
    apply_manifest_decisions,
    build_approved_dataset,
    generate_review_artifacts,
    set_manifest_decision,
    set_manifest_language_review,
)


def _record(identifier, user, assistant, metadata=None):
    record = {
        "id": identifier,
        "messages": [
            {"role": "system", "content": "Answer helpfully."},
            {"role": "user", "content": user},
            {"role": "assistant", "content": assistant},
        ],
    }
    if metadata is not None:
        record["metadata"] = metadata
    return record


def _write_jsonl(path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records),
        encoding="utf-8",
    )


def _sources_with_audit(tmp_path):
    train = tmp_path / "data" / "train.jsonl"
    validation = tmp_path / "data" / "validation.jsonl"
    train_records = [
        _record(
            "duplicate",
            "नेपालको राजधानी के हो?",
            "The capital of Nepal is Kathmandu.",
            {"language_category": "nepali"},
        ),
        _record("duplicate", "What number is this?", "The result is nan."),
        _record("repeat-1", "Can you help me?", "I am here to help you."),
        _record("repeat-2", "What can you do?", "I am here to help you."),
        _record("repeat-3", "Do you answer questions?", "I am here to help you."),
        _record(
            "approved",
            "नेपालमा Python कसरी प्रयोग गर्ने?",
            "नेपालमा Python उपयोगी छ, thank you.",
        ),
        _record(
            "translation",
            "Translate this sentence into Nepali: Hello.",
            "Hello, how are you?",
        ),
    ]
    validation_records = [
        _record("duplicate", "What is the capital of Nepal?", "Kathmandu is the capital.")
    ]
    _write_jsonl(train, train_records)
    _write_jsonl(validation, validation_records)

    report, review_rows = analyze_splits({"train": train, "validation": validation})
    audit_json, _, audit_review = write_reports(
        report,
        review_rows,
        {"train": train, "validation": validation},
        tmp_path / "b1",
    )
    return train, validation, audit_json, audit_review, train_records, validation_records


def _generate(tmp_path):
    train, validation, audit_json, audit_review, train_rows, validation_rows = (
        _sources_with_audit(tmp_path)
    )
    output = tmp_path / "review"
    report = generate_review_artifacts(
        train, validation, audit_json, audit_review, output
    )
    return (
        train,
        validation,
        output,
        report,
        train_rows,
        validation_rows,
    )


def _read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_queues_match_b1_flags_and_preserve_duplicate_original_ids(tmp_path):
    _, _, output, report, _, _ = _generate(tmp_path)
    mismatch = _read_jsonl(output / "language_mismatch_candidates.jsonl")
    translations = _read_jsonl(output / "broken_translation_candidates.jsonl")
    quality = _read_jsonl(output / "structural_quality_candidates.jsonl")
    manifest = _read_jsonl(output / "review_manifest.jsonl")

    assert len(mismatch) == report["queues"]["language_mismatch_candidates"]["source_b1_count"]
    assert len(translations) == report["queues"]["broken_translation_candidates"]["source_b1_count"]
    assert any("standalone_nan_marker" in row["reasons"] for row in quality)
    assert any("repeated_assistant_response_candidate" in row["reasons"] for row in quality)
    repeated = [
        row for row in quality
        if "repeated_assistant_response_candidate" in row["reasons"]
    ]
    response_hashes = [
        digest
        for row in repeated
        for digest in row["normalized_assistant_response_hashes"]
    ]
    assert any(response_hashes.count(digest) >= 3 for digest in set(response_hashes))
    assert len(manifest) == report["source_record_count"] == 8
    assert all(row["decision"] is None and row["reason"] is None for row in manifest)

    duplicate_rows = [row for row in manifest if row["conversation_id"] == "duplicate"]
    assert len(duplicate_rows) == 3
    assert len({row["stable_conversation_id"] for row in duplicate_rows}) == 3
    assert report["duplicate_original_ids"]["id_values_present_in_both_splits"] == 1
    assert all("metadata" in row["record"] for row in mismatch)
    assert all("heuristic_message_language_labels" in row for row in mismatch)


def test_manifest_decisions_require_reason_and_explicit_replacement(tmp_path):
    _, _, output, _, _, _ = _generate(tmp_path)
    manifest_path = output / "review_manifest.jsonl"
    first_id = _read_jsonl(manifest_path)[0]["stable_conversation_id"]

    with pytest.raises(DatasetReviewError, match="non-empty reason"):
        set_manifest_decision(manifest_path, first_id, "include", " ")
    with pytest.raises(DatasetReviewError, match="Invalid decision"):
        set_manifest_decision(manifest_path, first_id, "approve", "reviewed")

    set_manifest_decision(manifest_path, first_id, "include", "Manually approved.")
    with pytest.raises(DatasetReviewError, match="already has decision"):
        set_manifest_decision(manifest_path, first_id, "exclude", "Changed mind.")
    set_manifest_decision(
        manifest_path,
        first_id,
        "exclude",
        "Changed mind after review.",
        replace_existing=True,
    )
    saved = next(
        row for row in _read_jsonl(manifest_path)
        if row["stable_conversation_id"] == first_id
    )
    assert saved["decision"] == "exclude"
    assert saved["reason"] == "Changed mind after review."


def test_batch_decisions_validate_before_atomic_update(tmp_path):
    _, _, output, _, _, _ = _generate(tmp_path)
    manifest_path = output / "review_manifest.jsonl"
    ids = [
        row["stable_conversation_id"]
        for row in _read_jsonl(manifest_path)[:2]
    ]
    set_manifest_decision(manifest_path, ids[0], "include", "Already reviewed.")
    before = manifest_path.read_bytes()
    decisions_path = tmp_path / "decisions.jsonl"
    _write_jsonl(
        decisions_path,
        [
            {"stable_conversation_id": ids[0], "decision": "exclude", "reason": "Recheck."},
            {"stable_conversation_id": ids[1], "decision": "include", "reason": "Approved."},
        ],
    )

    with pytest.raises(DatasetReviewError, match="already has decision"):
        apply_manifest_decisions(manifest_path, decisions_path)
    assert manifest_path.read_bytes() == before

    assert apply_manifest_decisions(
        manifest_path, decisions_path, replace_existing=True
    ) == 2
    saved = {
        row["stable_conversation_id"]: row
        for row in _read_jsonl(manifest_path)
    }
    assert saved[ids[0]]["decision"] == "exclude"
    assert saved[ids[1]]["decision"] == "include"

    _write_jsonl(decisions_path, [
        {"stable_conversation_id": ids[1], "decision": "include", "reason": "One."},
        {"stable_conversation_id": ids[1], "decision": "exclude", "reason": "Two."},
    ])
    with pytest.raises(DatasetReviewError, match="Duplicate decision"):
        apply_manifest_decisions(manifest_path, decisions_path, replace_existing=True)


def test_duplicate_manifest_ids_invalid_decisions_and_missing_reason_rejected(tmp_path):
    train, validation, output, _, _, _ = _generate(tmp_path)
    manifest_path = output / "review_manifest.jsonl"
    rows = _read_jsonl(manifest_path)

    duplicate_path = tmp_path / "duplicate-manifest.jsonl"
    _write_jsonl(duplicate_path, rows + [rows[0]])
    with pytest.raises(DatasetReviewError, match="Duplicate manifest ID"):
        _read_manifest(duplicate_path)

    rows[0]["decision"] = "approve"
    invalid_path = tmp_path / "invalid-manifest.jsonl"
    _write_jsonl(invalid_path, rows)
    with pytest.raises(DatasetReviewError, match="Invalid decision"):
        build_approved_dataset(
            invalid_path, train, validation, tmp_path / "invalid-output"
        )

    rows[0]["decision"] = "include"
    rows[0]["reason"] = None
    _write_jsonl(invalid_path, rows)
    with pytest.raises(DatasetReviewError, match="requires a reason"):
        build_approved_dataset(
            invalid_path, train, validation, tmp_path / "invalid-output"
        )


def test_derived_data_uses_only_approved_train_and_preserves_bytes_and_tokens(tmp_path):
    train, validation, output, _, train_rows, _ = _generate(tmp_path)
    manifest_path = output / "review_manifest.jsonl"
    manifest_rows = _read_jsonl(manifest_path)
    approved_id = next(
        row["stable_conversation_id"]
        for row in manifest_rows
        if row["conversation_id"] == "approved"
    )
    validation_id = next(
        row["stable_conversation_id"]
        for row in manifest_rows
        if row["split"] == "validation"
    )
    excluded_id = next(
        row["stable_conversation_id"]
        for row in manifest_rows
        if row["conversation_id"] == "duplicate" and row["split"] == "train"
    )
    set_manifest_decision(manifest_path, approved_id, "include", "Manually approved.")
    set_manifest_decision(
        manifest_path, validation_id, "include", "Approved for validation only."
    )
    set_manifest_decision(manifest_path, excluded_id, "exclude", "Incorrect language.")

    train_before = train.read_bytes()
    validation_before = validation.read_bytes()
    output_dir = tmp_path / "derived"
    report = build_approved_dataset(manifest_path, train, validation, output_dir)
    derived_bytes = (output_dir / "train.jsonl").read_bytes()
    derived_rows = _read_jsonl(output_dir / "train.jsonl")
    assert len(derived_rows) == 1
    assert derived_rows[0] == train_rows[5]
    assert derived_bytes == train.read_bytes().splitlines(keepends=True)[5]
    assert report["included_train_records"] == 1
    assert report["included_validation_decisions_not_used_for_training"] == 1
    assert report["excluded_or_unreviewed_records_not_used"] == 6
    assert report["validation_data_used_for_training"] is False
    assert report["original_record_content_preserved"] is True
    assert train.read_bytes() == train_before
    assert validation.read_bytes() == validation_before

    distribution = json.loads(
        (output_dir / "language_distribution.json").read_text(encoding="utf-8")
    )
    tokenizer = GPT2Tokenizer()
    assistant_text = train_rows[5]["messages"][-1]["content"]
    expected_tokens = len(tokenizer.encode(assistant_text)) + 1
    assert distribution["total_supervised_assistant_tokens"] == expected_tokens
    assert sum(
        distribution["assistant_token_distribution"][
            "total_supervised_tokens_by_language"
        ].values()
    ) == expected_tokens


def test_unreviewed_records_cannot_produce_a_derived_training_file(tmp_path):
    train, validation, output, _, _, _ = _generate(tmp_path)
    derived_dir = tmp_path / "derived"

    with pytest.raises(DatasetReviewError, match="No training records"):
        build_approved_dataset(
            output / "review_manifest.jsonl", train, validation, derived_dir
        )
    assert not derived_dir.exists()


def test_human_reviewed_language_tokens_are_counted_without_relabeling_data(tmp_path):
    train, validation, output, _, train_rows, _ = _generate(tmp_path)
    manifest_path = output / "review_manifest.jsonl"
    rows = _read_jsonl(manifest_path)
    approved = next(row for row in rows if row["conversation_id"] == "approved")
    stable_id = approved["stable_conversation_id"]
    set_manifest_decision(manifest_path, stable_id, "include", "Reviewed for this test.")
    set_manifest_language_review(
        manifest_path,
        stable_id,
        2,
        "nepali_english_mixed",
        "Manual reviewer confirmed both languages are used.",
    )
    with pytest.raises(DatasetReviewError, match="already has a language review"):
        set_manifest_language_review(
            manifest_path,
            stable_id,
            2,
            "english",
            "Would overwrite the manual language label.",
        )
    source_bytes = train.read_bytes()
    output_dir = tmp_path / "derived"
    build_approved_dataset(manifest_path, train, validation, output_dir)

    distribution = json.loads(
        (output_dir / "language_distribution.json").read_text(encoding="utf-8")
    )
    expected = len(GPT2Tokenizer().encode(train_rows[5]["messages"][-1]["content"]))
    reviewed = distribution["human_reviewed_language_token_counts"]
    assert reviewed["human_reviewed_mixed_language_content_tokens"] == expected
    assert reviewed["human_reviewed_mixed_language_supervised_tokens"] == expected + 1
    assert _read_jsonl(output_dir / "train.jsonl")[0] == train_rows[5]
    assert train.read_bytes() == source_bytes


def test_output_protection_rejects_existing_or_unknown_files(tmp_path):
    train, validation, output, _, _, _ = _generate(tmp_path)
    manifest_path = output / "review_manifest.jsonl"
    rows = _read_jsonl(manifest_path)
    rows[0]["decision"] = "include"
    rows[0]["reason"] = "Approved."
    _write_jsonl(manifest_path, rows)
    output_dir = tmp_path / "derived"
    build_approved_dataset(manifest_path, train, validation, output_dir)
    before = (output_dir / "train.jsonl").read_bytes()
    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        build_approved_dataset(manifest_path, train, validation, output_dir)
    assert (output_dir / "train.jsonl").read_bytes() == before

    (output_dir / "user-file.txt").write_text("keep", encoding="utf-8")
    with pytest.raises(DatasetReviewError, match="not owned"):
        build_approved_dataset(
            manifest_path, train, validation, output_dir, overwrite=True
        )
    assert (output_dir / "user-file.txt").read_text(encoding="utf-8") == "keep"


def test_queue_regeneration_cannot_discard_review_progress(tmp_path):
    train, validation, audit_json, audit_review, _, _ = _sources_with_audit(tmp_path)
    output = tmp_path / "review"
    generate_review_artifacts(train, validation, audit_json, audit_review, output)
    manifest_path = output / "review_manifest.jsonl"
    stable_id = _read_jsonl(manifest_path)[0]["stable_conversation_id"]
    set_manifest_decision(manifest_path, stable_id, "include", "Reviewed and approved.")
    before = manifest_path.read_bytes()

    with pytest.raises(DatasetReviewError, match="containing review decisions"):
        generate_review_artifacts(
            train, validation, audit_json, audit_review, output, overwrite=True
        )
    assert manifest_path.read_bytes() == before
