import json
import shutil

import pytest

from scripts import dataset_review_d2 as d2
from scripts.review_dataset_d3_1 import (
    HumanReviewError,
    _decision_provenance,
    _read_active,
    _render_record,
    begin_batch,
    build_progress_report,
    export_decisions,
    import_review_packet,
    initialize_session,
    load_session,
    review_active_batch,
    save_decision,
    select_batch,
    write_review_packet,
)
from scripts.dataset_review_d2 import _message_language_labels


def _record(identifier, user, assistant, source_dataset="sft_clean"):
    return {
        "id": identifier,
        "metadata": {"source_dataset": source_dataset},
        "messages": [
            {"role": "system", "content": "Answer in Nepali when appropriate."},
            {"role": "user", "content": user},
            {"role": "assistant", "content": assistant},
        ],
    }


def _write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )


def _candidate(record, split, line_number, source_path, reasons):
    return {
        "stable_conversation_id": d2.stable_conversation_id(
            split, line_number, record["id"]
        ),
        "split": split,
        "line_number": line_number,
        "source_file": str(source_path),
        "source_sha256": d2._sha256_file(source_path),
        "conversation_id": record["id"],
        "reasons": reasons,
        "original_metadata": record.get("metadata"),
        "heuristic_message_language_labels": _message_language_labels(record),
        "record": record,
    }


def _fixture(tmp_path, duplicate_queue_key=False):
    train = tmp_path / "source" / "train.jsonl"
    validation = tmp_path / "source" / "validation.jsonl"
    train_rows = [
        _record("mismatch", "नेपालको राजधानी के हो?", "The capital is Kathmandu."),
        _record("translation", "Translate this into English: Hola.", "नमस्ते।", "source_en"),
        _record("unflagged", "नेपालमा मौसम कस्तो छ?", "आज मौसम राम्रो छ।"),
    ]
    validation_rows = [
        _record("validation-quality", "What is this?", "A short answer.")
    ]
    _write_jsonl(train, train_rows)
    _write_jsonl(validation, validation_rows)

    queue_dir = tmp_path / "queues"
    mismatch = [_candidate(train_rows[0], "train", 1, train, ["language_mismatch_candidate"])]
    if duplicate_queue_key:
        mismatch.append(mismatch[0])
    translations = [
        _candidate(
            train_rows[1], "train", 2, train,
            ["possible_broken_translation", "translation_task_candidate"],
        )
    ]
    quality = [
        _candidate(
            validation_rows[0], "validation", 1, validation,
            ["unusually_short_response_candidate"],
        )
    ]
    _write_jsonl(queue_dir / "language_mismatch_candidates.jsonl", mismatch)
    _write_jsonl(queue_dir / "broken_translation_candidates.jsonl", translations)
    _write_jsonl(queue_dir / "structural_quality_candidates.jsonl", quality)

    baseline_dir = tmp_path / "baseline"
    baseline = []
    for split, source, rows in (
        ("train", train, train_rows),
        ("validation", validation, validation_rows),
    ):
        for line_number, record in enumerate(rows, start=1):
            decision = "needs_review" if record["id"] in {"mismatch", "translation"} else None
            reason = "Stage D3 candidate" if decision else None
            baseline.append({
                "stable_conversation_id": d2.stable_conversation_id(
                    split, line_number, record["id"]
                ),
                "conversation_id": record["id"],
                "split": split,
                "source_file": str(source),
                "source_line_number": line_number,
                "source_sha256": d2._sha256_file(source),
                "decision": decision,
                "reason": reason,
                "assistant_message_language_reviews": [],
            })
    manifest = baseline_dir / "review_manifest.jsonl"
    _write_jsonl(manifest, baseline)
    session_dir = tmp_path / "session"
    initialize_session(session_dir, queue_dir, manifest, train, validation)
    return {
        "train": train,
        "validation": validation,
        "train_rows": train_rows,
        "validation_rows": validation_rows,
        "queue_dir": queue_dir,
        "manifest": manifest,
        "session_dir": session_dir,
    }


def _session(fixture):
    return load_session(fixture["session_dir"])


def test_batch_priority_filters_and_unflagged_sampling(tmp_path):
    fixture = _fixture(tmp_path)
    session = _session(fixture)

    first = select_batch(session, group="priority", limit=1, split="train")
    assert first[0]["conversation_id"] == "mismatch"
    assert first[0]["split"] == "train"

    by_language = select_batch(
        session, group="mismatch", limit=5, language="english"
    )
    assert [row["conversation_id"] for row in by_language] == ["mismatch"]
    by_source = select_batch(
        session, group="translations", limit=5, source_dataset="source_en"
    )
    assert [row["conversation_id"] for row in by_source] == ["translation"]
    by_flag = select_batch(
        session,
        group="quality",
        limit=5,
        split="validation",
        audit_flags=["unusually_short_response_candidate"],
    )
    assert [row["split"] for row in by_flag] == ["validation"]

    sample1 = select_batch(session, group="unflagged", limit=1, seed=13)
    sample2 = select_batch(session, group="unflagged", limit=1, seed=13)
    assert [r["stable_conversation_id"] for r in sample1] == [
        r["stable_conversation_id"] for r in sample2
    ]
    assert sample1[0]["conversation_id"] == "unflagged"


def test_decisions_persist_with_reason_and_auditable_replacement(tmp_path):
    fixture = _fixture(tmp_path)
    session = _session(fixture)
    sid = d2.stable_conversation_id("train", 1, "mismatch")

    with pytest.raises(HumanReviewError, match="replacement confirmation"):
        save_decision(session, sid, "include", "Reviewed manually.")
    with pytest.raises(HumanReviewError, match="non-empty reason"):
        save_decision(session, sid, "include", " ")
    event1 = save_decision(
        session, sid, "include", "Reviewed the full conversation.", allow_replace=True
    )
    assert select_batch(session, group="mismatch", status="pending") == []
    assert select_batch(session, group="mismatch", status="reviewed")[0][
        "stable_conversation_id"
    ] == sid
    event2 = save_decision(
        session, sid, "exclude", "Changed after a second pass.", allow_replace=True
    )

    resumed = _session(fixture)
    assert resumed["current"][sid] == {
        "decision": "exclude",
        "reason": "Changed after a second pass.",
    }
    assert event1["previous_decision"] == "needs_review"
    assert event2["previous_decision"] == "include"
    assert len(resumed["events"]) == 2


def test_resume_continues_active_batch_without_repeating_saved_decision(tmp_path):
    fixture = _fixture(tmp_path)
    session = _session(fixture)
    rows = select_batch(session, group="mismatch", limit=1)
    begin_batch(session, rows, "mismatch", {"split": "train"})

    paused = review_active_batch(
        session,
        input_fn=lambda _: "q",
        emit=lambda _: None,
    )
    assert paused["active"] is True
    assert len(session["events"]) == 0

    resumed_session = _session(fixture)
    prompts = iter(["i", "Relevant and follows the system instruction.", "y"])
    completed = review_active_batch(
        resumed_session,
        input_fn=lambda _: next(prompts),
        emit=lambda _: None,
    )
    assert completed["active"] is False
    assert len(resumed_session["events"]) == 1
    assert resumed_session["events"][0]["decision"] == "include"


def test_duplicate_queue_keys_are_rejected(tmp_path):
    with pytest.raises(HumanReviewError, match="Duplicate record key"):
        _fixture(tmp_path, duplicate_queue_key=True)


def test_source_messages_are_unchanged_and_validation_include_is_isolated(tmp_path):
    fixture = _fixture(tmp_path)
    train_before = fixture["train"].read_bytes()
    validation_before = fixture["validation"].read_bytes()
    session = _session(fixture)
    validation_id = d2.stable_conversation_id(
        "validation", 1, "validation-quality"
    )
    save_decision(
        session,
        validation_id,
        "include",
        "Useful validation example; keep isolated from training.",
    )
    report = build_progress_report(session)

    assert report["human_included_validation_records_not_used_for_training"] == 1
    assert report["explicitly_approved_training_records"] == 0
    assert report["approved_training_assistant_supervised_tokens_by_heuristic_language"] == {
        "nepali_devanagari": 0,
        "english": 0,
        "nepali_english_mixed": 0,
        "romanized_nepali": 0,
        "uncertain": 0,
    }
    assert fixture["train"].read_bytes() == train_before
    assert fixture["validation"].read_bytes() == validation_before


def test_progress_counts_candidates_human_decisions_and_flags(tmp_path):
    fixture = _fixture(tmp_path)
    session = _session(fixture)
    initial = build_progress_report(session)
    assert initial["total_candidates"] == 3
    assert initial["reviewed"] == 0
    assert initial["remaining"] == 3

    sid = d2.stable_conversation_id("train", 1, "mismatch")
    save_decision(
        session,
        sid,
        "needs_review",
        "Needs a Nepali language reviewer.",
        allow_replace=True,
    )
    updated = build_progress_report(session)
    assert updated["reviewed"] == 1
    assert updated["remaining"] == 2
    assert updated["human_decisions"]["needs_review"] == 1
    assert updated["counts_by_audit_flag"]["language_mismatch_candidate"]["human_reviewed"] == 1
    assert updated["counts_by_source_and_split"]["sft_clean|train"]["human_reviewed"] == 1


def test_export_has_history_metadata_and_d2_projection_imports(tmp_path):
    fixture = _fixture(tmp_path)
    session = _session(fixture)
    sid = d2.stable_conversation_id("train", 1, "mismatch")
    save_decision(session, sid, "include", "Reviewed in the test.", allow_replace=True)
    prefix = tmp_path / "exports" / "batch"
    rich_path, d2_path = export_decisions(session, prefix)

    rich = json.loads(rich_path.read_text(encoding="utf-8").splitlines()[0])
    compatible = json.loads(d2_path.read_text(encoding="utf-8").splitlines()[0])
    assert rich["timestamp_utc"]
    assert rich["reason"] == compatible["reason"]
    assert set(compatible) == {"stable_conversation_id", "decision", "reason"}

    target_manifest = tmp_path / "copy-manifest.jsonl"
    shutil.copyfile(fixture["manifest"], target_manifest)
    assert d2.apply_manifest_decisions(
        target_manifest, d2_path, replace_existing=True
    ) == 1
    saved = next(
        row for row in d2._read_manifest(target_manifest)
        if row["stable_conversation_id"] == sid
    )
    assert saved["decision"] == "include"


def test_session_and_exports_refuse_accidental_overwrite(tmp_path):
    fixture = _fixture(tmp_path)
    with pytest.raises(FileExistsError, match="already exists"):
        initialize_session(
            fixture["session_dir"],
            fixture["queue_dir"],
            fixture["manifest"],
            fixture["train"],
            fixture["validation"],
        )
    session = _session(fixture)
    prefix = tmp_path / "exports" / "immutable"
    export_decisions(session, prefix)
    with pytest.raises(FileExistsError, match="already exists"):
        export_decisions(session, prefix)


def test_render_distinguishes_human_decision_from_ai_baseline(tmp_path):
    fixture = _fixture(tmp_path)
    session = _session(fixture)
    rows = select_batch(session, group="mismatch", limit=1)
    sid = rows[0]["stable_conversation_id"]

    label, _detail = _decision_provenance(session, sid)
    assert label.startswith("D3 BASELINE")
    assert "NOT a human decision" in label

    lines = []
    _render_record(rows[0], session, lines.append)
    assert any("D3 BASELINE (AI/heuristic suggestion, NOT a human decision)" in line for line in lines)

    save_decision(
        session, sid, "include", "Reviewed the full conversation.", allow_replace=True
    )
    label, detail = _decision_provenance(session, sid)
    assert label == "D3.1 HUMAN decision"
    assert "reviewer=" in detail

    lines = []
    _render_record(rows[0], session, lines.append)
    assert any("Decision source: D3.1 HUMAN decision" in line for line in lines)


def test_nepali_first_ordering_prioritizes_nepali_and_defers_hard_flags(tmp_path):
    fixture = _fixture(tmp_path)
    session = _session(fixture)

    ordered = select_batch(session, group="all", limit=3, split="train", order="nepali-first")
    # Unflagged Nepali record first, then the English-assistant mismatch,
    # with the possible_broken_translation record deferred by its hard flag.
    assert [row["conversation_id"] for row in ordered] == [
        "unflagged",
        "mismatch",
        "translation",
    ]

    # Default file ordering is unchanged.
    filed = select_batch(session, group="all", limit=1, split="train")
    assert filed[0]["conversation_id"] == "mismatch"

    with pytest.raises(HumanReviewError, match="Invalid batch order"):
        select_batch(session, group="all", limit=1, order="bogus")


def _packet_fixture(tmp_path):
    fixture = _fixture(tmp_path)
    session = _session(fixture)
    rows = select_batch(session, group="all", limit=3, split="train")
    assert len(rows) == 3
    begin_batch(session, rows, "all", {"split": "train"})
    return fixture, session, rows


def _fill_packet(path, fills):
    text = path.read_text(encoding="utf-8")
    for sid, decision, reason in fills:
        old = f"DECISION: {sid} | decision: pending | reason: "
        assert old in text
        text = text.replace(old, f"DECISION: {sid} | decision: {decision} | reason: {reason}")
    path.write_text(text, encoding="utf-8")


def test_packet_import_appends_filled_prefix_and_advances_position(tmp_path):
    _fixture_data, session, rows = _packet_fixture(tmp_path)
    packet = tmp_path / "packet.md"
    write_review_packet(session, rows, packet, start_position=0)
    assert packet.read_text(encoding="utf-8").count("decision: pending | reason:") == 3
    with pytest.raises(FileExistsError, match="already exists"):
        write_review_packet(session, rows, packet, start_position=0)

    _fill_packet(packet, [
        (rows[0]["stable_conversation_id"], "exclude", "Violates the system instruction."),
        (rows[1]["stable_conversation_id"], "include", "Correct and appropriate response."),
    ])
    summary = import_review_packet(session, packet)
    assert summary["imported_count"] == 2
    assert summary["active_position"] == 2
    assert summary["stopped_at"] == rows[2]["stable_conversation_id"]
    assert [event["decision"] for event in session["events"]] == ["exclude", "include"]
    assert rows[2]["stable_conversation_id"] not in session["latest_events"]

    # Re-importing the same packet is refused (history moved on).
    with pytest.raises(HumanReviewError, match="changed since this packet"):
        import_review_packet(session, packet)
    assert len(session["events"]) == 2
    assert _read_active(session)["position"] == 2


def test_packet_import_rejects_stale_packet_and_empty_reason(tmp_path):
    _data, session, rows = _packet_fixture(tmp_path)
    packet = tmp_path / "packet.md"
    write_review_packet(session, rows, packet, start_position=0)
    _fill_packet(packet, [(rows[0]["stable_conversation_id"], "include", "")])
    with pytest.raises(HumanReviewError, match="missing its reason"):
        import_review_packet(session, packet)
    assert session["events"] == []

    packet2 = tmp_path / "packet2.md"
    write_review_packet(session, rows, packet2, start_position=0)
    sid0 = rows[0]["stable_conversation_id"]
    save_decision(session, sid0, "exclude", "Decided in the terminal instead.", allow_replace=True)
    _fill_packet(packet2, [(sid0, "include", "Packet decision.")])
    with pytest.raises(HumanReviewError, match="changed since this packet"):
        import_review_packet(session, packet2)
    assert len(session["events"]) == 1


def test_changed_input_hash_blocks_resume(tmp_path):
    fixture = _fixture(tmp_path)
    queue = fixture["queue_dir"] / "language_mismatch_candidates.jsonl"
    queue.write_text(queue.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    with pytest.raises(HumanReviewError, match="changed since session initialization"):
        load_session(fixture["session_dir"])
