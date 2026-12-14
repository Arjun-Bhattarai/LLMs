import json

import pytest

from scripts import build_automated_dataset as auto
from scripts import dataset_review_d2 as d2


def _record(identifier, system, user, assistant):
    messages = []
    if system is not None:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": user})
    messages.append({"role": "assistant", "content": assistant})
    return {"id": identifier, "messages": messages}


NEPALI_SYSTEM = "You are a helpful AI assistant that answers in Nepali."


def _write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8"
    )


def _fixture(tmp_path):
    train = tmp_path / "source" / "train.jsonl"
    validation = tmp_path / "source" / "validation.jsonl"
    train_rows = [
        # eligible: Nepali system, Nepali user, Nepali assistant
        _record("ok-nepali", NEPALI_SYSTEM, "नेपालको राजधानी के हो?", "नेपालको राजधानी काठमाडौं हो।"),
        # eligible: English answer under English system target
        _record("ok-english", "You are a helpful AI assistant.", "What is the capital of France?", "The capital of France is Paris."),
        # excluded: English assistant violates Nepali system instruction
        _record("bad-mismatch", NEPALI_SYSTEM, "What is two plus two?", "Two plus two equals four, and this is the correct mathematical answer to the question you asked."),
        # excluded: translation task (automated rules cannot verify semantics)
        _record("bad-translation", NEPALI_SYSTEM, "Translate this into English: नमस्ते", "Hello."),
        # excluded: <think> block
        _record("bad-think", NEPALI_SYSTEM, "नेपालको मौसम कस्तो छ?", "<think>सोच्दैछु</think> आज मौसम राम्रो छ।"),
        # excluded: replacement character
        _record("bad-encoding", NEPALI_SYSTEM, "धन्यवाद भन्नुहोस्", "धन्यवाद \ufffd।"),
    ]
    validation_rows = [
        _record("ok-validation", NEPALI_SYSTEM, "तपाईंको नाम के हो?", "मेरो नाम स्वचालित सहायक हो।"),
        # duplicate of ok-nepali content across splits -> excluded
        _record("dup-validation", NEPALI_SYSTEM, "नेपालको राजधानी के हो?", "नेपालको राजधानी काठमाडौं हो।"),
    ]
    _write_jsonl(train, train_rows)
    _write_jsonl(validation, validation_rows)
    return {
        "train": train,
        "validation": validation,
        "expected_sha": {"train": d2._sha256_file(train), "validation": d2._sha256_file(validation)},
    }


def _build(tmp_path, fixture, name="auto", **overrides):
    kwargs = {
        "train_path": fixture["train"],
        "validation_path": fixture["validation"],
        "output_dir": tmp_path / name,
        "expected_source_sha256": fixture["expected_sha"],
        "acknowledge_automated": True,
    }
    kwargs.update(overrides)
    return auto.build_automated_dataset(**kwargs)


def _ids(path):
    return [json.loads(l)["id"] for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def test_automated_builder_keeps_only_rule_passing_records_with_honest_provenance(tmp_path):
    fixture = _fixture(tmp_path)
    report = _build(tmp_path, fixture, min_train=2, min_validation=1)
    assert report["readiness_status"] == "AUTOMATED_READY"
    assert report["explicit_human_approval_only"] is False
    assert report["automated_validation_only"] is True

    out = tmp_path / "auto"
    assert _ids(out / "train.jsonl") == ["ok-nepali", "ok-english"]
    assert _ids(out / "validation.jsonl") == ["ok-validation"]

    manifest = [
        json.loads(l) for l in (out / "automated_approval_manifest.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert {row["provenance"] for row in manifest} == {"automated_validation_v1"}
    assert all(row["decision"] == "automated_include" for row in manifest)

    exclusion = json.loads((out / "exclusion_report.json").read_text(encoding="utf-8"))
    counts = exclusion["counts_by_split_and_reason"]
    assert counts["train|language_mismatch_candidate"] >= 1
    assert counts["train|translation_task"] >= 1
    assert counts["train|think_block_present"] >= 1
    assert counts["train|unicode_replacement_character"] >= 1
    assert counts["validation|duplicate_content"] == 1

    validation_report = json.loads((out / "validation_report.json").read_text(encoding="utf-8"))
    assert validation_report["is_human_approval"] is False


def test_automated_builder_refuses_without_acknowledgment(tmp_path):
    fixture = _fixture(tmp_path)
    with pytest.raises(auto.AutomatedDatasetError, match="automated-not-human|never human"):
        _build(tmp_path, fixture, "nope", acknowledge_automated=False)
    assert not (tmp_path / "nope" / "train.jsonl").exists()


def test_automated_builder_thresholds_fail_safely(tmp_path):
    fixture = _fixture(tmp_path)
    report = _build(tmp_path, fixture, "auto2", min_train=2000, min_validation=250)
    assert report["readiness_status"] == "NOT READY"
    assert report["blockers"]
