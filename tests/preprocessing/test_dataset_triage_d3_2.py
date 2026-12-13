from scripts.dataset_review_d2 import _message_language_labels
from scripts.triage_dataset_d3_2 import assess_candidate, pattern_group


def _row(split="train", system="Answer in Nepali."):
    record = {
        "id": "candidate-1",
        "metadata": {"source_dataset": "sft_clean"},
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": "नेपालको राजधानी के हो?"},
            {"role": "assistant", "content": "The capital is Kathmandu."},
        ],
    }
    return {
        "stable_conversation_id": f"d2|{split}|1|candidate-1",
        "conversation_id": "candidate-1",
        "split": split,
        "line_number": 1,
        "source_file": f"data/{split}.jsonl",
        "original_metadata": record["metadata"],
        "heuristic_message_language_labels": _message_language_labels(record),
        "reasons": ["language_mismatch_candidate"],
        "record": record,
    }


def test_assessment_is_non_decisional_and_preserves_full_conversation():
    row = _row()
    result = assess_candidate(
        row,
        {"language_mismatch_candidate"},
        {"decision": "needs_review", "reason": "D3 baseline"},
    )

    assert result["record"] == row["record"]
    assert result["system_instructions"] == ["Answer in Nepali."]
    assert result["user_requests"] == ["नेपालको राजधानी के हो?"]
    assert result["assistant_responses"] == ["The capital is Kathmandu."]
    assert result["audit_flags"] == ["language_mismatch_candidate"]
    assert result["triage_assessment"]["decision_recommendation"] is None
    assert result["triage_assessment"]["semantic_quality_verified"] is False
    assert result["confidence"]["semantic_confidence"] == "not_assessed"
    assert result["baseline_d3_decision"] == "needs_review"
    assert "decision" not in result


def test_unflagged_assessment_does_not_imply_approval():
    row = _row(system="")
    row["reasons"] = []
    result = assess_candidate(row, set())

    assert result["triage_assessment"]["decision_recommendation"] is None
    assert "Absence of an audit flag does not establish quality" in (
        result["triage_assessment"]["review_questions"][0]
    )
    assert result["human_review_priority"] == "low"


def test_remaining_review_filter_includes_unverified_baseline_decisions():
    from scripts.review_dataset_d3_1 import _status_matches

    baseline_exclusion = {"decision": "exclude"}
    assert not _status_matches("pending", baseline_exclusion, False)
    assert _status_matches("remaining", baseline_exclusion, False)


def test_pattern_groups_are_stable_and_keep_split_and_system_context():
    row = _row()
    first_id, first = pattern_group(row, {"language_mismatch_candidate"})
    second_id, _ = pattern_group(row, {"language_mismatch_candidate"})
    other_id, other = pattern_group(
        _row(split="validation", system="Answer in English."),
        {"language_mismatch_candidate"},
    )

    assert first_id == second_id
    assert first["source_dataset"] == "sft_clean"
    assert first["split"] == "train"
    assert first["assistant_language_heuristics"] == ["english"]
    assert other_id != first_id
    assert other["split"] == "validation"
