import json

from llm.preprocessing.bpe import GPT2Tokenizer
from scripts.audit_bilingual_sft import (
    LANGUAGE_LABELS,
    analyze_splits,
    assess_language_pair,
    classify_message_language,
    is_translation_task,
    write_reports,
)


def _write_jsonl(path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records),
        encoding="utf-8",
    )


def _conversation(conversation_id, messages, metadata=None):
    record = {"id": conversation_id, "messages": messages}
    if metadata is not None:
        record["metadata"] = metadata
    return record


def test_message_classifier_distinguishes_scripts_and_uncertainty():
    assert classify_message_language("नेपालको राजधानी काठमाडौं हो।")[0] == "nepali_devanagari"
    assert classify_message_language("The capital of Nepal is Kathmandu.")[0] == "english"
    assert (
        classify_message_language("नेपालमा technology is very useful.")[0]
        == "nepali_english_mixed"
    )
    assert classify_message_language("Tapai lai kasto cha?")[0] == "romanized_nepali"
    assert classify_message_language("Kasto?")[0] == "uncertain"


def test_technical_terms_alone_do_not_make_devanagari_message_mixed():
    text = "नेपालमा Python, database र algorithm प्रयोग गर्नुहोस्।"

    assert classify_message_language(text)[0] == "nepali_devanagari"


def test_translation_tasks_are_not_language_mismatches():
    assert is_translation_task("Translate this sentence into English: नमस्ते")
    correct = assess_language_pair(
        "Translate this sentence into English: नमस्ते",
        "Hello, how are you?",
    )
    incorrect = assess_language_pair(
        "Translate this sentence into Nepali: Hello",
        "Hello, how are you?",
    )

    assert correct["translation_task_candidate"] is True
    assert correct["language_mismatch_candidate"] is False
    assert correct["broken_translation_candidate"] is False
    assert incorrect["language_mismatch_candidate"] is False
    assert incorrect["broken_translation_candidate"] is True


def test_sft_role_sequences_allow_adjacent_assistants_but_reject_bad_turns(tmp_path):
    source = tmp_path / "train.jsonl"
    _write_jsonl(
        source,
        [
            _conversation(
                "adjacent-assistant",
                [
                    {"role": "user", "content": "What is this?"},
                    {"role": "assistant", "content": "This is the first answer."},
                    {"role": "assistant", "content": "This is an additional answer."},
                ],
            ),
            _conversation(
                "assistant-before-user",
                [
                    {"role": "assistant", "content": "This is an answer."},
                    {"role": "user", "content": "What is this?"},
                    {"role": "assistant", "content": "This is another answer."},
                ],
            ),
        ],
    )

    report, _ = analyze_splits({"train": source})

    assert report["dataset_totals"]["structurally_usable_for_sft"] == 1
    assert report["structure_audit"]["counts_by_split"]["train"]["adjacent_assistant_pairs"] == 1


def test_dataset_marker_counts_include_user_and_assistant_messages(tmp_path):
    source = tmp_path / "train.jsonl"
    _write_jsonl(
        source,
        [
            _conversation(
                "marker-messages",
                [
                    {"role": "user", "content": "The value is nan."},
                    {"role": "assistant", "content": "Replacement: \ufffd"},
                ],
            )
        ],
    )

    report, _ = analyze_splits({"train": source})
    counts = report["response_quality"]["dataset_marker_message_counts_by_split"]["train"]

    assert counts["user"]["standalone_nan_marker"] == 1
    assert counts["assistant"]["unicode_replacement_character"] == 1


def test_audit_reports_structure_tokens_duplicates_and_preserves_input(tmp_path):
    source = tmp_path / "data" / "train.jsonl"
    valid_messages = [
        {"role": "system", "content": "Answer helpfully."},
        {"role": "user", "content": "What is the capital of Nepal?"},
        {"role": "assistant", "content": "Kathmandu is the capital of Nepal."},
    ]
    records = [
        _conversation(
            "valid",
            valid_messages,
            metadata={"language_category": "english"},
        ),
        _conversation(
            "ends-user",
            [
                {"role": "user", "content": "What is your name?"},
            ],
        ),
        _conversation(
            "adjacent-user",
            [
                {"role": "user", "content": "What is this?"},
                {"role": "user", "content": "And what is that?"},
                {"role": "assistant", "content": "This is an example."},
            ],
        ),
        _conversation(
            "empty-message",
            [
                {"role": "user", "content": ""},
                {"role": "assistant", "content": []},
            ],
        ),
        _conversation("duplicate-valid", valid_messages),
    ]
    _write_jsonl(source, records)
    original_bytes = source.read_bytes()
    tokenizer = GPT2Tokenizer()

    report, review = analyze_splits({"train": source}, tokenizer=tokenizer)

    language = report["language_diagnostics"]
    token_report = language["assistant_token_distribution"]["train"]
    expected_content_tokens = len(tokenizer.encode(valid_messages[-1]["content"]))
    assert report["dataset_totals"]["total_records"] == len(records)
    assert report["dataset_totals"]["structurally_usable_for_sft"] == 2
    assert token_report["assistant_content_tokens_by_language"]["english"] == (
        expected_content_tokens * 2
    )
    assert token_report["closing_eot_tokens_by_language"]["english"] == 2
    assert token_report["total_supervised_tokens"] == (expected_content_tokens + 1) * 2
    assert (
        report["structure_audit"]["counts_by_split"]["train"]["conversations_ending_with_user"]
        == 1
    )
    assert report["structure_audit"]["counts_by_split"]["train"]["adjacent_user_pairs"] == 1
    assert report["structure_audit"]["exact_duplicate_candidates"]["groups"] == 1
    assert report["language_diagnostics"]["uncertain_message_count"] >= 1
    assert set(review[0]["reasons"]) != set()
    assert all(label in token_report["language_percentages"] for label in LANGUAGE_LABELS)
    assert source.read_bytes() == original_bytes


def test_report_writer_keeps_original_data_and_writes_review_rows(tmp_path):
    source = tmp_path / "dataset" / "validation.jsonl"
    records = [
        _conversation(
            "needs-review",
            [
                {"role": "user", "content": "Hello."},
                {"role": "assistant", "content": "Hello."},
            ],
        )
    ]
    _write_jsonl(source, records)
    original_bytes = source.read_bytes()
    report, review_entries = analyze_splits({"validation": source})
    output_dir = tmp_path / "results" / "dataset_audit_v2"

    json_path, markdown_path, review_path = write_reports(
        report,
        review_entries,
        {"validation": source},
        output_dir,
    )

    assert json_path.is_file()
    assert markdown_path.is_file()
    assert review_path.is_file()
    written_report = json.loads(json_path.read_text(encoding="utf-8"))
    assert written_report["dataset_totals"]["total_records"] == 1
    review_rows = [
        json.loads(line)
        for line in review_path.read_text(encoding="utf-8").splitlines()
    ]
    assert review_rows[0]["conversation_id"] == "needs-review"
    assert review_rows[0]["record"] == records[0]
    assert source.read_bytes() == original_bytes
