import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

from clean_sft_data import (  # noqa: E402
    clean_dataset,
    conversation_token_length,
    split_at_turn_boundaries,
)
from llm.preprocessing.bpe import GPT2Tokenizer


def _conversation(question, answer, identifier=None):
    result = {"messages": [
        {"role": "system", "content": "Reply helpfully."},
        {"role": "user", "content": question},
        {"role": "assistant", "content": answer},
    ]}
    if identifier is not None:
        result["id"] = identifier
    return result


def _write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def test_clean_dataset_deduplicates_and_removes_validation_leakage(tmp_path):
    source = tmp_path / "input"
    shared = _conversation("नमस्ते", "म ठीक छु.", "first")
    _write_jsonl(source / "train.jsonl", [shared, shared,
                                           _conversation("q2", "common answer")])
    _write_jsonl(source / "validation.jsonl", [shared,
                                               _conversation("q3", "common answer")])
    report = clean_dataset(source, tmp_path / "clean", context_length=1024, progress_every=0)
    assert report["removed_duplicates"] == 2
    assert report["validation_leakage_duplicates_removed"] == 1
    assert report["validation_leakage_check"] is True
    assert report["exact_assistant_response_repetition"]["used_for_removal"] is False
    assert report["exclusion_reasons"].get("duplicate_within_train") == 1
    assert report["exclusion_reasons"].get("validation_duplicate_of_train") == 1
    assert report["split_stats"]["validation"]["output_conversations"] == 1


def test_long_conversation_splits_at_turn_boundaries_and_preserves_unicode():
    tokenizer = GPT2Tokenizer()
    messages = [
        {"role": "system", "content": "नेपालीमा उत्तर दिनुहोस्"},
        {"role": "user", "content": "कस्तो छ?"},
        {"role": "assistant", "content": "म ठीक छु, thank you."},
        {"role": "user", "content": "अर्को प्रश्नमा नेपाली and English छ."},
        {"role": "assistant", "content": "यो उत्तर जस्ताको तस्तै रहन्छ।"},
    ]
    turn_lengths = [conversation_token_length(messages[:3], tokenizer),
                    conversation_token_length([messages[0]] + messages[3:], tokenizer)]
    context_length = max(turn_lengths)
    assert conversation_token_length(messages, tokenizer) > context_length
    chunks, reason = split_at_turn_boundaries(messages, tokenizer, context_length=context_length)
    assert reason is None
    assert len(chunks) == 2
    assert all(conversation_token_length(chunk, tokenizer) <= context_length for chunk in chunks)
    assistant_text = [message["content"] for chunk in chunks for message in chunk
                      if message["role"] == "assistant"]
    assert assistant_text == ["म ठीक छु, thank you.", "यो उत्तर जस्ताको तस्तै रहन्छ।"]
    assert chunks[0][0] == chunks[1][0] == messages[0]


def test_unfittable_turn_is_excluded_without_truncating_assistant():
    tokenizer = GPT2Tokenizer()
    answer = "पूर्ण जवाफ " * 60
    messages = [
        {"role": "user", "content": "प्रश्न"},
        {"role": "assistant", "content": answer},
    ]
    chunks, reason = split_at_turn_boundaries(messages, tokenizer, context_length=20)
    assert chunks is None
    assert reason == "complete_turn_exceeds_context"


def test_output_preserves_order_and_complete_assistant_content(tmp_path):
    source = tmp_path / "input"
    record = _conversation("पहिलो", "उत्तर A", "unicode-id")
    record["messages"] += [
        {"role": "user", "content": "दोस्रो"},
        {"role": "assistant", "content": "उत्तर B English"},
    ]
    _write_jsonl(source / "train.jsonl", [record])
    _write_jsonl(source / "validation.jsonl", [])
    tokenizer = GPT2Tokenizer()
    messages_before = record["messages"]
    context_length = max(conversation_token_length(messages_before[:3], tokenizer),
                         conversation_token_length([messages_before[0]] + messages_before[3:], tokenizer))
    clean_dataset(source, tmp_path / "clean", context_length=context_length, progress_every=0)
    output_path = tmp_path / "clean" / "train.jsonl"
    rows = [json.loads(line) for line in output_path.read_text(encoding="utf-8").splitlines()]
    messages = [message for row in rows for message in row["messages"]]
    assert [message["content"] for message in messages if message["role"] == "assistant"] == [
        "उत्तर A", "उत्तर B English"]
