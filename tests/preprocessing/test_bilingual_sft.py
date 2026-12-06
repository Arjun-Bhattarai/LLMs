import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

from clean_sft_data import conversation_fingerprint, conversation_token_length  # noqa: E402
from llm.preprocessing.bpe import GPT2Tokenizer  # noqa: E402
from llm.preprocessing.sft_dataset import SFTConversationDataset  # noqa: E402
from prepare_bilingual_sft import (  # noqa: E402
    classify_language,
    compute_quotas,
    fit_context,
    prepare_bilingual,
    reservoir_sample,
)


def _msg(role, content):
    return {"role": role, "content": content}


def _conv(user, assistant, system=None, identifier=None):
    messages = []
    if system:
        messages.append(_msg("system", system))
    messages.extend([_msg("user", user), _msg("assistant", assistant)])
    row = {"messages": messages}
    if identifier:
        row["id"] = identifier
    return row


def _write_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def _source_dirs(tmp_path, nepali_train, nepali_val, english_train, english_val):
    nepali = tmp_path / "nepali"
    english = tmp_path / "english"
    _write_rows(nepali / "train.jsonl", nepali_train)
    _write_rows(nepali / "validation.jsonl", nepali_val)
    _write_rows(english / "train.jsonl", english_train)
    _write_rows(english / "validation.jsonl", english_val)
    nepali_report = {
        "split_stats": {"train": {"output_conversations": len(nepali_train)},
                        "validation": {"output_conversations": len(nepali_val)}},
        "output_token_lengths": {"maximum": 1024},
    }
    english_report = {"train_conversations": len(english_train),
                      "validation_conversations": len(english_val),
                      "maximum_token_length_after_cleaning": 1024,
                      "all_output_conversations_fit_context": True}
    (nepali / "cleaning_report.json").write_text(json.dumps(nepali_report), encoding="utf-8")
    (english / "dataset_report.json").write_text(json.dumps(english_report), encoding="utf-8")
    return nepali, english


def test_load_nepali_english_and_mixed_content_classification():
    nepali = [_msg("system", "You are an assistant that answers in Nepali."),
              _msg("user", "\u0928\u092e\u0938\u094d\u0924\u0947, \u0928\u0947\u092a\u093e\u0932 \u0930\u093e\u092e\u094d\u0930\u094b \u091b"),
              _msg("assistant", "\u092e \u0920\u0940\u0915 \u091b\u0941")]
    english = [_msg("user", "How are you today?"), _msg("assistant", "I am doing well, thank you.")]
    mixed = [_msg("user", "\u0928\u092e\u0938\u094d\u0924\u0947, how are you?"),
             _msg("assistant", "\u092e \u0920\u0940\u0915 \u091b\u0941, thank you.")]
    romanized = [_msg("user", "ma timilai kasto cha"), _msg("assistant", "thik cha")]
    assert classify_language(nepali, "nepali")[0] == "nepali"
    assert classify_language(english, "nepali")[0] == "english"
    assert classify_language(mixed, "nepali")[0] == "mixed"
    assert classify_language(romanized, "nepali")[0] == "uncertain"
    assert classify_language(english, "english")[0] == "english"


def test_quotas_hit_requested_ratios_when_mixed_supply_is_sufficient():
    quotas, detail = compute_quotas({"nepali": 100000, "english": 20653, "mixed": 12000},
                                   {"nepali": .45, "english": .35, "mixed": .20})
    total = sum(quotas.values())
    assert detail["strategy"] == "requested_ratios"
    assert abs(quotas["nepali"] / total - .45) < .001
    assert abs(quotas["english"] / total - .35) < .001
    assert abs(quotas["mixed"] / total - .20) < .001


def test_insufficient_mixed_uses_reportable_fallback_without_duplication():
    quotas, detail = compute_quotas({"nepali": 100000, "english": 20653, "mixed": 2000},
                                   {"nepali": .45, "english": .35, "mixed": .20})
    assert detail["strategy"] == "mixed_limited_fallback"
    assert quotas["mixed"] == 2000
    assert detail["mixed_shortfall"] > 0
    assert quotas["nepali"] <= 100000 and quotas["english"] <= 20653


def test_reservoir_sampling_is_deterministic_and_respects_size():
    items = list(range(1000))
    assert reservoir_sample(items, 40, 19) == reservoir_sample(items, 40, 19)
    assert len(reservoir_sample(items, 40, 19)) == 40


def test_schema_dedup_train_validation_and_parser_compatibility(tmp_path):
    shared = _conv("\u0928\u092e\u0938\u094d\u0924\u0947", "\u092e \u0920\u0940\u0915 \u091b\u0941", identifier="shared")
    nepali_train = [shared] + [_conv("\u092a\u094d\u0930\u0936\u094d\u0928", "\u0909\u0924\u094d\u0924\u0930")]
    nepali_val = [shared, _conv("\u0928\u092e\u0938\u094d\u0924\u0947", "\u0938\u094d\u0935\u093e\u0917\u0924")]
    english_train = [_conv("How are you today?", "I am doing well, thank you.", identifier="en-1")]
    english_val = [_conv("What is this?", "This is an example.", identifier="en-val")]
    nepali, english = _source_dirs(tmp_path, nepali_train, nepali_val, english_train, english_val)
    output = tmp_path / "combined"
    report = prepare_bilingual(nepali, english, output,
                               ratios={"nepali": .45, "english": .35, "mixed": .20},
                               seed=123, samples_count=30)
    assert report["validation_leakage_check"] is True
    assert report["duplicate_counts"]["source_cross_split_duplicates_removed"] == 1
    assert report["source_record_counts_match_reports"] is True
    train = [json.loads(line) for line in (output / "train.jsonl").read_text(encoding="utf-8").splitlines()]
    validation = [json.loads(line) for line in (output / "validation.jsonl").read_text(encoding="utf-8").splitlines()]
    train_fps = {conversation_fingerprint(row["messages"]) for row in train}
    validation_fps = {conversation_fingerprint(row["messages"]) for row in validation}
    assert not (train_fps & validation_fps)
    assert all(row["metadata"]["source_split"] == "train" for row in train)
    assert all(row["metadata"]["source_split"] == "validation" for row in validation)
    sample = train + validation
    assert len(SFTConversationDataset(sample, max_length=1024)) == len(sample)
    assert any("\u0928" in message["content"] for row in train for message in row["messages"])


def test_context_overflow_splits_only_complete_turns_and_preserves_answers():
    tokenizer = GPT2Tokenizer()
    messages = [_msg("system", "Answer in English."),
                _msg("user", "First question"), _msg("assistant", "First complete answer."),
                _msg("user", "Second question"), _msg("assistant", "Second complete answer.")]
    turn_lengths = [conversation_token_length(messages[:3], tokenizer),
                    conversation_token_length([messages[0]] + messages[3:], tokenizer)]
    context = max(turn_lengths)
    chunks, reason = fit_context(messages, tokenizer, context)
    assert reason is None and len(chunks) == 2
    assert [m["content"] for chunk in chunks for m in chunk if m["role"] == "assistant"] == [
        "First complete answer.", "Second complete answer."]
    too_long = [_msg("user", "Question"), _msg("assistant", "complete answer " * 700)]
    chunks, reason = fit_context(too_long, tokenizer, 1024)
    assert chunks is None and reason == "complete_turn_exceeds_context"


def test_duplicate_detection_across_source_categories_is_exact_not_common_answer(tmp_path):
    common_answer = "Yes, that is correct."
    nepali = [_conv("\u0928\u092e\u0938\u094d\u0924\u0947", common_answer, identifier="n1")]
    english = [_conv("Hello there, can you help me?", common_answer, identifier="e1")]
    # Same common answer alone does not make two conversations duplicates.
    n_dir, e_dir = _source_dirs(tmp_path, nepali, [], english, [])
    result = prepare_bilingual(n_dir, e_dir, tmp_path / "out", seed=5, samples_count=30)
    assert result["duplicate_counts"]["exact_source_duplicates_removed"] == 0
    assert result["duplicate_counts"]["source_cross_split_duplicates_removed"] == 0
