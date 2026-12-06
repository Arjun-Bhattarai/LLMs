import gzip
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

from clean_sft_data import conversation_token_length  # noqa: E402
from llm.preprocessing.bpe import GPT2Tokenizer  # noqa: E402
from llm.preprocessing.sft_dataset import SFTConversationDataset  # noqa: E402
from prepare_oasst1_english import (  # noqa: E402
    LiteralSafeTokenizer,
    _assign_tree_split,
    _path_language,
    iter_gzip_jsonl,
    prepare_oasst1,
    reconstruct_tree_paths,
)


def _flat(mid, parent, tree_id, role, text, lang="en", **extra):
    row = {"message_id": mid, "message_tree_id": tree_id, "role": role,
           "text": text, "lang": lang, "deleted": False, "review_result": True}
    if parent is not None:
        row["parent_id"] = parent
    row.update(extra)
    return row


def _nested(flat_row, replies=None, **overrides):
    row = {"message_id": flat_row["message_id"], "text": flat_row["text"],
           "role": flat_row["role"], "lang": flat_row.get("lang"),
           "replies": replies or []}
    if "parent_id" in flat_row:
        row["parent_id"] = flat_row["parent_id"]
    row.update(overrides)
    return row


def _write_gzip_jsonl(path, rows):
    with gzip.open(path, "wt", encoding="utf-8") as output:
        for row in rows:
            output.write(json.dumps(row, ensure_ascii=False) + "\n")


def test_reading_compressed_jsonl_and_actual_message_shape(tmp_path):
    path = tmp_path / "messages.jsonl.gz"
    row = _flat("root", None, "root", "prompter", "Why?", lang="en")
    _write_gzip_jsonl(path, [row])
    line_number, parsed, error = next(iter_gzip_jsonl(path))
    assert line_number == 1 and error is None
    assert {"message_id", "text", "role", "lang", "message_tree_id"} <= set(parsed)


def test_reconstruct_simple_and_multiturn_paths_preserves_order_unicode():
    tree_id = "root"
    records = [
        _flat("root", None, tree_id, "prompter", "नमस्ते"),
        _flat("a1", "root", tree_id, "assistant", "Hello, म ठीक छु."),
        _flat("u2", "a1", tree_id, "prompter", "Second question"),
        _flat("a2", "u2", tree_id, "assistant", "Second answer"),
    ]
    nested = _nested(records[3])
    nested_user = _nested(records[2], [nested])
    nested_answer = _nested(records[1], [nested_user])
    tree = {"message_tree_id": tree_id, "tree_state": "ready_for_export",
            "prompt": _nested(records[0], [nested_answer])}
    stats = Counter()
    paths = reconstruct_tree_paths(tree, {r["message_id"]: r for r in records}, stats)
    assert len(paths) == 1
    assert [m["role"] for m in paths[0]] == ["user", "assistant", "user", "assistant"]
    assert paths[0][0]["content"] == "नमस्ते"
    assert paths[0][-1]["content"] == "Second answer"


def test_branching_reconstructs_each_leaf_path():
    root = _flat("r", None, "r", "prompter", "Question")
    a = _flat("a", "r", "r", "assistant", "Answer A")
    b = _flat("b", "r", "r", "assistant", "Answer B")
    tree = {"message_tree_id": "r", "prompt": _nested(root, [_nested(a), _nested(b)])}
    paths = reconstruct_tree_paths(tree, {x["message_id"]: x for x in (root, a, b)}, {})
    assert [[m["content"] for m in p] for p in paths] == [["Question", "Answer A"], ["Question", "Answer B"]]


def test_missing_parent_and_cycle_are_reported():
    root = _flat("r", None, "r", "prompter", "Question")
    missing = _flat("m", "r", "r", "assistant", "Missing")
    tree = {"message_tree_id": "r", "prompt": _nested(root, [_nested(missing)])}
    stats = Counter()
    assert reconstruct_tree_paths(tree, {"r": root}, stats) == []
    assert stats["missing_message_references"] == 1

    child = _flat("a", "r", "r", "assistant", "Answer")
    cycle_node = _nested(root)
    child_node = _nested(child, [cycle_node])
    cycle_node["replies"] = [child_node]
    stats = Counter()
    assert reconstruct_tree_paths({"message_tree_id": "r", "prompt": cycle_node},
                                  {"r": root, "a": child}, stats) == []
    assert stats["cycle_paths"] == 1


def test_language_metadata_filter_and_missing_metadata():
    english = [{"_lang": "en"}, {"_lang": "en"}]
    spanish = [{"_lang": "en"}, {"_lang": "es"}]
    missing = [{"_lang": "en"}, {"_lang": None}]
    stats = Counter()
    assert _path_language(english, stats) == ("en", None)
    assert _path_language(spanish, stats) == ("en+es", None)
    assert _path_language(missing, stats) == (None, "missing_language_metadata")


def test_deterministic_tree_split_and_sft_schema_tokenization():
    assert _assign_tree_split("tree-1", 42, 0.5) == _assign_tree_split("tree-1", 42, 0.5)
    row = {"messages": [{"role": "user", "content": "Hello"},
                        {"role": "assistant", "content": "Hello, नमस्ते."}]}
    dataset = SFTConversationDataset([row], max_length=1024)
    assert len(dataset) == 1
    assert dataset[0]["input_ids"].numel() == conversation_token_length(row["messages"], GPT2Tokenizer())


def test_literal_reserved_token_spelling_is_encoded_as_text_without_vocab_change():
    tokenizer = LiteralSafeTokenizer()
    ids = tokenizer.encode("The string <|endoftext|> appears literally.")
    assert ids
    assert tokenizer.literal_special_text_encounters == 1
    assert tokenizer.vocab_size == 50257


def test_long_exchange_is_excluded_whole_and_short_path_fits():
    tokenizer = GPT2Tokenizer()
    short = [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello."}]
    assert conversation_token_length(short, tokenizer) <= 1024
    long_answer = "complete assistant answer " * 700
    long = [{"role": "user", "content": "Question"},
            {"role": "assistant", "content": long_answer}]
    from clean_sft_data import split_at_turn_boundaries
    chunks, reason = split_at_turn_boundaries(long, tokenizer, 1024)
    assert chunks is None and reason == "complete_turn_exceeds_context"
    assert long_answer == long[1]["content"]


def test_end_to_end_keeps_splits_separate_and_fits_context(tmp_path):
    messages_path, trees_path = tmp_path / "m.gz", tmp_path / "t.gz"
    nepali_dir, output_dir = tmp_path / "nepali", tmp_path / "english"
    root = _flat("r1", None, "r1", "prompter", "Hello?", lang="en")
    answer = _flat("a1", "r1", "r1", "assistant", "Hi!", lang="en")
    tree = {"message_tree_id": "r1", "tree_state": "ready_for_export",
            "prompt": _nested(root, [_nested(answer)])}
    _write_gzip_jsonl(messages_path, [root, answer])
    _write_gzip_jsonl(trees_path, [tree])
    nepali_dir.mkdir(exist_ok=True)
    (nepali_dir / "train.jsonl").write_text("", encoding="utf-8")
    (nepali_dir / "validation.jsonl").write_text("", encoding="utf-8")
    report = prepare_oasst1(messages_path, trees_path, nepali_dir, output_dir,
                            seed=42, validation_fraction=0.5, sample_count=20)
    assert report["reconstructed_paths"] == 1
    assert report["train_conversations"] + report["validation_conversations"] == 1
    for split in ("train", "validation"):
        rows = [json.loads(line) for line in (output_dir / f"{split}.jsonl").read_text(encoding="utf-8").splitlines()]
        for row in rows:
            assert set(row) == {"messages", "id"}
            assert [message["role"] for message in row["messages"]] == ["user", "assistant"]
    assert report["all_output_conversations_fit_context"] is True
    assert (output_dir / "samples.json").is_file()
