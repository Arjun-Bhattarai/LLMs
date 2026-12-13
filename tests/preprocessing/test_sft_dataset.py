import json

import pytest

from llm.preprocessing.bpe import GPT2Tokenizer
from llm.preprocessing.sft_dataset import (
    Conversation, SFTConversationDataset, conversation_key, parse_record,
    split_conversations,
)


def test_gpt2_bpe_round_trips_english_nepali_and_mixed():
    tokenizer = GPT2Tokenizer()
    samples = ["Hello, how are you?", "नमस्ते, तपाईंलाई कस्तो छ?",
               "नमस्ते, how are you? म ठीक छु."]
    assert tokenizer.vocab_size == 50257
    for text in samples:
        assert tokenizer.decode(tokenizer.encode(text)) == text


def test_parse_and_preserve_multiturn_order():
    conversation = parse_record({"id": "x", "conversations": [
        {"from": "system", "value": "Be helpful"},
        {"from": "human", "value": "नमस्ते"},
        {"from": "gpt", "value": "Hello!"},
        {"from": "human", "value": "How are you?"},
        {"from": "gpt", "value": "म ठीक छु."},
    ]})
    assert [m["role"] for m in conversation.messages] == [
        "system", "user", "assistant", "user", "assistant"]
    assert conversation.messages[-1]["content"] == "म ठीक छु."


def test_split_is_reproducible_and_disjoint():
    conversations = [Conversation([{"role": "user", "content": f"q{i}"},
                                   {"role": "assistant", "content": f"a{i}"}])
                     for i in range(20)]
    train, validation = split_conversations(conversations, 0.2, 7)
    train_again, validation_again = split_conversations(conversations, 0.2, 7)
    assert [conversation_key(c) for c in train] == [conversation_key(c) for c in train_again]
    assert [conversation_key(c) for c in validation] == [conversation_key(c) for c in validation_again]
    assert not ({conversation_key(c) for c in train} &
                {conversation_key(c) for c in validation})


def test_assistant_only_labels_and_padding_mask():
    conversation = parse_record({"conversations": [
        {"from": "human", "value": "नमस्ते"},
        {"from": "gpt", "value": "Hello, नमस्ते!"},
    ]})
    sample = SFTConversationDataset([conversation])[0]
    tokens = sample["input_ids"].tolist()
    labels = sample["labels"].tolist()
    decoded = GPT2Tokenizer().decode(tokens)
    assert "user: नमस्ते" in decoded
    assert "assistant: Hello, नमस्ते!" in decoded
    user_prefix_length = len(GPT2Tokenizer().encode("user: नमस्ते\n"))
    assert all(label == -100 for label in labels[:user_prefix_length])
    assert any(label != -100 for label in labels)


@pytest.mark.parametrize(
    ("messages", "error"),
    [
        (
            [
                {"role": "system", "content": "Answer in Nepali."},
                {"role": "assistant", "content": "पहिलेको उत्तर"},
                {"role": "user", "content": "प्रश्न"},
                {"role": "assistant", "content": "उत्तर"},
            ],
            "conversation must begin with a user turn",
        ),
        (
            [
                {"role": "system", "content": "Answer in Nepali."},
                {"role": "user", "content": "पहिलो प्रश्न"},
                {"role": "user", "content": "दोस्रो प्रश्न"},
                {"role": "assistant", "content": "उत्तर"},
            ],
            "cannot split after an unanswered user turn",
        ),
        (
            [
                {"role": "system", "content": "Answer in Nepali."},
                {"role": "user", "content": "प्रश्न"},
                {"role": "assistant", "content": "उत्तर"},
                {"role": "user", "content": "अनुत्तरित प्रश्न"},
            ],
            "conversation ends without an assistant response",
        ),
    ],
)
def test_short_invalid_role_sequences_are_rejected(messages, error):
    with pytest.raises(ValueError, match=error):
        SFTConversationDataset([{"messages": messages}])


def test_duplicate_identity_ignores_source_id():
    a = parse_record({"id": "1", "conversations": [
        {"from": "human", "value": "Q"}, {"from": "gpt", "value": "A"}]})
    b = parse_record({"id": "2", "conversations": [
        {"from": "human", "value": "Q"}, {"from": "gpt", "value": "A"}]})
    assert conversation_key(a) == conversation_key(b)
