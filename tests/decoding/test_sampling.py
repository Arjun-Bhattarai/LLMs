import pytest
import torch
import tiktoken

from llm.decoding.sampling import (
    generate,
    text_to_token_ids,
    token_ids_to_text,
    token_ids_to_text_complete,
)


def test_text_to_token_ids():
    tokenizer = tiktoken.get_encoding("gpt2")

    token_ids = text_to_token_ids(
        "Hello world",
        tokenizer,
    )

    assert token_ids.ndim == 2
    assert token_ids.shape[0] == 1
    assert token_ids.dtype == torch.long


def test_token_ids_to_text():
    tokenizer = tiktoken.get_encoding("gpt2")

    token_ids = text_to_token_ids(
        "Hello world",
        tokenizer,
    )

    text = token_ids_to_text(
        token_ids,
        tokenizer,
    )

    assert text == "Hello world"


def test_token_ids_to_text_handles_partial_utf8_token():
    tokenizer = tiktoken.get_encoding("gpt2")
    partial_token = None
    for token_id in tokenizer.encode("नमस्ते"):
        try:
            tokenizer.decode_bytes([token_id]).decode("utf-8")
        except UnicodeDecodeError:
            partial_token = token_id
            break

    assert partial_token is not None
    text = token_ids_to_text(torch.tensor([[partial_token]]), tokenizer)
    assert text == "\ufffd"


def test_token_ids_to_text_decodes_batched_sequences_independently():
    tokenizer = tiktoken.get_encoding("gpt2")
    batch = [
        tokenizer.encode("Hello"),
        tokenizer.encode("नमस्ते"),
    ]

    assert token_ids_to_text(batch, tokenizer) == ["Hello", "नमस्ते"]


def test_complete_utf8_decoder_drops_only_an_incomplete_trailing_codepoint():
    tokenizer = tiktoken.get_encoding("gpt2")
    partial_token = None
    for token_id in tokenizer.encode("नमस्ते"):
        try:
            tokenizer.decode_bytes([token_id]).decode("utf-8")
        except UnicodeDecodeError:
            partial_token = token_id
            break

    assert partial_token is not None
    text, complete = token_ids_to_text_complete(
        torch.tensor([[partial_token]]),
        tokenizer,
    )
    assert text == ""
    assert complete is False


def test_token_ids_to_text_stops_at_eos():
    tokenizer = tiktoken.get_encoding("gpt2")
    eos_id = tokenizer.encode(
        "<|endoftext|>",
        allowed_special={"<|endoftext|>"},
    )[0]
    token_ids = torch.tensor(
        [tokenizer.encode("Hello") + [eos_id] + tokenizer.encode(" ignored")]
    )

    assert token_ids_to_text(token_ids, tokenizer, eos_id=eos_id) == "Hello"


def test_generate_output_shape():
    class DummyModel(torch.nn.Module):
        def forward(self, idx):
            batch_size, seq_len = idx.shape

            return torch.zeros(
                batch_size,
                seq_len,
                100,
            )

    model = DummyModel()

    idx = torch.tensor([[1, 2, 3]])

    output = generate(
        model=model,
        idx=idx,
        max_new_tokens=5,
        context_size=10,
    )

    assert output.shape == (1, 8)


def test_generate_stops_each_batch_row_at_its_own_eos():
    class StaggeredEosModel(torch.nn.Module):
        def forward(self, idx):
            batch_size, seq_len = idx.shape
            logits = torch.zeros(batch_size, seq_len, 10)
            for row in range(batch_size):
                row_tokens = idx[row]
                if row_tokens[0].item() == 1:
                    next_token = 4 if torch.any(row_tokens == 9) else 9
                else:
                    next_token = 9 if torch.any(row_tokens == 7) else 7
                logits[row, -1, next_token] = 1.0
            return logits

    output = generate(
        model=StaggeredEosModel(),
        idx=torch.tensor([[1], [2]]),
        max_new_tokens=5,
        context_size=8,
        eos_id=9,
    )

    assert output.tolist() == [[1, 9, 9], [2, 7, 9]]
    for row in output.tolist():
        eos_position = row.index(9)
        assert all(token == 9 for token in row[eos_position:])


def test_generate_stops_when_all_batch_rows_predict_eos():
    class EosModel(torch.nn.Module):
        def forward(self, idx):
            batch_size, seq_len = idx.shape
            logits = torch.zeros(batch_size, seq_len, 10)
            logits[:, :, 9] = 1.0
            return logits

    output = generate(
        model=EosModel(),
        idx=torch.tensor([[1], [2]]),
        max_new_tokens=5,
        context_size=8,
        eos_id=9,
    )

    assert output.tolist() == [[1, 9], [2, 9]]


def test_generate_batch_one_eos_is_decoded_as_before():
    tokenizer = tiktoken.get_encoding("gpt2")
    eos_id = tokenizer.encode(
        "<|endoftext|>",
        allowed_special={"<|endoftext|>"},
    )[0]
    prompt_ids = text_to_token_ids("Hello", tokenizer)

    class EosModel(torch.nn.Module):
        def forward(self, idx):
            batch_size, seq_len = idx.shape
            logits = torch.zeros(batch_size, seq_len, tokenizer.n_vocab)
            logits[:, :, eos_id] = 1.0
            return logits

    output = generate(
        model=EosModel(),
        idx=prompt_ids,
        max_new_tokens=5,
        context_size=16,
        eos_id=eos_id,
    )

    assert output.shape == (1, prompt_ids.shape[1] + 1)
    assert output[0, -1].item() == eos_id
    assert token_ids_to_text(output, tokenizer, eos_id=eos_id) == "Hello"


def test_generate_stops_at_maximum_tokens_without_eos():
    class NonEosModel(torch.nn.Module):
        def forward(self, idx):
            batch_size, seq_len = idx.shape
            logits = torch.zeros(batch_size, seq_len, 10)
            logits[:, :, 7] = 1.0
            return logits

    output = generate(
        model=NonEosModel(),
        idx=torch.tensor([[1]]),
        max_new_tokens=3,
        context_size=8,
        eos_id=9,
    )

    assert output.tolist() == [[1, 7, 7, 7]]


def test_generate_with_temperature_and_top_k():
    class DummyModel(torch.nn.Module):
        def forward(self, idx):
            batch_size, seq_len = idx.shape

            logits = torch.zeros(
                batch_size,
                seq_len,
                100,
            )

            logits[:, :, 5] = 10.0
            logits[:, :, 10] = 9.0
            logits[:, :, 20] = 8.0

            return logits

    model = DummyModel()

    idx = torch.tensor([[1, 2, 3]])

    torch.manual_seed(123)

    output = generate(
        model=model,
        idx=idx,
        max_new_tokens=5,
        context_size=10,
        temperature=1.0,
        top_k=3,
    )

    assert output.shape == (1, 8)
    assert torch.all(
        torch.isin(
            output[:, 3:],
            torch.tensor([5, 10, 20]),
        )
    )


def test_generate_rejects_invalid_sampling_options():
    class DummyModel(torch.nn.Module):
        def forward(self, idx):
            batch_size, seq_len = idx.shape
            return torch.zeros(batch_size, seq_len, 100)

    model = DummyModel()
    idx = torch.tensor([[1, 2, 3]])

    with pytest.raises(ValueError, match="temperature must be finite"):
        generate(model, idx, 1, 10, temperature=float("nan"))
    with pytest.raises(ValueError, match="top_k \\(101\\) exceeds vocabulary"):
        generate(model, idx, 1, 10, top_k=101)
    with pytest.raises(ValueError, match="eos_id \\(100\\) is outside the vocabulary"):
        generate(model, idx, 1, 10, eos_id=100)