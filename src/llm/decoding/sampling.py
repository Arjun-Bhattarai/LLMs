"""
Yo file le text generation (decoding) ko lagi token convert ra sampling function dincha.
Temperature/top-k/greedy bata next token generate garcha, KV cache chaina.
"""

import math

import torch


def text_to_token_ids(text, tokenizer):
    encoded = tokenizer.encode(
        text,
        allowed_special={"<|endoftext|>"},
    )

    return torch.tensor(encoded).unsqueeze(0)


def token_ids_to_text(token_ids, tokenizer, eos_id=None):
    if torch.is_tensor(token_ids):
        if token_ids.ndim == 1:
            sequences = [token_ids.detach().cpu().tolist()]
        elif token_ids.ndim == 2:
            sequences = token_ids.detach().cpu().tolist()
        else:
            raise ValueError("token_ids must have shape (sequence) or (batch, sequence)")
    else:
        sequences = token_ids
        if not sequences or isinstance(sequences[0], int):
            sequences = [sequences]

    decoded = []
    for token_list in sequences:
        if eos_id is not None and eos_id in token_list:
            token_list = token_list[: token_list.index(eos_id)]
        decoded.append(
            tokenizer.decode_bytes(token_list).decode(
                "utf-8",
                errors="replace",
            )
        )
    return decoded[0] if len(decoded) == 1 else decoded


def token_ids_to_text_complete(token_ids, tokenizer, eos_id=None):
    """Decode one sequence, dropping only an incomplete trailing UTF-8 codepoint."""
    if torch.is_tensor(token_ids):
        if token_ids.ndim == 2 and token_ids.shape[0] == 1:
            token_list = token_ids[0].detach().cpu().tolist()
        elif token_ids.ndim == 1:
            token_list = token_ids.detach().cpu().tolist()
        else:
            raise ValueError("complete UTF-8 decoding requires one token sequence")
    elif token_ids and isinstance(token_ids[0], list):
        if len(token_ids) != 1:
            raise ValueError("complete UTF-8 decoding requires one token sequence")
        token_list = token_ids[0]
    else:
        token_list = token_ids

    if eos_id is not None and eos_id in token_list:
        token_list = token_list[: token_list.index(eos_id)]
    raw_bytes = tokenizer.decode_bytes(token_list)
    try:
        return raw_bytes.decode("utf-8"), True
    except UnicodeDecodeError as error:
        if error.reason == "unexpected end of data" and error.end == len(raw_bytes):
            return raw_bytes[: error.start].decode("utf-8"), False
        return raw_bytes.decode("utf-8", errors="replace"), False


def generate_text_simple(
    model,
    idx,
    max_new_tokens,
    context_size,
):
    """
    Generate text using greedy decoding.
    """

    for _ in range(max_new_tokens):

        idx_cond = idx[:, -context_size:]

        with torch.no_grad():
            logits = model(idx_cond)

        logits = logits[:, -1, :]

        idx_next = torch.argmax(
            logits,
            dim=-1,
            keepdim=True,
        )

        idx = torch.cat(
            (idx, idx_next),
            dim=1,
        )

    return idx


def generate(
    model,
    idx,
    max_new_tokens,
    context_size,
    temperature=0.0,
    top_k=None,
    eos_id=None,
):
    """Generate greedily at temperature zero, otherwise by temperature/top-k."""
    if not isinstance(max_new_tokens, int) or max_new_tokens < 0:
        raise ValueError("max_new_tokens must be >= 0")
    if not isinstance(context_size, int) or context_size < 1:
        raise ValueError("context_size must be >= 1")
    if not math.isfinite(temperature) or temperature < 0:
        raise ValueError("temperature must be finite and >= 0")
    if top_k is not None and (not isinstance(top_k, int) or top_k < 1):
        raise ValueError("top_k must be >= 1 when specified")
    if idx.ndim != 2 or idx.shape[1] == 0:
        raise ValueError("idx must have shape (batch_size, non-empty sequence)")

    finished = torch.zeros(idx.shape[0], dtype=torch.bool, device=idx.device)
    for _ in range(max_new_tokens):

        # Keep only supported context
        idx_cond = idx[:, -context_size:]

        with torch.no_grad():
            logits = model(idx_cond)

        # Last token logits
        logits = logits[:, -1, :]
        if eos_id is not None and not 0 <= eos_id < logits.shape[-1]:
            raise ValueError(
                f"eos_id ({eos_id}) is outside the vocabulary "
                f"of size {logits.shape[-1]}"
            )

        # Top-k filtering
        if top_k is not None:
            if top_k > logits.shape[-1]:
                raise ValueError(
                    f"top_k ({top_k}) exceeds vocabulary size ({logits.shape[-1]})"
                )
            top_logits, _ = torch.topk(logits, top_k)

            min_val = top_logits[:, -1]

            logits = torch.where(
                logits < min_val,
                torch.full_like(logits, float("-inf")),
                logits,
            )

        # Temperature sampling
        if temperature > 0.0:
            logits = logits / temperature

            probs = torch.softmax(logits, dim=-1)

            idx_next = torch.multinomial(
                probs,
                num_samples=1,
            )

        # Greedy decoding
        else:
            idx_next = torch.argmax(
                logits,
                dim=-1,
                keepdim=True,
            )

        if eos_id is not None:
            eos_padding = torch.full_like(idx_next, eos_id)
            idx_next = torch.where(finished.unsqueeze(1), eos_padding, idx_next)

        idx = torch.cat(
            (idx, idx_next),
            dim=1,
        )
        if eos_id is not None:
            finished |= idx_next.squeeze(1).eq(eos_id)
            if finished.all():
                break

    return idx