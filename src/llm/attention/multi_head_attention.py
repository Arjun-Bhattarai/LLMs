"""
Yo file le MultiHeadAttention class dincha.
Causal mask ra padding mask lagayera Query/Key/Value bata attention context_vec banauchha.
"""

import torch
import torch.nn as nn


class MultiHeadAttention(nn.Module):
    """
    Yo multi-head causal self-attention class ho.
    Query, Key ra Value projection learnable huncha.
    Causal mask le token lai future token hernu rokinchha.
    """

    def __init__(
        self,
        d_in,
        d_out,
        context_length,
        dropout=0.0,
        num_heads=2,
        qkv_bias=False,
    ):
        super().__init__()

        assert d_out % num_heads == 0, (
            "d_out must be divisible by num_heads"
        )

        self.d_out = d_out
        self.num_heads = num_heads
        self.head_dim = d_out // num_heads

        # Learnable Query, Key, and Value projections
        self.W_query = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_key = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_value = nn.Linear(d_in, d_out, bias=qkv_bias)

        # Final projection after combining all heads
        self.out_proj = nn.Linear(d_out, d_out)

        # Dropout for attention weights
        self.dropout = nn.Dropout(dropout)

        # Causal mask: prevents looking at future tokens
        self.register_buffer(
            "mask",
            torch.triu(
                torch.ones(context_length, context_length),
                diagonal=1,
            ),
        )

    def _build_attention_mask(self, attention_mask, batch_size, num_tokens, device):
        """Combine causal masking with a (B, T) key-padding mask."""
        if attention_mask.shape != (batch_size, num_tokens):
            raise ValueError(
                f"attention_mask must have shape {(batch_size, num_tokens)}, "
                f"got {tuple(attention_mask.shape)}"
            )
        causal = ~self.mask.bool()[:num_tokens, :num_tokens]
        key_valid = attention_mask.to(device=device, dtype=torch.bool).unsqueeze(1).unsqueeze(2)
        combined = causal.unsqueeze(0).unsqueeze(0) & key_valid
        # Ensure no query row is completely masked (which would produce NaNs in softmax).
        no_valid_keys = ~combined.any(dim=-1, keepdim=True)
        if torch.any(no_valid_keys):
            diag = torch.eye(num_tokens, dtype=torch.bool, device=device).unsqueeze(0).unsqueeze(0)
            combined = combined | (no_valid_keys & diag)
        return combined

    def forward(self, x, attention_mask=None):
        """
        Input ``x`` ko shape (batch_size, num_tokens, d_in) huncha.
        ``attention_mask`` optional ho, shape (batch_size, num_tokens); True/1 valid token, False/0 padding.
        Output ``context_vec`` ko shape (batch_size, num_tokens, d_out) huncha.
        """

        batch_size, num_tokens, _ = x.shape

        # Create Query, Key, and Value
        queries = self.W_query(x)
        keys = self.W_key(x)
        values = self.W_value(x)

        # Split d_out into multiple heads
        # (B, T, d_out)
        # -> (B, T, H, head_dim)

        queries = queries.view(
            batch_size,
            num_tokens,
            self.num_heads,
            self.head_dim,
        )

        keys = keys.view(
            batch_size,
            num_tokens,
            self.num_heads,
            self.head_dim,
        )

        values = values.view(
            batch_size,
            num_tokens,
            self.num_heads,
            self.head_dim,
        )

        # Move heads before token dimension
        # (B, T, H, D)
        # -> (B, H, T, D)

        queries = queries.transpose(1, 2)
        keys = keys.transpose(1, 2)
        values = values.transpose(1, 2)

        combined_mask = (
            self._build_attention_mask(attention_mask, batch_size, num_tokens, x.device)
            if attention_mask is not None
            else None
        )

        # PyTorch SDPA selects an efficient backend when available. Its causal
        # mask and dropout behavior match the explicit implementation below.
        if hasattr(torch.nn.functional, "scaled_dot_product_attention"):
            context_vec = torch.nn.functional.scaled_dot_product_attention(
                queries, keys, values,
                attn_mask=combined_mask,
                dropout_p=self.dropout.p if self.training else 0.0,
                is_causal=combined_mask is None,
            )
        else:
            scores = queries @ keys.transpose(2, 3)
            if combined_mask is not None:
                scores = scores.masked_fill(~combined_mask, -torch.inf)
            else:
                mask = self.mask.bool()[:num_tokens, :num_tokens]
                scores = scores.masked_fill(mask, -torch.inf)
            weights = torch.softmax(scores / (self.head_dim ** 0.5), dim=-1)
            weights = self.dropout(weights)
            context_vec = weights @ values

        # Move token dimension back
        # (B, H, T, D)
        # -> (B, T, H, D)

        context_vec = context_vec.transpose(1, 2)

        # Combine all heads
        # (B, T, H, D)
        # -> (B, T, d_out)

        context_vec = context_vec.contiguous().view(
            batch_size,
            num_tokens,
            self.d_out,
        )

        # Final output projection
        context_vec = self.out_proj(context_vec)

        return context_vec
