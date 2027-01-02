"""
Yo file le GPTModel class dincha.
Token+position embedding, transformer block ra output head jodera forward pass chalauchha.
"""

import torch
import torch.nn as nn

from llm.transformer.transformer_block import TransformerBlock
from llm.transformer.transformer_block import LayerNorm


class GPTModel(nn.Module):
    def __init__(self, cfg):
        super().__init__()

        self.tok_emb = nn.Embedding(
            cfg["vocab_size"],
            cfg["emb_dim"],
        )

        self.pos_emb = nn.Embedding(
            cfg["context_length"],
            cfg["emb_dim"],
        )

        self.drop_emb = nn.Dropout(cfg["drop_rate"])

        self.trf_blocks = nn.Sequential(
            *[TransformerBlock(cfg) for _ in range(cfg["n_layers"])]
        )

        self.final_norm = LayerNorm(cfg["emb_dim"])

        self.out_head = nn.Linear(
            cfg["emb_dim"],
            cfg["vocab_size"],
            bias=False,
        )

    def forward(self, in_idx, attention_mask=None):

        batch_size, seq_len = in_idx.shape
        if seq_len > self.pos_emb.num_embeddings:
            raise ValueError(
                f"Sequence length {seq_len} exceeds model context length "
                f"{self.pos_emb.num_embeddings}"
            )
        if attention_mask is not None and attention_mask.shape != (batch_size, seq_len):
            raise ValueError(
                f"attention_mask must have shape {(batch_size, seq_len)}, "
                f"got {tuple(attention_mask.shape)}"
            )

        tok_embeds = self.tok_emb(in_idx)

        pos_embeds = self.pos_emb(
            torch.arange(
                seq_len,
                device=in_idx.device,
            )
        )

        x = tok_embeds + pos_embeds

        x = self.drop_emb(x)

        if attention_mask is None:
            x = self.trf_blocks(x)
        else:
            for block in self.trf_blocks:
                x = block(x, attention_mask=attention_mask)

        x = self.final_norm(x)

        logits = self.out_head(x)

        return logits