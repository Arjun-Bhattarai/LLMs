
import torch
import tiktoken

from llm.gpt.model import GPTModel
from llm.gpt.config import GPT_CONFIG_124M
from llm.decoding.sampling import (
    generate,
    text_to_token_ids,
    token_ids_to_text_complete,
)


class GPTPipeline:
    """
    Yo reusable GPT language model inference pipeline ho.
    User text lai token banauchha, GPT model run garcha, new token generate garcha, feri text ma convert garcha.
    """

    def __init__(
        self,
        model_path=None,
        config=None,
        device=None,
    ):
        # Select device
        self.device = device or torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        # Load checkpoint first if available
        checkpoint = None

        if model_path is not None:
            checkpoint = torch.load(
                model_path,
                map_location=self.device,
                weights_only=False,
            )

        # Use checkpoint config when available.
        # Otherwise use explicitly provided config or default config.
        if checkpoint is not None and checkpoint.get("config") is not None:
            self.config = checkpoint["config"]
        else:
            self.config = config or GPT_CONFIG_124M

        # Create model using the exact configuration
        self.model = GPTModel(self.config)

        # Load trained weights
        if checkpoint is not None:
            self.model.load_state_dict(
                checkpoint["model_state_dict"]
            )

        self.model.to(self.device)
        self.model.eval()

        # GPT-2 tokenizer
        self.tokenizer = tiktoken.get_encoding("gpt2")
        self.eos_token_id = self.tokenizer.encode(
            "<|endoftext|>",
            allowed_special={"<|endoftext|>"},
        )[0]
        self.last_generation_utf8_complete = True

    def generate(
        self,
        prompt,
        max_new_tokens=50,
        temperature=0.0,
        top_k=None,
        eos_id=None,
    ):
        """
        Yo function le user prompt bata text generate garcha.
        ``prompt``, ``max_new_tokens``, ``temperature``, ``top_k`` (optional) ra ``eos_id`` (optional) param huncha.
        Generated text return garcha.
        """

        # Convert prompt → token IDs
        if eos_id is None:
            eos_id = self.eos_token_id
        token_ids = text_to_token_ids(
            prompt,
            self.tokenizer,
        ).to(self.device)

        # Generate new tokens
        output_ids = generate(
            model=self.model,
            idx=token_ids,
            max_new_tokens=max_new_tokens,
            context_size=self.config["context_length"],
            temperature=temperature,
            top_k=top_k,
            eos_id=eos_id,
        )

        # Convert token IDs → text
        output_text, self.last_generation_utf8_complete = token_ids_to_text_complete(
            output_ids,
            self.tokenizer,
            eos_id=eos_id,
        )

        return output_text

