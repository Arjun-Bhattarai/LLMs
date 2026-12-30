
import torch
import tiktoken

from llm.gpt.config import GPT_CONFIG_124M
from llm.gpt.model import GPTModel
from llm.decoding.sampling import (
    generate,
    text_to_token_ids,
    token_ids_to_text_complete,
)


class GPT2Pipeline:
    """
    Yo reusable GPT-2 inference interface ho.
    Original pretrained GPT-2 ra fine-tuned/continued-pretraining checkpoint duitai support garcha.
    Tokenization ra text generation yei class bata huncha.
    """

    def __init__(
        self,
        model_size="124M",
        models_dir="gpt2",
        checkpoint_path=None,
        device=None,
    ):
        # Device
        self.device = device or torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        if checkpoint_path is not None:
            print(
                f"Loading trained GPT-2 checkpoint: "
                f"{checkpoint_path}"
            )

            # Your trained model uses the 124M architecture
            if model_size != "124M":
                raise ValueError(
                    "Checkpoint loading currently supports "
                    "only GPT-2 124M."
                )

            checkpoint = torch.load(
                checkpoint_path,
                map_location="cpu",
                weights_only=False,
            )
            config = checkpoint.get("config") or GPT_CONFIG_124M.copy()
            if not isinstance(config, dict):
                raise ValueError("Checkpoint model config must be a dictionary.")

            self.model = GPTModel(config)
            self.model.load_state_dict(
                checkpoint["model_state_dict"]
            )
            self.model.to(self.device)
            self.model.eval()
            self.config = config
            self.checkpoint_metadata = {
                key: checkpoint.get(key)
                for key in ("global_step", "epoch", "train_loss", "val_loss")
            }
            del checkpoint

        else:
            print("Loading original pretrained GPT-2...")
            from llm.weights.gpt2_loader import load_pretrained_gpt2

            self.model = load_pretrained_gpt2(
                model_size=model_size,
                models_dir=models_dir,
                device=self.device,
            )

        self.tokenizer = tiktoken.get_encoding("gpt2")
        self.context_length = int(self.model.pos_emb.weight.shape[0])
        self.last_generation_utf8_complete = True
        self.eos_token_id = self.tokenizer.encode(
            "<|endoftext|>",
            allowed_special={"<|endoftext|>"},
        )[0]
        model_vocab_size = int(self.model.tok_emb.weight.shape[0])
        if self.tokenizer.n_vocab != model_vocab_size:
            raise ValueError(
                f"Tokenizer vocabulary ({self.tokenizer.n_vocab}) does not match "
                f"model vocabulary ({model_vocab_size})."
            )

    def generate(
        self,
        prompt,
        max_new_tokens=50,
        temperature=1.0,
        top_k=50,
        eos_id=None,
    ):
        """
        Generate text from a prompt.
        """
        _, output_ids = self._generate_ids(
            prompt,
            max_new_tokens,
            temperature,
            top_k,
            eos_id,
        )
        output_text, self.last_generation_utf8_complete = token_ids_to_text_complete(
            output_ids,
            self.tokenizer,
            eos_id=self.eos_token_id if eos_id is None else eos_id,
        )
        return output_text

    def generate_response(
        self,
        prompt,
        max_new_tokens=50,
        temperature=1.0,
        top_k=50,
        eos_id=None,
    ):
        """Return only the assistant continuation, not the serialized prompt."""
        prompt_ids, output_ids = self._generate_ids(
            prompt,
            max_new_tokens,
            temperature,
            top_k,
            eos_id,
        )
        generated_ids = output_ids[:, prompt_ids.shape[1]:]
        response, self.last_generation_utf8_complete = token_ids_to_text_complete(
            generated_ids,
            self.tokenizer,
            eos_id=self.eos_token_id if eos_id is None else eos_id,
        )
        return response.split("\nuser:", 1)[0].strip()

    def _generate_ids(
        self,
        prompt,
        max_new_tokens,
        temperature,
        top_k,
        eos_id,
    ):
        if eos_id is None:
            eos_id = self.eos_token_id

        prompt_ids = text_to_token_ids(
            prompt,
            self.tokenizer,
        ).to(self.device)

        with torch.inference_mode():
            output_ids = generate(
                model=self.model,
                idx=prompt_ids,
                max_new_tokens=max_new_tokens,
                context_size=self.context_length,
                temperature=temperature,
                top_k=top_k,
                eos_id=eos_id,
            )

        return prompt_ids, output_ids

