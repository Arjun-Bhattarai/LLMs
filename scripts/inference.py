import argparse
import math
import os
from pathlib import Path

import torch

from llm.inference.gpt2_pipeline import GPT2Pipeline
from llm.training.sft_trainer import format_chat_prompt


CHECKPOINT_PATH = Path(
    os.environ.get(
        "CHECKPOINT_PATH",
        "checkpoints/gpt2_bilingual_sft_step_300000.pt",
    )
)
MAX_NEW_TOKENS = 128
MAX_HISTORY_TURNS = 4


def make_prompt(history, user_message, system_prompt=None):
    messages = (
        [{"role": "system", "content": system_prompt}]
        if system_prompt is not None
        else []
    )
    for user, assistant in history:
        messages.extend(
            [
                {"role": "user", "content": user},
                {"role": "assistant", "content": assistant},
            ]
        )
    messages.append({"role": "user", "content": user_message})
    return format_chat_prompt(messages)


def extract_assistant_response(generated_text, prompt):
    if not generated_text.startswith(prompt):
        raise RuntimeError("Generated text did not begin with the input prompt.")
    response = generated_text[len(prompt):]
    response = response.split("\nuser:", 1)[0]
    response = response.split("<|endoftext|>", 1)[0]
    return response.strip()


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Chat with a bilingual GPT-2 SFT checkpoint."
    )
    parser.add_argument("--checkpoint-path", type=Path, default=CHECKPOINT_PATH)
    parser.add_argument("--max-new-tokens", type=int, default=MAX_NEW_TOKENS)
    parser.add_argument(
        "--system-prompt",
        default=None,
        help="Optional system instruction serialized before chat history.",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.0,
        help="Use 0 for greedy decoding; positive values enable sampling.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=0,
        help="Restrict sampling to the top-k tokens; use 0 to disable.",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    if args.max_new_tokens < 1:
        parser.error("--max-new-tokens must be >= 1")
    if not math.isfinite(args.temperature) or args.temperature < 0:
        parser.error("--temperature must be finite and >= 0")
    if args.top_k < 0:
        parser.error("--top-k must be >= 0")
    return args


def main(argv=None):
    args = parse_args(argv)
    if not args.checkpoint_path.is_file():
        raise FileNotFoundError(
            f"Checkpoint not found: {args.checkpoint_path}. "
            "Pass --checkpoint-path or set CHECKPOINT_PATH to its location."
        )

    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    print(f"Loading bilingual GPT-2 from {args.checkpoint_path}...")
    llm = GPT2Pipeline(
        model_size="124M",
        checkpoint_path=str(args.checkpoint_path),
    )
    print("Loaded. Type 'exit' to quit.\n")

    history = []

    while True:
        user_message = input("You: ").strip()

        if user_message.lower() in {"exit", "quit"}:
            break
        if not user_message:
            continue

        prompt = make_prompt(
            history,
            user_message,
            system_prompt=args.system_prompt,
        )

        # Remove old turns if needed to leave room for the generated response.
        while history and (
            len(llm.tokenizer.encode(prompt)) + args.max_new_tokens
            > llm.context_length
        ):
            history.pop(0)
            prompt = make_prompt(
                history,
                user_message,
                system_prompt=args.system_prompt,
            )

        prompt_tokens = len(llm.tokenizer.encode(prompt))
        available_tokens = llm.context_length - prompt_tokens
        if available_tokens < 1:
            print("Your message is too long for the model's context window.")
            continue

        full_text = llm.generate(
            prompt,
            max_new_tokens=min(args.max_new_tokens, available_tokens),
            temperature=args.temperature,
            top_k=args.top_k or None,
            eos_id=llm.eos_token_id,
        )

        answer = extract_assistant_response(full_text, prompt)

        print(f"\nAssistant: {answer}\n")
        history.append((user_message, answer))

        if len(history) > MAX_HISTORY_TURNS:
            history = history[-MAX_HISTORY_TURNS:]


if __name__ == "__main__":
    main()