import os
from pathlib import Path

from llm.inference.gpt2_pipeline import GPT2Pipeline


CHECKPOINT_PATH = Path(
    os.environ.get(
        "CHECKPOINT_PATH",
        "checkpoints/gpt2_bilingual_sft_10k.pt",
    )
)
MAX_NEW_TOKENS = 128
MAX_HISTORY_TURNS = 4
EOT_ID = 50256


def make_prompt(history, user_message):
    earlier_turns = "".join(
        f"user: {user}\nassistant: {assistant}\n"
        for user, assistant in history
    )
    return f"{earlier_turns}user: {user_message}\nassistant: "


def main():
    if not CHECKPOINT_PATH.is_file():
        raise FileNotFoundError(
            f"Checkpoint not found: {CHECKPOINT_PATH}. "
            "Set CHECKPOINT_PATH to the location of your .pt file."
        )

    print(f"Loading bilingual GPT-2 from {CHECKPOINT_PATH}...")
    llm = GPT2Pipeline(
        model_size="124M",
        checkpoint_path=str(CHECKPOINT_PATH),
    )
    print("Loaded. Type 'exit' to quit.\n")

    history = []

    while True:
        user_message = input("You: ").strip()

        if user_message.lower() in {"exit", "quit"}:
            break
        if not user_message:
            continue

        prompt = make_prompt(history, user_message)

        # Remove old turns if needed to leave room for the generated response.
        while history and (
            len(llm.tokenizer.encode(prompt)) + MAX_NEW_TOKENS
            > llm.context_length
        ):
            history.pop(0)
            prompt = make_prompt(history, user_message)

        prompt_tokens = len(llm.tokenizer.encode(prompt))
        available_tokens = llm.context_length - prompt_tokens
        if available_tokens < 1:
            print("Your message is too long for the model's context window.")
            continue

        full_text = llm.generate(
            prompt,
            max_new_tokens=min(MAX_NEW_TOKENS, available_tokens),
            temperature=0.0,
            top_k=None,
            eos_id=EOT_ID,
        )

        if not full_text.startswith(prompt):
            raise RuntimeError("Generated text did not begin with the input prompt.")

        answer = full_text[len(prompt):]
        answer = answer.split("\nuser:", 1)[0]
        answer = answer.split("<|endoftext|>", 1)[0].strip()

        print(f"\nAssistant: {answer}\n")
        history.append((user_message, answer))

        if len(history) > MAX_HISTORY_TURNS:
            history = history[-MAX_HISTORY_TURNS:]


if __name__ == "__main__":
    main()