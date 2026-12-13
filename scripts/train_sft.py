"""Standalone CLI entrypoint for bilingual GPT-2 124M Supervised Fine-Tuning."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

DEFAULT_CACHE = PROJECT_ROOT / "tokenizer_cache"
if DEFAULT_CACHE.is_dir() and "TIKTOKEN_CACHE_DIR" not in os.environ:
    os.environ["TIKTOKEN_CACHE_DIR"] = str(DEFAULT_CACHE)

from llm.gpt.config import GPT_CONFIG_124M  # noqa: E402
from llm.preprocessing.bpe import GPT2Tokenizer  # noqa: E402
from llm.preprocessing.sft_dataset import SFTConversationDataset  # noqa: E402
from llm.training.sft_trainer import (  # noqa: E402
    build_cosine_scheduler,
    build_gpt2_sft_model,
    build_sft_dataloader,
    build_sft_optimizer,
    load_sft_jsonl,
    train_sft,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train GPT-2 124M with bilingual conversational SFT.")
    parser.add_argument("--train-path", type=Path, default=Path("data/bilingual_sft/train.jsonl"))
    parser.add_argument("--val-path", type=Path, default=Path("data/bilingual_sft/validation.jsonl"))
    parser.add_argument("--init-checkpoint", type=Path, default=Path("checkpoints/gpt2_wikitext_1M.pt"))
    parser.add_argument("--resume-checkpoint", type=Path, default=None)
    parser.add_argument(
        "--auto-resume",
        action="store_true",
        help=(
            "Attempt resume from --checkpoint-path if it exists. Incompatible "
            "or legacy checkpoints are refused without falling back to fresh training."
        ),
    )
    parser.add_argument("--checkpoint-path", type=Path, default=Path("checkpoints/gpt2_bilingual_sft_latest.pt"))
    parser.add_argument("--best-checkpoint-path", type=Path, default=Path("checkpoints/gpt2_bilingual_sft_best.pt"))
    parser.add_argument("--metrics-path", type=Path, default=Path("results/sft_training_metrics.csv"))
    parser.add_argument("--context-length", type=int, default=GPT_CONFIG_124M["context_length"])
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum-steps", type=int, default=8)
    parser.add_argument("--num-epochs", type=int, default=2)
    parser.add_argument(
        "--max-steps",
        type=int,
        default=None,
        help="Stop after this many successful optimizer updates (not batches).",
    )
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--min-lr-ratio", type=float, default=0.1)
    parser.add_argument("--warmup-steps", type=int, default=200)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--eval-freq", type=int, default=500)
    parser.add_argument("--eval-iter", type=int, default=50)
    parser.add_argument("--periodic-checkpoint-steps", type=int, default=1000)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-train-examples", type=int, default=None)
    parser.add_argument("--max-val-examples", type=int, default=None)
    parser.add_argument("--no-amp", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> dict:
    args = parse_args(argv)
    if args.context_length < 2 or args.context_length > GPT_CONFIG_124M["context_length"]:
        raise ValueError(
            f"context_length must be in [2, {GPT_CONFIG_124M['context_length']}], got {args.context_length}"
        )
    if args.num_epochs < 1:
        raise ValueError("--num-epochs must be >= 1")
    if args.grad_accum_steps < 1:
        raise ValueError("--grad-accum-steps must be >= 1")
    if args.max_steps is not None and args.max_steps < 1:
        raise ValueError("--max-steps must be >= 1 when specified")
    if args.warmup_steps < 0:
        raise ValueError("--warmup-steps must be >= 0")
    if not 0.0 <= args.min_lr_ratio <= 1.0:
        raise ValueError("--min-lr-ratio must be between 0 and 1")

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tokenizer = GPT2Tokenizer()
    eot_id = tokenizer.encode("<|endoftext|>", allowed_special={"<|endoftext|>"})[0]

    train_records = load_sft_jsonl(args.train_path, max_examples=args.max_train_examples)
    val_records = load_sft_jsonl(args.val_path, max_examples=args.max_val_examples)

    train_dataset = SFTConversationDataset(train_records, tokenizer=tokenizer, max_length=args.context_length)
    val_dataset = SFTConversationDataset(val_records, tokenizer=tokenizer, max_length=args.context_length)

    train_loader = build_sft_dataloader(
        train_dataset,
        batch_size=args.batch_size,
        pad_id=eot_id,
        context_length=args.context_length,
        shuffle=True,
        drop_last=False,
        num_workers=args.num_workers,
        seed=args.seed,
    )
    val_loader = build_sft_dataloader(
        val_dataset,
        batch_size=args.batch_size,
        pad_id=eot_id,
        context_length=args.context_length,
        shuffle=False,
        drop_last=False,
        num_workers=args.num_workers,
        seed=args.seed,
    )

    config = dict(GPT_CONFIG_124M)

    resume_path = args.resume_checkpoint
    if resume_path is None and args.auto_resume and args.checkpoint_path.exists():
        resume_path = args.checkpoint_path
    if resume_path is not None and not resume_path.is_file():
        raise FileNotFoundError(f"Resume checkpoint not found: {resume_path}")

    if args.checkpoint_path.resolve() == args.init_checkpoint.resolve():
        raise ValueError("--checkpoint-path must not overwrite --init-checkpoint")
    if args.checkpoint_path.resolve() == args.best_checkpoint_path.resolve():
        raise ValueError("--checkpoint-path and --best-checkpoint-path must differ")
    if args.best_checkpoint_path.resolve() == args.init_checkpoint.resolve():
        raise ValueError("--best-checkpoint-path must not overwrite --init-checkpoint")
    if resume_path is not None and resume_path.resolve() == args.init_checkpoint.resolve():
        raise ValueError("--resume-checkpoint must point to an SFT checkpoint, not --init-checkpoint")
    if resume_path is None:
        existing_outputs = [
            path
            for path in (args.checkpoint_path, args.best_checkpoint_path)
            if path.exists()
        ]
        if existing_outputs:
            paths = ", ".join(str(path) for path in existing_outputs)
            raise FileExistsError(
                f"Fresh training would overwrite existing checkpoint(s): {paths}. "
                "Choose new output paths or pass --resume-checkpoint with a "
                "verified-compatible SFT checkpoint."
            )

    if resume_path is not None:
        model = build_gpt2_sft_model(config=config, init_checkpoint_path=None, device=device)
        init_path = None
    else:
        if not args.init_checkpoint.is_file():
            raise FileNotFoundError(
                f"Pretrained checkpoint not found at {args.init_checkpoint.resolve()}. "
                "Supply a pretrained checkpoint with --init-checkpoint PATH. "
                "No SFT checkpoint is substituted."
            )
        model = build_gpt2_sft_model(config=config, init_checkpoint_path=None, device=device)
        init_path = args.init_checkpoint

    optimizer = build_sft_optimizer(model, lr=args.lr, weight_decay=args.weight_decay)

    # A final partial accumulation window is one planned optimizer update.
    steps_per_epoch = max(1, (len(train_loader) + args.grad_accum_steps - 1) // args.grad_accum_steps)
    total_steps = args.max_steps if args.max_steps is not None else steps_per_epoch * args.num_epochs
    scheduler = build_cosine_scheduler(
        optimizer,
        total_steps=total_steps,
        warmup_steps=args.warmup_steps,
        min_lr_ratio=args.min_lr_ratio,
    )

    return train_sft(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=optimizer,
        device=device,
        num_epochs=args.num_epochs,
        eval_freq=args.eval_freq,
        eval_iter=args.eval_iter,
        checkpoint_path=args.checkpoint_path,
        best_checkpoint_path=args.best_checkpoint_path,
        metrics_path=args.metrics_path,
        config=config,
        max_steps=args.max_steps,
        init_from_checkpoint=init_path,
        resume_from_checkpoint=resume_path,
        scheduler=scheduler,
        gradient_accumulation_steps=args.grad_accum_steps,
        grad_clip=args.grad_clip,
        periodic_checkpoint_steps=args.periodic_checkpoint_steps,
        use_amp=not args.no_amp,
    )


if __name__ == "__main__":
    main()
