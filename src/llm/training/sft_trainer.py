"""Separate Supervised Fine-Tuning (SFT) training pipeline for GPT-2.

Reuses the existing GPTModel, GPT2Tokenizer, and atomic checkpoint helpers
without modifying the WikiText continued-pretraining pipeline.
"""

from __future__ import annotations

import csv
import math
import os
import time
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

from llm.decoding.sampling import generate
from llm.gpt.config import GPT_CONFIG_124M
from llm.gpt.model import GPTModel
from llm.preprocessing.bpe import GPT2Tokenizer
from llm.preprocessing.sft_dataset import (
    SFTBatchAdapter,
    SFTConversationDataset,
    iter_jsonl,
)
from llm.training.checkpoint import load_checkpoint, save_checkpoint


def _rank() -> int:
    return dist.get_rank() if dist.is_available() and dist.is_initialized() else 0


def _is_distributed() -> bool:
    return dist.is_available() and dist.is_initialized()


def _unwrap(model: torch.nn.Module) -> torch.nn.Module:
    return model.module if hasattr(model, "module") else model


def load_sft_jsonl(path: str | Path, max_examples: int | None = None) -> list[dict]:
    """Load and validate JSONL conversation records from disk."""
    if max_examples is not None and max_examples < 1:
        raise ValueError("max_examples must be >= 1 when specified")

    records: list[dict] = []
    for line_number, record in iter_jsonl(path):
        if "__parse_error__" in record:
            raise ValueError(
                f"Invalid JSON in {path} at line {line_number}: {record['__parse_error__']}"
            )
        records.append(record)
        if max_examples is not None and len(records) >= max_examples:
            break

    if not records:
        raise ValueError(f"No conversation records found in {path}")
    return records


def build_sft_dataloader(
    dataset: SFTConversationDataset,
    batch_size: int = 1,
    pad_id: int = 50256,
    context_length: int = GPT_CONFIG_124M["context_length"],
    shuffle: bool = True,
    drop_last: bool = False,
    num_workers: int = 0,
    seed: int = 42,
    distributed: bool = False,
    rank: int = 0,
    world_size: int = 1,
    pin_memory: bool | None = None,
) -> DataLoader:
    """Create a DataLoader using SFTBatchAdapter (padding + single causal shift)."""
    adapter = SFTBatchAdapter(pad_id=pad_id, context_length=context_length)
    use_pin_memory = torch.cuda.is_available() if pin_memory is None else pin_memory

    if distributed:
        sampler = DistributedSampler(
            dataset,
            num_replicas=world_size,
            rank=rank,
            shuffle=shuffle,
            drop_last=drop_last,
            seed=seed,
        )
        return DataLoader(
            dataset,
            batch_size=batch_size,
            sampler=sampler,
            drop_last=drop_last,
            num_workers=num_workers,
            collate_fn=adapter,
            pin_memory=use_pin_memory,
            persistent_workers=num_workers > 0,
        )

    generator = torch.Generator().manual_seed(seed) if shuffle else None
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=drop_last,
        num_workers=num_workers,
        collate_fn=adapter,
        generator=generator,
        pin_memory=use_pin_memory,
        persistent_workers=num_workers > 0,
    )


def _model_context_length(model: torch.nn.Module) -> int:
    return int(_unwrap(model).pos_emb.weight.shape[0])


def calc_sft_loss_batch(
    batch: dict[str, torch.Tensor],
    model: torch.nn.Module,
    device: torch.device | str,
) -> tuple[torch.Tensor, int]:
    """Compute assistant-only cross-entropy loss on pre-shifted SFT batches.

    Expects ``batch`` from :class:`SFTBatchAdapter` containing ``input_ids``,
    ``labels`` (already shifted once, masked with ``-100`` for non-assistant
    and padding positions), and ``attention_mask``. Does NOT shift again.
    """
    input_ids = batch["input_ids"].to(device, non_blocking=True)
    labels = batch["labels"].to(device, non_blocking=True)
    attention_mask = batch.get("attention_mask")
    if attention_mask is not None:
        attention_mask = attention_mask.to(device, non_blocking=True).bool()
        if attention_mask.shape != input_ids.shape:
            raise ValueError(
                f"attention_mask shape {tuple(attention_mask.shape)} does not match "
                f"input_ids shape {tuple(input_ids.shape)}"
            )
        # Defensively ensure padded input positions never supervise loss targets.
        labels = labels.masked_fill(~attention_mask, -100)

    if input_ids.shape != labels.shape:
        raise ValueError(
            f"input_ids shape {tuple(input_ids.shape)} does not match "
            f"labels shape {tuple(labels.shape)}"
        )

    seq_len = input_ids.shape[1]
    max_ctx = _model_context_length(model)
    if seq_len > max_ctx:
        raise ValueError(
            f"Sequence length {seq_len} exceeds model context_length {max_ctx}"
        )

    supervised_tokens = int(labels.ne(-100).sum().item())
    if supervised_tokens == 0:
        raise ValueError("SFT batch contains no supervised assistant target tokens")

    logits = model(input_ids, attention_mask=attention_mask)
    loss = F.cross_entropy(
        logits.flatten(0, 1),
        labels.flatten(),
        ignore_index=-100,
    )
    return loss, supervised_tokens


def evaluate_sft_model(
    model: torch.nn.Module,
    val_loader: DataLoader,
    device: torch.device | str,
    eval_iter: int | None = None,
) -> tuple[float, int]:
    """Compute token-weighted average validation loss across SFT batches."""
    if len(val_loader) == 0:
        return float("nan"), 0

    num_batches = len(val_loader) if eval_iter is None else min(eval_iter, len(val_loader))
    was_training = model.training
    model.eval()

    total_nll = 0.0
    total_tokens = 0
    with torch.inference_mode():
        for batch_idx, batch in enumerate(val_loader):
            if batch_idx >= num_batches:
                break
            loss, supervised_tokens = calc_sft_loss_batch(batch, model, device)
            total_nll += float(loss.item()) * supervised_tokens
            total_tokens += supervised_tokens

    if was_training:
        model.train()

    if total_tokens == 0:
        return float("nan"), 0
    return total_nll / total_tokens, total_tokens


def build_sft_optimizer(
    model: torch.nn.Module,
    lr: float = 2e-5,
    weight_decay: float = 0.1,
    betas: tuple[float, float] = (0.9, 0.95),
    eps: float = 1e-8,
) -> torch.optim.AdamW:
    """Create AdamW optimizer matching GPT-2 weight-decay parameter grouping."""
    decay_params = [
        p for p in model.parameters() if p.requires_grad and p.ndim >= 2
    ]
    no_decay_params = [
        p for p in model.parameters() if p.requires_grad and p.ndim < 2
    ]
    return torch.optim.AdamW(
        [
            {"params": decay_params, "weight_decay": weight_decay},
            {"params": no_decay_params, "weight_decay": 0.0},
        ],
        lr=lr,
        betas=betas,
        eps=eps,
    )


def build_cosine_scheduler(
    optimizer: torch.optim.Optimizer,
    total_steps: int,
    warmup_steps: int = 0,
    min_lr_ratio: float = 0.1,
) -> torch.optim.lr_scheduler.LambdaLR:
    """Create a linear-warmup + cosine-decay LR scheduler."""
    total_steps = max(1, int(total_steps))
    warmup_steps = max(0, min(int(warmup_steps), total_steps))
    min_lr_ratio = max(0.0, min(1.0, float(min_lr_ratio)))

    def lr_lambda(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        if total_steps <= warmup_steps:
            return 1.0
        progress = min(
            max((step - warmup_steps) / float(total_steps - warmup_steps), 0.0),
            1.0,
        )
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)


def load_pretrained_weights_for_sft(
    model: torch.nn.Module,
    checkpoint_path: str | Path,
    device: torch.device | str = "cpu",
) -> dict[str, Any]:
    """Load only model weights from a pretrained checkpoint (e.g., 1M WikiText)."""
    checkpoint = load_checkpoint(
        model=model,
        optimizer=None,
        scaler=None,
        path=os.fspath(checkpoint_path),
        device=device,
        scheduler=None,
        restore_rng=False,
    )
    return checkpoint


def build_gpt2_sft_model(
    config: dict[str, Any] | None = None,
    init_checkpoint_path: str | Path | None = None,
    device: torch.device | str = "cpu",
) -> GPTModel:
    """Instantiate GPTModel and optionally load pretrained WikiText weights."""
    cfg = dict(config or GPT_CONFIG_124M)
    model = GPTModel(cfg)
    if init_checkpoint_path is not None:
        load_pretrained_weights_for_sft(
            model=model,
            checkpoint_path=init_checkpoint_path,
            device=device,
        )
    model.to(device)
    return model


def train_sft(
    model: torch.nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader | None,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    num_epochs: int = 1,
    eval_freq: int = 100,
    eval_iter: int | None = 20,
    checkpoint_path: str | Path | None = None,
    best_checkpoint_path: str | Path | None = None,
    metrics_path: str | Path | None = None,
    config: dict[str, Any] | None = None,
    max_steps: int | None = None,
    init_from_checkpoint: str | Path | None = None,
    resume_from_checkpoint: str | Path | None = None,
    scheduler: torch.optim.lr_scheduler.LRScheduler | None = None,
    gradient_accumulation_steps: int = 1,
    grad_clip: float | None = 1.0,
    periodic_checkpoint_steps: int | None = 1000,
    use_amp: bool | None = None,
    rank: int | None = None,
) -> dict[str, Any]:
    """Run supervised fine-tuning with assistant-only loss, validation, and checkpointing."""
    if gradient_accumulation_steps < 1:
        raise ValueError("gradient_accumulation_steps must be >= 1")
    if num_epochs < 1:
        raise ValueError("num_epochs must be >= 1")
    if len(train_loader) == 0:
        raise ValueError("train_loader is empty")

    rank = _rank() if rank is None else rank
    amp_enabled = (device.type == "cuda") if use_amp is None else bool(use_amp and device.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)

    global_step = 0
    start_epoch = 0
    batch_position = 0
    tokens_seen = 0
    assistant_tokens_seen = 0
    best_val_loss = float("inf")

    if resume_from_checkpoint is not None:
        checkpoint = load_checkpoint(
            model=model,
            optimizer=optimizer,
            scaler=scaler,
            path=os.fspath(resume_from_checkpoint),
            device=device,
            scheduler=scheduler,
            restore_rng=True,
        )
        global_step = int(checkpoint["global_step"])
        start_epoch = int(checkpoint["epoch"])
        batch_position = int(checkpoint["batch_in_epoch"])
        tokens_seen = int(checkpoint["tokens_seen"])
        best_val_loss = float(checkpoint["best_val_loss"])
        extra = checkpoint.get("extra_state") or {}
        assistant_tokens_seen = int(extra.get("assistant_tokens_seen", 0))
        if rank == 0:
            print(
                f"Resumed SFT from step {global_step}, epoch {start_epoch}, "
                f"batch {batch_position}, best_val_loss={best_val_loss:.4f}"
            )
    elif init_from_checkpoint is not None:
        ckpt = load_pretrained_weights_for_sft(
            model=model,
            checkpoint_path=init_from_checkpoint,
            device=device,
        )
        if rank == 0:
            print(
                f"Initialized SFT weights from {init_from_checkpoint} "
                f"(pretrained step={ckpt.get('global_step', 'unknown')}); starting SFT at step 0"
            )

    train_losses: list[float] = []
    val_losses: list[float] = []
    track_tokens_seen: list[int] = []
    track_assistant_tokens: list[int] = []

    if metrics_path and rank == 0 and not os.path.exists(metrics_path):
        os.makedirs(os.path.dirname(os.path.abspath(metrics_path)), exist_ok=True)
        with open(metrics_path, "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(
                [
                    "step",
                    "epoch",
                    "train_loss",
                    "val_loss",
                    "val_perplexity",
                    "lr",
                    "tokens_seen",
                    "assistant_tokens_seen",
                    "steps_per_second",
                    "gpu_memory_bytes",
                    "grad_norm",
                ]
            )

    optimizer.zero_grad(set_to_none=True)
    micro_step = 0
    window_input_tokens = 0
    window_assistant_tokens = 0
    window_nll = 0.0
    started = time.perf_counter()
    last_step_loss: float | None = None
    last_batch_pos = batch_position
    last_saved_step: int | None = None

    for epoch in range(start_epoch, num_epochs):
        sampler = getattr(train_loader, "sampler", None)
        if hasattr(sampler, "set_epoch"):
            sampler.set_epoch(epoch)
        elif hasattr(train_loader, "generator") and train_loader.generator is not None:
            train_loader.generator.manual_seed(epoch)

        model.train()
        for batch_index, batch in enumerate(train_loader):
            if epoch == start_epoch and batch_index < batch_position:
                continue
            if max_steps is not None and global_step >= max_steps:
                break

            with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=amp_enabled):
                loss, supervised_tokens = calc_sft_loss_batch(batch, model, device)
                if not torch.isfinite(loss):
                    raise RuntimeError(f"Non-finite SFT loss at step {global_step}: {loss.item()}")
                scaled_loss = loss / gradient_accumulation_steps

            scaler.scale(scaled_loss).backward()

            attn_mask = batch.get("attention_mask")
            real_input_tokens = (
                int(attn_mask.sum().item())
                if attn_mask is not None
                else int(batch["input_ids"].numel())
            )
            micro_step += 1
            window_input_tokens += real_input_tokens
            window_assistant_tokens += supervised_tokens
            window_nll += float(loss.detach()) * supervised_tokens

            end_window = micro_step >= gradient_accumulation_steps
            last_batch = batch_index + 1 == len(train_loader)
            if not end_window and not last_batch:
                continue

            scaler.unscale_(optimizer)
            if grad_clip is not None and grad_clip > 0:
                grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            else:
                grad_norm = torch.tensor(float("nan"), device=device)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            if scheduler is not None:
                scheduler.step()

            global_step += 1
            tokens_seen += window_input_tokens
            assistant_tokens_seen += window_assistant_tokens
            step_loss = window_nll / max(window_assistant_tokens, 1)
            last_step_loss = step_loss
            last_batch_pos = batch_index + 1
            train_losses.append(step_loss)
            track_tokens_seen.append(tokens_seen)
            track_assistant_tokens.append(assistant_tokens_seen)

            window_input_tokens = 0
            window_assistant_tokens = 0
            window_nll = 0.0
            micro_step = 0

            should_eval = (
                val_loader is not None
                and eval_freq > 0
                and (global_step % eval_freq == 0 or (max_steps is not None and global_step >= max_steps))
            )
            if should_eval:
                val_loss, val_tokens = evaluate_sft_model(model, val_loader, device, eval_iter=eval_iter)
                if _is_distributed() and val_tokens >= 0:
                    vals = torch.tensor([val_loss, float(val_tokens)], device=device, dtype=torch.float64)
                    # Weighted reduction when possible; fall back to mean if zero tokens.
                    weighted = torch.tensor(
                        [0.0 if math.isnan(val_loss) else val_loss * val_tokens, float(val_tokens)],
                        device=device,
                        dtype=torch.float64,
                    )
                    dist.all_reduce(weighted, op=dist.ReduceOp.SUM)
                    if weighted[1].item() > 0:
                        val_loss = float((weighted[0] / weighted[1]).item())
                    else:
                        dist.all_reduce(vals, op=dist.ReduceOp.SUM)
                        val_loss = float(vals[0].item() / max(dist.get_world_size(), 1))

                val_losses.append(val_loss)
                if rank == 0:
                    elapsed = max(time.perf_counter() - started, 1e-9)
                    lr = optimizer.param_groups[0]["lr"]
                    mem = torch.cuda.max_memory_allocated(device) if amp_enabled else 0
                    val_ppl = math.exp(min(val_loss, 50)) if not math.isnan(val_loss) else float("nan")
                    print(
                        f"SFT Step {global_step:06d}: train {step_loss:.4f}, "
                        f"val {val_loss:.4f}, ppl {val_ppl:.3f}, lr {lr:.3g}, "
                        f"asst_tokens {assistant_tokens_seen:,}"
                    )
                    if metrics_path:
                        with open(metrics_path, "a", newline="", encoding="utf-8") as f:
                            csv.writer(f).writerow(
                                [
                                    global_step,
                                    epoch,
                                    step_loss,
                                    val_loss,
                                    val_ppl,
                                    lr,
                                    tokens_seen,
                                    assistant_tokens_seen,
                                    global_step / elapsed,
                                    mem,
                                    float(grad_norm),
                                ]
                            )
                    if not math.isnan(val_loss) and val_loss < best_val_loss:
                        best_val_loss = val_loss
                        if best_checkpoint_path:
                            save_checkpoint(
                                model=model,
                                optimizer=optimizer,
                                scaler=scaler,
                                epoch=epoch,
                                global_step=global_step,
                                train_loss=step_loss,
                                val_loss=val_loss,
                                config=config,
                                path=best_checkpoint_path,
                                scheduler=scheduler,
                                batch_in_epoch=last_batch_pos,
                                tokens_seen=tokens_seen,
                                best_val_loss=best_val_loss,
                                extra_state={
                                    "pipeline": "bilingual_sft",
                                    "assistant_tokens_seen": assistant_tokens_seen,
                                },
                            )
                if _is_distributed():
                    best_tensor = torch.tensor(best_val_loss if rank == 0 else 0.0, device=device)
                    dist.broadcast(best_tensor, src=0)
                    best_val_loss = float(best_tensor.item())
                model.train()

            due_periodic = (
                periodic_checkpoint_steps is not None
                and periodic_checkpoint_steps > 0
                and global_step % periodic_checkpoint_steps == 0
            )
            if checkpoint_path and rank == 0 and (due_periodic or (max_steps is not None and global_step >= max_steps)):
                save_checkpoint(
                    model=model,
                    optimizer=optimizer,
                    scaler=scaler,
                    epoch=epoch,
                    global_step=global_step,
                    train_loss=step_loss,
                    val_loss=val_losses[-1] if val_losses else None,
                    config=config,
                    path=checkpoint_path,
                    scheduler=scheduler,
                    batch_in_epoch=last_batch_pos,
                    tokens_seen=tokens_seen,
                    best_val_loss=best_val_loss,
                    extra_state={
                        "pipeline": "bilingual_sft",
                        "assistant_tokens_seen": assistant_tokens_seen,
                    },
                )
                last_saved_step = global_step

            if max_steps is not None and global_step >= max_steps:
                break
        else:
            batch_position = 0
            last_batch_pos = 0
            continue

        if max_steps is not None and global_step >= max_steps:
            break

    if checkpoint_path and rank == 0 and last_saved_step != global_step:
        save_checkpoint(
            model=model,
            optimizer=optimizer,
            scaler=scaler,
            epoch=num_epochs if max_steps is None or global_step < max_steps else epoch,
            global_step=global_step,
            train_loss=last_step_loss,
            val_loss=val_losses[-1] if val_losses else None,
            config=config,
            path=checkpoint_path,
            scheduler=scheduler,
            batch_in_epoch=0 if (max_steps is None or global_step < max_steps) else last_batch_pos,
            tokens_seen=tokens_seen,
            best_val_loss=best_val_loss,
            extra_state={
                "pipeline": "bilingual_sft",
                "assistant_tokens_seen": assistant_tokens_seen,
            },
        )

    return {
        "train_losses": train_losses,
        "val_losses": val_losses,
        "tokens_seen": track_tokens_seen,
        "assistant_tokens_seen": track_assistant_tokens,
        "global_step": global_step,
        "best_val_loss": best_val_loss,
    }


def format_chat_prompt(messages: list[dict[str, str]]) -> str:
    """Serialize conversation history and append the assistant turn cue."""
    parts = [f"{msg['role']}: {msg['content']}\n" for msg in messages]
    parts.append("assistant: ")
    return "".join(parts)


def generate_sft_response(
    model: torch.nn.Module,
    tokenizer: GPT2Tokenizer,
    messages: list[dict[str, str]],
    device: torch.device | str,
    max_new_tokens: int = 64,
    temperature: float = 0.0,
    top_k: int | None = None,
    eos_id: int = 50256,
) -> str:
    """Generate an assistant response for a formatted conversation prompt."""
    was_training = model.training
    base_model = _unwrap(model)
    base_model.eval()
    context_size = _model_context_length(base_model)
    prompt_ids = tokenizer.encode(format_chat_prompt(messages))
    max_prompt = max(1, context_size - 1)
    if len(prompt_ids) > max_prompt:
        prompt_ids = prompt_ids[-max_prompt:]
    idx = torch.tensor(prompt_ids, dtype=torch.long, device=device).unsqueeze(0)
    with torch.inference_mode():
        output_ids = generate(
            model=base_model,
            idx=idx,
            max_new_tokens=max_new_tokens,
            context_size=context_size,
            temperature=temperature,
            top_k=top_k,
            eos_id=eos_id,
        )
    generated = output_ids[0, idx.shape[1]:].tolist()
    if was_training:
        model.train()
    return tokenizer.decode(generated).strip()
