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

from llm.decoding.sampling import generate, token_ids_to_text
from llm.gpt.config import GPT_CONFIG_124M
from llm.gpt.model import GPTModel
from llm.preprocessing.bpe import GPT2Tokenizer
from llm.preprocessing.sft_dataset import (
    SFTBatchAdapter,
    SFTConversationDataset,
    iter_jsonl,
)
from llm.training.checkpoint import load_checkpoint, save_checkpoint


SFT_METRICS_FIELDS = [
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
    "last_window_train_loss",
    "epoch_average_train_loss",
    "epoch_loss_scope",
    "run_average_train_loss",
    "run_loss_scope",
    "consumed_batches",
    "optimizer_windows",
    "successful_updates",
    "skipped_amp_updates",
    "validation_scope",
    "validation_batches_evaluated",
    "validation_batches_total",
    "validation_supervised_tokens",
]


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


def _checkpoint_optimizer_step_counts(optimizer_state_dict: Any) -> list[int]:
    if not isinstance(optimizer_state_dict, dict):
        raise ValueError("checkpoint has no optimizer state dictionary")
    state = optimizer_state_dict.get("state")
    if not isinstance(state, dict):
        raise ValueError("optimizer state dictionary has no parameter state mapping")

    counts = []
    for parameter_state in state.values():
        if not isinstance(parameter_state, dict):
            raise ValueError("optimizer parameter state is malformed")
        if not parameter_state:
            continue
        if "step" not in parameter_state:
            raise ValueError("optimizer parameter state has no step counter")
        step = parameter_state["step"]
        if torch.is_tensor(step):
            if step.numel() != 1:
                raise ValueError("optimizer step counter is not scalar")
            step = step.item()
        if (
            isinstance(step, bool)
            or not isinstance(step, (int, float))
            or not math.isfinite(float(step))
            or int(step) != step
            or step < 0
        ):
            raise ValueError("optimizer step counter is not a non-negative integer")
        counts.append(int(step))
    return counts


def _unsafe_sft_resume_error(reason: str, checkpoint_path: str | Path) -> ValueError:
    return ValueError(
        f"Cannot safely resume SFT checkpoint {checkpoint_path}: {reason}. "
        "Use a checkpoint with consistent SFT training state, or start a fresh "
        "run with --init-checkpoint PATH. Fresh initialization loads pretrained "
        "model weights only and resets optimizer, scheduler, scaler, and global_step."
    )


def _validate_sft_resume_checkpoint(
    checkpoint: dict[str, Any],
    *,
    checkpoint_path: str | Path,
    config: dict[str, Any] | None,
    training_config: dict[str, Any],
    expected_schedule_config: dict[str, Any] | None,
    scheduler: torch.optim.lr_scheduler.LRScheduler | None,
    amp_enabled: bool,
) -> None:
    def reject(reason: str) -> None:
        raise _unsafe_sft_resume_error(reason, checkpoint_path)

    extra = checkpoint.get("extra_state")
    if not isinstance(extra, dict) or extra.get("pipeline") != "bilingual_sft":
        reject("checkpoint is missing the bilingual SFT training marker")

    global_step = checkpoint.get("global_step")
    if isinstance(global_step, bool) or not isinstance(global_step, int) or global_step < 0:
        reject("global_step is missing or invalid")

    if config is not None and checkpoint.get("config") != config:
        reject("model configuration differs from the current SFT configuration")

    try:
        optimizer_steps = _checkpoint_optimizer_step_counts(
            checkpoint.get("optimizer_state_dict")
        )
    except ValueError as error:
        reject(str(error))
    if not optimizer_steps and global_step != 0:
        reject("optimizer state has no recorded update count")
    if any(step != global_step for step in optimizer_steps):
        reject(
            f"optimizer parameter step counters {sorted(set(optimizer_steps))} "
            f"do not all match global_step ({global_step})"
        )

    if extra.get("successful_optimizer_updates") != global_step:
        reject("successful optimizer-update metadata does not match global_step")

    saved_training_config = extra.get("training_config")
    if not isinstance(saved_training_config, dict):
        reject("checkpoint has no verified SFT data-loader and accumulation settings")
    if saved_training_config != training_config:
        reject(
            "data-loader or gradient-accumulation settings differ from the checkpoint"
        )

    for key in ("epoch", "batch_in_epoch", "tokens_seen"):
        value = checkpoint.get(key)
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            reject(f"checkpoint {key} metadata is missing or invalid")
    batches_per_epoch = training_config.get("train_batches_per_epoch")
    if (
        not isinstance(batches_per_epoch, int)
        or checkpoint["batch_in_epoch"] > batches_per_epoch
    ):
        reject("checkpoint batch position is outside the saved training epoch")

    saved_rng_state = checkpoint.get("rng_state")
    if not isinstance(saved_rng_state, dict) or not all(
        key in saved_rng_state for key in ("python", "numpy", "torch")
    ):
        reject("checkpoint has no complete RNG state")

    saved_scheduler_state = checkpoint.get("scheduler_state_dict")
    if scheduler is None:
        if saved_scheduler_state is not None:
            reject("checkpoint contains scheduler state but no scheduler was supplied")
    else:
        if not isinstance(saved_scheduler_state, dict):
            reject("checkpoint has no scheduler state")
        saved_last_epoch = saved_scheduler_state.get("last_epoch")
        if saved_last_epoch != global_step:
            reject("scheduler last_epoch does not match global_step")
        saved_schedule_config = saved_scheduler_state.get("_sft_schedule_config")
        if expected_schedule_config is not None:
            if saved_schedule_config is None:
                reject("checkpoint has no verifiable SFT scheduler settings")
            if saved_schedule_config != expected_schedule_config:
                reject(
                    "scheduler settings differ; use the original total_steps, "
                    "warmup_steps, and min_lr_ratio"
                )

    if amp_enabled and not checkpoint.get("scaler_state_dict"):
        reject("AMP is enabled but the checkpoint has no GradScaler state")


def _weighted_average(nll: float, supervised_tokens: int) -> float | None:
    return nll / supervised_tokens if supervised_tokens else None


def _initialize_metrics_csv(path: str | Path) -> None:
    metrics_path = Path(path)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    if metrics_path.exists() and metrics_path.stat().st_size:
        with metrics_path.open("r", newline="", encoding="utf-8") as metrics_file:
            existing_fields = next(csv.reader(metrics_file), [])
        if existing_fields != SFT_METRICS_FIELDS:
            raise ValueError(
                f"Metrics CSV {metrics_path} has a different schema. "
                "Choose a new --metrics-path to preserve the existing file."
            )
        return

    with metrics_path.open("w", newline="", encoding="utf-8") as metrics_file:
        csv.writer(metrics_file).writerow(SFT_METRICS_FIELDS)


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

    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lr_lambda,
    )
    scheduler._sft_schedule_config = {
        "total_steps": total_steps,
        "warmup_steps": warmup_steps,
        "min_lr_ratio": min_lr_ratio,
    }
    return scheduler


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
    if max_steps is not None and max_steps < 1:
        raise ValueError("max_steps must be >= 1 when specified")
    if len(train_loader) == 0:
        raise ValueError("train_loader is empty")

    rank = _rank() if rank is None else rank
    amp_enabled = (device.type == "cuda") if use_amp is None else bool(use_amp and device.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)
    train_generator = getattr(train_loader, "generator", None)
    dataloader_seed = (
        int(train_generator.initial_seed())
        if train_generator is not None
        else None
    )
    training_config = {
        "gradient_accumulation_steps": gradient_accumulation_steps,
        "train_batches_per_epoch": len(train_loader),
        "train_batch_size": getattr(train_loader, "batch_size", None),
        "dataloader_seed": dataloader_seed,
    }

    global_step = 0
    start_epoch = 0
    batch_position = 0
    tokens_seen = 0
    assistant_tokens_seen = 0
    batches_seen = 0
    optimizer_windows = 0
    skipped_amp_updates = 0
    run_training_nll = 0.0
    run_supervised_tokens = 0
    epoch_training_nll = 0.0
    epoch_supervised_tokens = 0
    run_metrics_scope = "full_run"
    epoch_metrics_scope = "full_epoch"
    last_window_train_loss: float | None = None
    last_epoch_train_loss: float | None = None
    last_val_loss: float | None = None
    last_validation_tokens = 0
    last_validation_scope = ""
    best_val_loss = float("inf")

    if resume_from_checkpoint is not None:
        expected_schedule_config = getattr(
            scheduler,
            "_sft_schedule_config",
            None,
        )
        resume_path = os.fspath(resume_from_checkpoint)
        checkpoint = load_checkpoint(
            model=model,
            optimizer=optimizer,
            scaler=scaler,
            path=resume_path,
            device=device,
            scheduler=scheduler,
            restore_rng=True,
            checkpoint_validator=lambda saved: _validate_sft_resume_checkpoint(
                saved,
                checkpoint_path=resume_path,
                config=config,
                training_config=training_config,
                expected_schedule_config=expected_schedule_config,
                scheduler=scheduler,
                amp_enabled=amp_enabled,
            ),
        )
        extra = checkpoint.get("extra_state") or {}
        global_step = int(checkpoint["global_step"])
        start_epoch = int(checkpoint["epoch"])
        batch_position = int(checkpoint["batch_in_epoch"])
        tokens_seen = int(checkpoint["tokens_seen"])
        best_val_loss = float(checkpoint["best_val_loss"])
        assistant_tokens_seen = int(extra.get("assistant_tokens_seen", 0))
        batches_seen = int(
            extra.get(
                "batches_seen",
                start_epoch * len(train_loader) + batch_position,
            )
        )
        optimizer_windows = int(extra.get("optimizer_windows", global_step))
        skipped_amp_updates = int(extra.get("skipped_amp_updates", 0))
        run_training_nll = float(extra.get("run_training_nll", 0.0))
        run_supervised_tokens = int(extra.get("run_supervised_tokens", 0))
        epoch_training_nll = float(extra.get("epoch_training_nll", 0.0))
        epoch_supervised_tokens = int(extra.get("epoch_supervised_tokens", 0))
        run_metrics_scope = extra.get(
            "run_metrics_scope",
            "since_resume" if global_step else "full_run",
        )
        epoch_metrics_scope = extra.get(
            "epoch_metrics_scope",
            "since_resume" if batch_position else "full_epoch",
        )
        last_window_train_loss = extra.get("last_window_train_loss")
        last_epoch_train_loss = extra.get("last_epoch_train_loss")
        last_val_loss = checkpoint.get("val_loss")
        last_validation_tokens = int(
            extra.get("validation_supervised_tokens", 0)
        )
        last_validation_scope = extra.get("validation_loss_scope", "")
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

    if eval_iter is not None and eval_iter < 1:
        raise ValueError("eval_iter must be >= 1 when specified")

    train_losses: list[float] = []
    epoch_average_train_losses: list[float] = []
    run_average_train_losses: list[float] = []
    val_losses: list[float] = []
    track_tokens_seen: list[int] = []
    track_assistant_tokens: list[int] = []
    track_batches_seen: list[int] = []
    track_optimizer_windows: list[int] = []
    track_skipped_amp_updates: list[int] = []

    if metrics_path and rank == 0:
        _initialize_metrics_csv(metrics_path)

    def save_training_state(
        path: str | Path,
        save_epoch: int,
        save_batch_position: int,
    ) -> None:
        epoch_average = _weighted_average(
            epoch_training_nll,
            epoch_supervised_tokens,
        )
        run_average = _weighted_average(
            run_training_nll,
            run_supervised_tokens,
        )
        train_loss = (
            epoch_average
            if epoch_average is not None
            else last_epoch_train_loss
        )
        save_checkpoint(
            model=model,
            optimizer=optimizer,
            scaler=scaler,
            epoch=save_epoch,
            global_step=global_step,
            train_loss=train_loss,
            val_loss=last_val_loss,
            config=config,
            path=path,
            scheduler=scheduler,
            batch_in_epoch=save_batch_position,
            tokens_seen=tokens_seen,
            best_val_loss=best_val_loss,
            extra_state={
                "pipeline": "bilingual_sft",
                "assistant_tokens_seen": assistant_tokens_seen,
                "batches_seen": batches_seen,
                "optimizer_windows": optimizer_windows,
                "successful_optimizer_updates": global_step,
                "skipped_amp_updates": skipped_amp_updates,
                "run_training_nll": run_training_nll,
                "run_supervised_tokens": run_supervised_tokens,
                "run_average_train_loss": run_average,
                "run_metrics_scope": run_metrics_scope,
                "epoch_training_nll": epoch_training_nll,
                "epoch_supervised_tokens": epoch_supervised_tokens,
                "epoch_average_train_loss": epoch_average,
                "epoch_metrics_scope": epoch_metrics_scope,
                "last_window_train_loss": last_window_train_loss,
                "last_epoch_train_loss": last_epoch_train_loss,
                "last_val_loss": last_val_loss,
                "validation_supervised_tokens": last_validation_tokens,
                "validation_loss_scope": last_validation_scope,
                "training_config": training_config,
                "scheduler_config": getattr(
                    scheduler,
                    "_sft_schedule_config",
                    None,
                ),
            },
        )

    optimizer.zero_grad(set_to_none=True)
    micro_step = 0
    window_target_steps = 0
    window_input_tokens = 0
    window_assistant_tokens = 0
    window_nll = 0.0
    started = time.perf_counter()
    checkpoint_epoch = start_epoch
    checkpoint_batch_position = batch_position

    for epoch in range(start_epoch, num_epochs):
        if epoch > start_epoch:
            epoch_training_nll = 0.0
            epoch_supervised_tokens = 0
            epoch_metrics_scope = "full_epoch"

        sampler = getattr(train_loader, "sampler", None)
        if hasattr(sampler, "set_epoch"):
            sampler.set_epoch(epoch)
        elif train_generator is not None and dataloader_seed is not None:
            train_generator.manual_seed(dataloader_seed + epoch)

        model.train()
        for batch_index, batch in enumerate(train_loader):
            if epoch == start_epoch and batch_index < batch_position:
                continue
            if max_steps is not None and global_step >= max_steps:
                break

            if micro_step == 0:
                window_target_steps = min(
                    gradient_accumulation_steps,
                    len(train_loader) - batch_index,
                )
            with torch.amp.autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=amp_enabled,
            ):
                loss, supervised_tokens = calc_sft_loss_batch(
                    batch,
                    model,
                    device,
                )
                if not torch.isfinite(loss):
                    raise RuntimeError(
                        f"Non-finite SFT loss at step {global_step}: {loss.item()}"
                    )
                scaled_loss = loss / window_target_steps

            scaler.scale(scaled_loss).backward()

            attn_mask = batch.get("attention_mask")
            real_input_tokens = (
                int(attn_mask.sum().item())
                if attn_mask is not None
                else int(batch["input_ids"].numel())
            )
            batches_seen += 1
            micro_step += 1
            window_input_tokens += real_input_tokens
            window_assistant_tokens += supervised_tokens
            window_nll += float(loss.detach()) * supervised_tokens
            run_training_nll += float(loss.detach()) * supervised_tokens
            run_supervised_tokens += supervised_tokens
            epoch_training_nll += float(loss.detach()) * supervised_tokens
            epoch_supervised_tokens += supervised_tokens

            end_window = micro_step >= window_target_steps
            last_batch = batch_index + 1 == len(train_loader)
            if not end_window and not last_batch:
                continue

            scaler.unscale_(optimizer)
            if grad_clip is not None and grad_clip > 0:
                grad_norm = torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    grad_clip,
                )
            else:
                grad_norm = torch.tensor(float("nan"), device=device)
            learning_rate = optimizer.param_groups[0]["lr"]
            scale_before_update = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            update_succeeded = scaler.get_scale() >= scale_before_update
            optimizer.zero_grad(set_to_none=True)

            optimizer_windows += 1
            if update_succeeded:
                global_step += 1
                if scheduler is not None:
                    scheduler.step()
            else:
                skipped_amp_updates += 1

            tokens_seen += window_input_tokens
            assistant_tokens_seen += window_assistant_tokens
            last_window_train_loss = (
                window_nll / max(window_assistant_tokens, 1)
            )
            epoch_average = _weighted_average(
                epoch_training_nll,
                epoch_supervised_tokens,
            )
            run_average = _weighted_average(
                run_training_nll,
                run_supervised_tokens,
            )
            train_losses.append(last_window_train_loss)
            epoch_average_train_losses.append(epoch_average)
            run_average_train_losses.append(run_average)
            track_tokens_seen.append(tokens_seen)
            track_assistant_tokens.append(assistant_tokens_seen)
            track_batches_seen.append(batches_seen)
            track_optimizer_windows.append(optimizer_windows)
            track_skipped_amp_updates.append(skipped_amp_updates)

            checkpoint_epoch = epoch
            checkpoint_batch_position = batch_index + 1

            should_eval = (
                update_succeeded
                and val_loader is not None
                and eval_freq > 0
                and (
                    global_step % eval_freq == 0
                    or (max_steps is not None and global_step >= max_steps)
                )
            )
            window_val_loss = None
            window_val_tokens = 0
            window_val_scope = ""
            if should_eval:
                val_loss, val_tokens = evaluate_sft_model(
                    model,
                    val_loader,
                    device,
                    eval_iter=eval_iter,
                )
                if _is_distributed() and val_tokens >= 0:
                    weighted = torch.tensor(
                        [
                            0.0 if math.isnan(val_loss) else val_loss * val_tokens,
                            float(val_tokens),
                        ],
                        device=device,
                        dtype=torch.float64,
                    )
                    dist.all_reduce(weighted, op=dist.ReduceOp.SUM)
                    if weighted[1].item() > 0:
                        val_loss = float((weighted[0] / weighted[1]).item())
                    else:
                        val_loss = float("nan")

                last_val_loss = val_loss
                last_validation_tokens = val_tokens
                evaluated_batches = (
                    len(val_loader)
                    if eval_iter is None
                    else min(eval_iter, len(val_loader))
                )
                last_validation_scope = (
                    "full"
                    if evaluated_batches == len(val_loader)
                    else f"first {evaluated_batches} of {len(val_loader)} batches"
                )
                window_val_loss = val_loss
                window_val_tokens = val_tokens
                window_val_scope = last_validation_scope
                val_losses.append(val_loss)

                if rank == 0:
                    val_ppl = (
                        math.exp(min(val_loss, 50))
                        if not math.isnan(val_loss)
                        else float("nan")
                    )
                    print(
                        f"SFT Update {global_step:06d}: "
                        f"window_train={last_window_train_loss:.4f}, "
                        f"epoch_train={epoch_average:.4f}, "
                        f"val={val_loss:.4f} ({last_validation_scope}), "
                        f"ppl={val_ppl:.3f}, lr={learning_rate:.3g}, "
                        f"assistant_tokens={assistant_tokens_seen:,}"
                    )
                    if not math.isnan(val_loss) and val_loss < best_val_loss:
                        best_val_loss = val_loss
                        if best_checkpoint_path:
                            save_training_state(
                                best_checkpoint_path,
                                epoch,
                                checkpoint_batch_position,
                            )
                if _is_distributed():
                    best_tensor = torch.tensor(
                        best_val_loss if rank == 0 else 0.0,
                        device=device,
                    )
                    dist.broadcast(best_tensor, src=0)
                    best_val_loss = float(best_tensor.item())
                model.train()

            if metrics_path and rank == 0:
                elapsed = max(time.perf_counter() - started, 1e-9)
                val_ppl = (
                    math.exp(min(window_val_loss, 50))
                    if window_val_loss is not None
                    and not math.isnan(window_val_loss)
                    else None
                )
                memory_bytes = (
                    torch.cuda.max_memory_allocated(device)
                    if amp_enabled
                    else 0
                )
                row = {
                    "step": global_step,
                    "epoch": epoch,
                    "train_loss": epoch_average,
                    "val_loss": window_val_loss,
                    "val_perplexity": val_ppl,
                    "lr": learning_rate,
                    "tokens_seen": tokens_seen,
                    "assistant_tokens_seen": assistant_tokens_seen,
                    "steps_per_second": global_step / elapsed,
                    "gpu_memory_bytes": memory_bytes,
                    "grad_norm": float(grad_norm),
                    "last_window_train_loss": last_window_train_loss,
                    "epoch_average_train_loss": epoch_average,
                    "epoch_loss_scope": epoch_metrics_scope,
                    "run_average_train_loss": run_average,
                    "run_loss_scope": run_metrics_scope,
                    "consumed_batches": batches_seen,
                    "optimizer_windows": optimizer_windows,
                    "successful_updates": global_step,
                    "skipped_amp_updates": skipped_amp_updates,
                    "validation_scope": window_val_scope,
                    "validation_batches_evaluated": (
                        evaluated_batches if should_eval else None
                    ),
                    "validation_batches_total": (
                        len(val_loader) if should_eval else None
                    ),
                    "validation_supervised_tokens": (
                        window_val_tokens if should_eval else None
                    ),
                }
                with open(metrics_path, "a", newline="", encoding="utf-8") as f:
                    csv.DictWriter(f, fieldnames=SFT_METRICS_FIELDS).writerow(row)

            due_periodic = (
                update_succeeded
                and periodic_checkpoint_steps is not None
                and periodic_checkpoint_steps > 0
                and global_step % periodic_checkpoint_steps == 0
            )
            if checkpoint_path and rank == 0 and due_periodic:
                save_training_state(
                    checkpoint_path,
                    checkpoint_epoch,
                    checkpoint_batch_position,
                )

            window_input_tokens = 0
            window_assistant_tokens = 0
            window_nll = 0.0
            micro_step = 0
            window_target_steps = 0

            if max_steps is not None and global_step >= max_steps:
                break
        else:
            last_epoch_train_loss = _weighted_average(
                epoch_training_nll,
                epoch_supervised_tokens,
            )
            checkpoint_epoch = epoch + 1
            checkpoint_batch_position = 0
            epoch_training_nll = 0.0
            epoch_supervised_tokens = 0
            epoch_metrics_scope = "full_epoch"
            continue

        if max_steps is not None and global_step >= max_steps:
            break

    if checkpoint_path and rank == 0:
        save_training_state(
            checkpoint_path,
            checkpoint_epoch,
            checkpoint_batch_position,
        )

    return {
        "train_losses": train_losses,
        "last_window_train_losses": train_losses,
        "epoch_average_train_losses": epoch_average_train_losses,
        "run_average_train_losses": run_average_train_losses,
        "val_losses": val_losses,
        "tokens_seen": track_tokens_seen,
        "assistant_tokens_seen": track_assistant_tokens,
        "batches_seen_history": track_batches_seen,
        "optimizer_windows_history": track_optimizer_windows,
        "skipped_amp_updates_history": track_skipped_amp_updates,
        "global_step": global_step,
        "successful_updates": global_step,
        "optimizer_windows": optimizer_windows,
        "skipped_amp_updates": skipped_amp_updates,
        "batches_seen": batches_seen,
        "total_tokens_seen": tokens_seen,
        "total_assistant_tokens_seen": assistant_tokens_seen,
        "run_metrics_scope": run_metrics_scope,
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
    eos_id: int | None = None,
) -> str:
    """Generate an assistant response for a formatted conversation prompt."""
    was_training = model.training
    base_model = _unwrap(model)
    base_model.eval()
    try:
        context_size = _model_context_length(base_model)
        prompt_ids = tokenizer.encode(format_chat_prompt(messages))
        available_tokens = context_size - len(prompt_ids)
        if available_tokens < 1:
            raise ValueError(
                "Conversation prompt leaves no room for a generated token."
            )
        if not isinstance(max_new_tokens, int) or max_new_tokens < 0:
            raise ValueError("max_new_tokens must be >= 0")
        max_new_tokens = min(max_new_tokens, available_tokens)
        if eos_id is None:
            eos_id = tokenizer.encode(
                "<|endoftext|>",
                allowed_special={"<|endoftext|>"},
            )[0]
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
        generated_ids = output_ids[:, idx.shape[1]:]
        return token_ids_to_text(
            generated_ids,
            tokenizer,
            eos_id=eos_id,
        ).strip()
    finally:
        if was_training:
            model.train()
