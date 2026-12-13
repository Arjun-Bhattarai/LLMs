import csv
import json
import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn

from llm.gpt.config import GPT_CONFIG_124M
from llm.gpt.model import GPTModel
from llm.preprocessing.bpe import GPT2Tokenizer
from llm.preprocessing.sft_dataset import (
    SFTBatchAdapter,
    SFTConversationDataset,
)
from llm.training.checkpoint import save_checkpoint
import llm.training.sft_trainer as sft_trainer_module
from llm.training.sft_trainer import (
    build_cosine_scheduler,
    build_sft_dataloader,
    build_sft_optimizer,
    calc_sft_loss_batch,
    evaluate_sft_model,
    format_chat_prompt,
    generate_sft_response,
    load_sft_jsonl,
    train_sft,
)


def _tiny_config(context_length: int = 256) -> dict:
    cfg = dict(GPT_CONFIG_124M)
    cfg["context_length"] = context_length
    cfg["emb_dim"] = 64
    cfg["n_heads"] = 4
    cfg["n_layers"] = 2
    cfg["drop_rate"] = 0.0
    return cfg


def _sample_conversations() -> list[dict]:
    return [
        {
            "id": "en-1",
            "messages": [
                {"role": "system", "content": "You are a helpful bilingual assistant."},
                {"role": "user", "content": "What is Python?"},
                {"role": "assistant", "content": "Python is a high-level programming language."},
            ],
        },
        {
            "id": "ne-1",
            "messages": [
                {"role": "system", "content": "You are a helpful AI assistant that answers in Nepali."},
                {"role": "user", "content": "नेपालको राजधानी कहाँ हो?"},
                {"role": "assistant", "content": "नेपालको राजधानी काठमाडौं हो।"},
            ],
        },
        {
            "id": "mix-multiturn-1",
            "messages": [
                {"role": "system", "content": "Respond clearly in English or Nepali."},
                {"role": "user", "content": "नमस्ते, how are you?"},
                {"role": "assistant", "content": "नमस्ते! I am doing well, धन्यवाद।"},
                {"role": "user", "content": "Can you translate 'water' to Nepali?"},
                {"role": "assistant", "content": "'Water' लाई नेपालीमा पानी भनिन्छ।"},
            ],
        },
    ]


def _save_inconsistent_sft_checkpoint(
    checkpoint_path,
    config,
    training_config,
    *,
    total_steps=2,
    warmup_steps=0,
    min_lr_ratio=0.1,
    global_step=1,
    optimizer_step=0,
):
    model = GPTModel(config)
    optimizer = build_sft_optimizer(model)
    parameter = next(model.parameters())
    optimizer.state[parameter] = {
        "step": torch.tensor(float(optimizer_step)),
        "exp_avg": torch.zeros_like(parameter),
        "exp_avg_sq": torch.zeros_like(parameter),
    }
    scheduler = build_cosine_scheduler(
        optimizer,
        total_steps=total_steps,
        warmup_steps=warmup_steps,
        min_lr_ratio=min_lr_ratio,
    )
    scheduler.last_epoch = global_step
    save_checkpoint(
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        epoch=0,
        global_step=global_step,
        config=config,
        path=checkpoint_path,
        extra_state={
            "pipeline": "bilingual_sft",
            "successful_optimizer_updates": global_step,
            "training_config": training_config,
        },
    )


def test_assistant_only_loss_masking():
    tokenizer = GPT2Tokenizer()
    convs = [
        {
            "id": "mask-test",
            "messages": [
                {"role": "system", "content": "System instruction."},
                {"role": "user", "content": "नमस्ते, explain gravity."},
                {"role": "assistant", "content": "Gravity attracts mass."},
            ],
        }
    ]
    dataset = SFTConversationDataset(convs, tokenizer=tokenizer, max_length=256)
    row = dataset[0]
    ids = row["input_ids"].tolist()
    labels = row["labels"].tolist()

    sys_len = (
        len(tokenizer.encode("system: "))
        + len(tokenizer.encode("System instruction."))
        + len(tokenizer.encode("\n"))
    )
    usr_len = (
        len(tokenizer.encode("user: "))
        + len(tokenizer.encode("नमस्ते, explain gravity."))
        + len(tokenizer.encode("\n"))
    )
    asst_prefix_ids = tokenizer.encode("assistant: ")
    asst_content_ids = tokenizer.encode("Gravity attracts mass.")
    asst_suffix_ids = tokenizer.encode("\n")
    eot_id = tokenizer.encode("<|endoftext|>", allowed_special={"<|endoftext|>"})[0]

    masked_prefix_len = sys_len + usr_len + len(asst_prefix_ids)
    assert all(lbl == -100 for lbl in labels[:masked_prefix_len])
    assert labels[masked_prefix_len : masked_prefix_len + len(asst_content_ids)] == asst_content_ids
    suffix_start = masked_prefix_len + len(asst_content_ids)
    assert all(lbl == -100 for lbl in labels[suffix_start : suffix_start + len(asst_suffix_ids)])
    assert labels[-1] == eot_id
    assert ids[-1] == eot_id

    batch = SFTBatchAdapter(pad_id=eot_id, context_length=256)([row])
    model = GPTModel(_tiny_config(256))
    model.eval()

    with torch.no_grad():
        base_loss, supervised_count = calc_sft_loss_batch(batch, model, "cpu")
        assert supervised_count == len(asst_content_ids) + 1

    # Verify masked (-100) positions have zero influence on loss, while assistant positions do.
    masked_positions = (batch["labels"][0] == -100).nonzero(as_tuple=True)[0]
    unmasked_positions = (batch["labels"][0] != -100).nonzero(as_tuple=True)[0]
    assert len(masked_positions) > 0 and len(unmasked_positions) > 0

    class PerturbedLogitsModel(nn.Module):
        def __init__(self, inner, pos_idx, boosted_token=0):
            super().__init__()
            self.inner = inner
            self.pos_emb = inner.pos_emb
            self.pos_idx = pos_idx
            self.boosted_token = boosted_token

        def forward(self, in_idx, attention_mask=None):
            logits = self.inner(in_idx, attention_mask=attention_mask).clone()
            logits[:, self.pos_idx, :] = 0.0
            logits[:, self.pos_idx, self.boosted_token] = 100.0
            return logits

    loss_masked_perturbed, _ = calc_sft_loss_batch(
        batch, PerturbedLogitsModel(model, masked_positions), "cpu"
    )
    assert torch.isclose(base_loss, loss_masked_perturbed, atol=0.0, rtol=0.0)

    wrong_token = (int(batch["labels"][0, unmasked_positions[0]]) + 1) % GPT_CONFIG_124M["vocab_size"]
    loss_asst_perturbed, _ = calc_sft_loss_batch(
        batch, PerturbedLogitsModel(model, unmasked_positions[0], wrong_token), "cpu"
    )
    assert not torch.isclose(base_loss, loss_asst_perturbed, atol=0.0, rtol=0.0)


def test_causal_next_token_shifting_applied_once():
    tokenizer = GPT2Tokenizer()
    conv = {
        "messages": [
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "World"},
        ]
    }
    dataset = SFTConversationDataset([conv], tokenizer=tokenizer, max_length=128)
    raw = dataset[0]
    batch = SFTBatchAdapter(context_length=128)([raw])

    assert torch.equal(batch["input_ids"][0], raw["input_ids"][:-1])
    assert torch.equal(batch["labels"][0], raw["labels"][1:])

    # An oracle model predicting raw["input_ids"][t + 1] at position t must get ~0 loss
    # (which fails if calc_sft_loss_batch shifted a second time or not at all).
    raw_ids = raw["input_ids"]

    class OracleNextTokenModel(nn.Module):
        def __init__(self, expected_full_ids):
            super().__init__()
            self.pos_emb = nn.Embedding(128, 4)
            self.expected_full_ids = expected_full_ids

        def forward(self, in_idx, attention_mask=None):
            b, t = in_idx.shape
            logits = torch.full((b, t, GPT_CONFIG_124M["vocab_size"]), -50.0)
            for pos in range(t):
                target_tok = int(self.expected_full_ids[pos + 1].item())
                logits[:, pos, target_tok] = 50.0
            return logits

    loss, count = calc_sft_loss_batch(batch, OracleNextTokenModel(raw_ids), "cpu")
    assert count > 0
    assert loss.item() < 1e-5


def test_english_nepali_mixed_and_multiturn_conversations():
    tokenizer = GPT2Tokenizer()
    assert tokenizer.vocab_size == 50257
    convs = _sample_conversations()
    # Also include consecutive assistant turns as present in validation.jsonl
    convs.append(
        {
            "id": "consecutive-asst",
            "messages": [
                {"role": "user", "content": "के छ खबर?"},
                {"role": "assistant", "content": "सबै ठीक छ।"},
                {"role": "assistant", "content": "तपाईंलाई कस्तो छ?"},
            ],
        }
    )
    dataset = SFTConversationDataset(convs, tokenizer=tokenizer, max_length=256)
    assert len(dataset) == 4

    for item in dataset:
        asst_tokens = [t for t in item["labels"].tolist() if t != -100]
        assert len(asst_tokens) >= 2
        decoded = tokenizer.decode(asst_tokens)
        assert "<|endoftext|>" in decoded

    batch = SFTBatchAdapter(context_length=256)(list(dataset))
    model = GPTModel(_tiny_config(256))
    loss, supervised_tokens = calc_sft_loss_batch(batch, model, "cpu")
    assert torch.isfinite(loss)
    assert supervised_tokens > 0


def test_multiturn_overflow_splits_only_between_complete_turns():
    tokenizer = GPT2Tokenizer()
    conv = {
        "id": "split-me",
        "messages": [
            {"role": "system", "content": "Be brief."},
            {"role": "user", "content": "Turn one question about Nepal?"},
            {"role": "assistant", "content": "Turn one answer about Nepal."},
            {"role": "user", "content": "Turn two question about Python?"},
            {"role": "assistant", "content": "Turn two answer about Python."},
        ],
    }
    single_chunk_len = len(SFTConversationDataset([conv], tokenizer=tokenizer, max_length=512)[0]["input_ids"])
    # Pick max_length smaller than combined length but large enough for one turn + system + EOT
    split_limit = single_chunk_len - 5
    dataset = SFTConversationDataset([conv], tokenizer=tokenizer, max_length=split_limit)
    assert len(dataset) == 2
    for item in dataset:
        assert item["input_ids"].numel() <= split_limit
        decoded = tokenizer.decode(item["input_ids"].tolist())
        assert "system: Be brief." in decoded
        assert decoded.endswith("<|endoftext|>")


def test_padding_attention_mask_invariance_and_context_limits():
    tokenizer = GPT2Tokenizer()
    eot_id = tokenizer.encode("<|endoftext|>", allowed_special={"<|endoftext|>"})[0]
    short_conv = {
        "messages": [
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "Hello"},
        ]
    }
    long_conv = {
        "messages": [
            {"role": "user", "content": "Tell me a longer story in English and नेपाली."},
            {"role": "assistant", "content": "Once upon a time in काठमाडौं there was a curious coder."},
        ]
    }
    ds = SFTConversationDataset([short_conv, long_conv], tokenizer=tokenizer, max_length=1024)
    short_len = ds[0]["input_ids"].numel()
    long_len = ds[1]["input_ids"].numel()
    assert short_len < long_len

    adapter = SFTBatchAdapter(pad_id=eot_id, context_length=1024)
    single_batch = adapter([ds[0]])
    padded_batch = adapter([ds[0], ds[1]])

    assert padded_batch["input_ids"].shape == (2, long_len - 1)
    assert padded_batch["attention_mask"].dtype == torch.bool
    assert torch.all(padded_batch["attention_mask"][0, : short_len - 1])
    assert not torch.any(padded_batch["attention_mask"][0, short_len - 1 :])
    assert torch.all(padded_batch["labels"][0, short_len - 1 :] == -100)

    # Right-padded causal GPTModel logits at real positions must match unpadded logits.
    model = GPTModel(_tiny_config(256))
    model.eval()
    with torch.no_grad():
        logits_single = model(single_batch["input_ids"])
        logits_padded = model(padded_batch["input_ids"])[0:1, : short_len - 1, :]
        assert torch.allclose(logits_single, logits_padded, atol=1e-5, rtol=1e-5)

        loss_single, cnt_single = calc_sft_loss_batch(single_batch, model, "cpu")
        loss_padded_row0, cnt_padded_row0 = calc_sft_loss_batch(
            {k: v[0:1] for k, v in padded_batch.items()}, model, "cpu"
        )
        assert cnt_single == cnt_padded_row0
        assert torch.isclose(loss_single, loss_padded_row0, atol=1e-5, rtol=1e-5)

    # Context limit enforcement
    with pytest.raises(ValueError, match="exceeds the GPT-2 context limit"):
        SFTConversationDataset([short_conv], tokenizer=tokenizer, max_length=1025)

    oversized_single_turn = {
        "id": "too-long",
        "messages": [
            {"role": "user", "content": "Repeat word"},
            {"role": "assistant", "content": "word " * 1100},
        ],
    }
    with pytest.raises(ValueError, match="exceeds the 1024-token limit"):
        SFTConversationDataset([oversized_single_turn], tokenizer=tokenizer, max_length=1024)

    with pytest.raises(ValueError, match="exceeds the configured context length"):
        SFTBatchAdapter(context_length=8)([ds[1]])

    with pytest.raises(ValueError, match="exceeds model context_length"):
        calc_sft_loss_batch(padded_batch, GPTModel(_tiny_config(8)), "cpu")

    # Attention mask zeroing all targets raises rather than producing NaN
    zeroed_batch = dict(single_batch)
    zeroed_batch["attention_mask"] = torch.zeros_like(single_batch["attention_mask"])
    with pytest.raises(ValueError, match="no supervised assistant target tokens"):
        calc_sft_loss_batch(zeroed_batch, model, "cpu")


def test_finite_forward_pass_and_optimizer_update(tmp_path):
    cfg = _tiny_config(256)
    tokenizer = GPT2Tokenizer()
    convs = _sample_conversations()
    train_ds = SFTConversationDataset(convs, tokenizer=tokenizer, max_length=256)
    val_ds = SFTConversationDataset(convs[:2], tokenizer=tokenizer, max_length=256)

    train_loader = build_sft_dataloader(train_ds, batch_size=2, context_length=256, shuffle=True, pin_memory=False)
    val_loader = build_sft_dataloader(val_ds, batch_size=2, context_length=256, shuffle=False, pin_memory=False)

    model = GPTModel(cfg)
    before_params = {k: v.detach().clone() for k, v in model.named_parameters()}
    optimizer = build_sft_optimizer(model, lr=1e-3, weight_decay=0.01)
    scheduler = build_cosine_scheduler(optimizer, total_steps=4, warmup_steps=1)

    metrics_path = tmp_path / "sft_metrics.csv"
    ckpt_path = tmp_path / "sft_latest.pt"
    best_path = tmp_path / "sft_best.pt"

    result = train_sft(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=optimizer,
        device=torch.device("cpu"),
        num_epochs=2,
        eval_freq=1,
        eval_iter=2,
        checkpoint_path=ckpt_path,
        best_checkpoint_path=best_path,
        metrics_path=metrics_path,
        config=cfg,
        max_steps=1,
        scheduler=scheduler,
        gradient_accumulation_steps=1,
        grad_clip=1.0,
        periodic_checkpoint_steps=1,
        use_amp=False,
    )

    assert result["global_step"] == 1
    assert len(result["train_losses"]) == 1
    assert len(result["val_losses"]) == 1
    assert torch.isfinite(torch.tensor(result["train_losses"][0]))
    assert torch.isfinite(torch.tensor(result["val_losses"][0]))
    assert result["assistant_tokens_seen"][0] > 0

    changed = any(
        not torch.equal(before_params[name], param.detach())
        for name, param in model.named_parameters()
    )
    assert changed
    assert ckpt_path.exists()
    assert best_path.exists()
    assert metrics_path.exists()
    with metrics_path.open("r", encoding="utf-8") as f:
        rows = list(csv.reader(f))
    assert len(rows) == 2
    assert rows[0][0] == "step"


def test_init_from_pretrained_and_resume_sft_checkpoint(tmp_path):
    cfg = _tiny_config(256)
    tokenizer = GPT2Tokenizer()
    convs = _sample_conversations()
    train_ds = SFTConversationDataset(convs, tokenizer=tokenizer, max_length=256)
    val_ds = SFTConversationDataset(convs[:2], tokenizer=tokenizer, max_length=256)

    # Create a synthetic "1M pretrained" checkpoint with distinct weights and step=1_000_000.
    pretrained_model = GPTModel(cfg)
    with torch.no_grad():
        pretrained_model.tok_emb.weight.fill_(0.125)
    pretrained_opt = build_sft_optimizer(pretrained_model, lr=1e-6)
    pretrained_param = pretrained_model.tok_emb.weight
    pretrained_opt.state[pretrained_param] = {
        "step": torch.tensor(17.0),
        "exp_avg": torch.zeros_like(pretrained_param),
        "exp_avg_sq": torch.zeros_like(pretrained_param),
    }
    pretrained_sched = build_cosine_scheduler(
        pretrained_opt,
        total_steps=100,
    )
    pretrained_sched.last_epoch = 17

    class PretrainedScaler:
        def state_dict(self):
            return {"scale": 8192.0}

    pretrained_path = tmp_path / "gpt2_wikitext_1M_synth.pt"
    save_checkpoint(
        model=pretrained_model,
        optimizer=pretrained_opt,
        scaler=PretrainedScaler(),
        scheduler=pretrained_sched,
        epoch=50,
        global_step=1_000_000,
        train_loss=2.4,
        val_loss=2.5,
        config=cfg,
        path=pretrained_path,
    )

    # Phase 1: initialize SFT from pretrained weights, train 1 step, save checkpoint.
    sft_model = GPTModel(cfg)
    sft_opt = build_sft_optimizer(sft_model, lr=5e-4)
    sft_sched = build_cosine_scheduler(sft_opt, total_steps=4, warmup_steps=1)
    sft_ckpt = tmp_path / "sft_ckpt.pt"
    best_ckpt = tmp_path / "sft_best.pt"

    train_loader = build_sft_dataloader(train_ds, batch_size=1, context_length=256, shuffle=True, seed=11, pin_memory=False)
    val_loader = build_sft_dataloader(val_ds, batch_size=1, context_length=256, shuffle=False, pin_memory=False)

    res1 = train_sft(
        model=sft_model,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=sft_opt,
        device=torch.device("cpu"),
        num_epochs=3,
        eval_freq=1,
        eval_iter=2,
        checkpoint_path=sft_ckpt,
        best_checkpoint_path=best_ckpt,
        config=cfg,
        max_steps=1,
        init_from_checkpoint=pretrained_path,
        scheduler=sft_sched,
        grad_clip=1.0,
        periodic_checkpoint_steps=1,
        use_amp=False,
    )
    assert res1["global_step"] == 1
    assert sft_ckpt.exists()
    saved_meta = torch.load(sft_ckpt, map_location="cpu", weights_only=False)
    assert saved_meta["global_step"] == 1
    assert saved_meta["extra_state"]["pipeline"] == "bilingual_sft"
    assert saved_meta["extra_state"]["assistant_tokens_seen"] > 0
    assert max(
        int(state["step"].item())
        for state in saved_meta["optimizer_state_dict"]["state"].values()
    ) == 1
    assert saved_meta["scheduler_state_dict"]["last_epoch"] == 1
    assert saved_meta["scaler_state_dict"] == {}

    # Phase 2: resume into fresh model/optimizer/scheduler up to step 2.
    resumed_model = GPTModel(cfg)
    resumed_opt = build_sft_optimizer(resumed_model, lr=5e-4)
    resumed_sched = build_cosine_scheduler(resumed_opt, total_steps=4, warmup_steps=1)
    resumed_loader = build_sft_dataloader(train_ds, batch_size=1, context_length=256, shuffle=True, seed=11, pin_memory=False)

    res2 = train_sft(
        model=resumed_model,
        train_loader=resumed_loader,
        val_loader=val_loader,
        optimizer=resumed_opt,
        device=torch.device("cpu"),
        num_epochs=3,
        eval_freq=1,
        eval_iter=2,
        checkpoint_path=sft_ckpt,
        best_checkpoint_path=best_ckpt,
        config=cfg,
        max_steps=2,
        resume_from_checkpoint=sft_ckpt,
        scheduler=resumed_sched,
        grad_clip=1.0,
        periodic_checkpoint_steps=1,
        use_amp=False,
    )
    assert res2["global_step"] == 2
    assert res2["tokens_seen"][-1] > res1["tokens_seen"][-1]
    assert res2["assistant_tokens_seen"][-1] > res1["assistant_tokens_seen"][-1]

    val_loss, val_tokens = evaluate_sft_model(resumed_model, val_loader, "cpu", eval_iter=2)
    assert torch.isfinite(torch.tensor(val_loss)) and val_tokens > 0


def test_resume_rejects_optimizer_step_mismatch_before_restoring_state(tmp_path):
    config = _tiny_config(64)
    train_loader = _accounting_train_loader(batch_size=1)
    training_config = {
        "gradient_accumulation_steps": 1,
        "train_batches_per_epoch": len(train_loader),
        "train_batch_size": 1,
        "dataloader_seed": None,
    }
    checkpoint_path = tmp_path / "inconsistent.pt"
    _save_inconsistent_sft_checkpoint(
        checkpoint_path,
        config,
        training_config,
    )

    model = GPTModel(config)
    original_model_state = {
        key: value.clone() for key, value in model.state_dict().items()
    }
    optimizer = build_sft_optimizer(model)
    scheduler = build_cosine_scheduler(
        optimizer,
        total_steps=2,
        warmup_steps=0,
        min_lr_ratio=0.1,
    )

    with pytest.raises(ValueError, match="optimizer parameter step counters"):
        train_sft(
            model=model,
            train_loader=train_loader,
            val_loader=None,
            optimizer=optimizer,
            device=torch.device("cpu"),
            num_epochs=1,
            max_steps=2,
            config=config,
            resume_from_checkpoint=checkpoint_path,
            scheduler=scheduler,
            use_amp=False,
        )

    for key, value in model.state_dict().items():
        assert torch.equal(value, original_model_state[key])


def test_resume_refuses_legacy_checkpoint_without_sft_state_metadata(tmp_path):
    config = _tiny_config(64)
    train_loader = _accounting_train_loader(batch_size=1)
    training_config = {
        "gradient_accumulation_steps": 1,
        "train_batches_per_epoch": len(train_loader),
        "train_batch_size": 1,
        "dataloader_seed": None,
    }
    checkpoint_path = tmp_path / "legacy_sft.pt"
    _save_inconsistent_sft_checkpoint(
        checkpoint_path,
        config,
        training_config,
        optimizer_step=1,
    )
    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=False,
    )
    checkpoint["extra_state"] = {
        "pipeline": "bilingual_sft",
        "assistant_tokens_seen": 12,
    }
    torch.save(checkpoint, checkpoint_path)

    model = GPTModel(config)
    original_model_state = {
        key: value.clone() for key, value in model.state_dict().items()
    }
    optimizer = build_sft_optimizer(model)
    scheduler = build_cosine_scheduler(
        optimizer,
        total_steps=2,
        warmup_steps=0,
        min_lr_ratio=0.1,
    )

    with pytest.raises(ValueError, match="successful optimizer-update metadata"):
        train_sft(
            model=model,
            train_loader=train_loader,
            val_loader=None,
            optimizer=optimizer,
            device=torch.device("cpu"),
            num_epochs=1,
            max_steps=2,
            config=config,
            resume_from_checkpoint=checkpoint_path,
            scheduler=scheduler,
            use_amp=False,
        )

    for key, value in model.state_dict().items():
        assert torch.equal(value, original_model_state[key])


def test_load_sft_jsonl_and_cli_smoke(tmp_path, monkeypatch):
    train_jsonl = tmp_path / "train.jsonl"
    val_jsonl = tmp_path / "val.jsonl"
    convs = _sample_conversations()
    train_jsonl.write_text(
        "\n".join(json.dumps(c, ensure_ascii=False) for c in convs) + "\n",
        encoding="utf-8",
    )
    val_jsonl.write_text(
        "\n".join(json.dumps(c, ensure_ascii=False) for c in convs[:2]) + "\n",
        encoding="utf-8",
    )

    loaded = load_sft_jsonl(train_jsonl)
    assert len(loaded) == 3

    # Smoke test scripts/train_sft.py with synthetic tiny config via monkeypatch
    scripts_dir = Path(__file__).resolve().parents[2] / "scripts"
    if str(scripts_dir) not in sys.path:
        sys.path.insert(0, str(scripts_dir))
    import train_sft as train_sft_cli

    tiny_cfg = _tiny_config(1024)
    pretrained = GPTModel(tiny_cfg)
    init_ckpt = tmp_path / "init.pt"
    save_checkpoint(model=pretrained, optimizer=None, global_step=1_000_000, config=tiny_cfg, path=init_ckpt)

    monkeypatch.setattr(train_sft_cli, "GPT_CONFIG_124M", tiny_cfg)
    out_ckpt = tmp_path / "out_sft.pt"
    best_ckpt = tmp_path / "best_sft.pt"
    metrics_csv = tmp_path / "metrics.csv"

    res = train_sft_cli.main(
        [
            "--train-path", str(train_jsonl),
            "--val-path", str(val_jsonl),
            "--init-checkpoint", str(init_ckpt),
            "--checkpoint-path", str(out_ckpt),
            "--best-checkpoint-path", str(best_ckpt),
            "--metrics-path", str(metrics_csv),
            "--context-length", "256",
            "--batch-size", "2",
            "--grad-accum-steps", "1",
            "--num-epochs", "1",
            "--max-steps", "1",
            "--eval-freq", "1",
            "--eval-iter", "1",
            "--warmup-steps", "0",
            "--num-workers", "0",
            "--no-amp",
        ]
    )
    assert res["global_step"] == 1
    assert out_ckpt.exists()
    assert metrics_csv.exists()


def test_auto_resume_refuses_incompatible_checkpoint_without_fallback(
    tmp_path,
    monkeypatch,
):
    train_jsonl = tmp_path / "train.jsonl"
    val_jsonl = tmp_path / "val.jsonl"
    conversations = _sample_conversations()
    train_jsonl.write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in conversations) + "\n",
        encoding="utf-8",
    )
    val_jsonl.write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in conversations[:2]) + "\n",
        encoding="utf-8",
    )

    scripts_dir = Path(__file__).resolve().parents[2] / "scripts"
    if str(scripts_dir) not in sys.path:
        sys.path.insert(0, str(scripts_dir))
    import train_sft as train_sft_cli

    tiny_config = _tiny_config(1024)
    monkeypatch.setattr(train_sft_cli, "GPT_CONFIG_124M", tiny_config)
    tokenizer = GPT2Tokenizer()
    eot_id = tokenizer.encode(
        "<|endoftext|>",
        allowed_special={"<|endoftext|>"},
    )[0]
    train_dataset = SFTConversationDataset(
        conversations,
        tokenizer=tokenizer,
        max_length=256,
    )
    train_loader = build_sft_dataloader(
        train_dataset,
        batch_size=2,
        pad_id=eot_id,
        context_length=256,
        shuffle=True,
        drop_last=False,
        num_workers=0,
        seed=42,
        pin_memory=False,
    )
    training_config = {
        "gradient_accumulation_steps": 1,
        "train_batches_per_epoch": len(train_loader),
        "train_batch_size": 2,
        "dataloader_seed": 42,
    }
    checkpoint_path = tmp_path / "incompatible_auto_resume.pt"
    _save_inconsistent_sft_checkpoint(
        checkpoint_path,
        tiny_config,
        training_config,
    )
    original_checkpoint = checkpoint_path.read_bytes()

    with pytest.raises(ValueError, match="optimizer parameter step counters"):
        train_sft_cli.main(
            [
                "--train-path", str(train_jsonl),
                "--val-path", str(val_jsonl),
                "--init-checkpoint", str(tmp_path / "missing_pretrained.pt"),
                "--checkpoint-path", str(checkpoint_path),
                "--best-checkpoint-path", str(tmp_path / "best.pt"),
                "--metrics-path", str(tmp_path / "metrics.csv"),
                "--context-length", "256",
                "--batch-size", "2",
                "--grad-accum-steps", "1",
                "--num-epochs", "1",
                "--max-steps", "2",
                "--warmup-steps", "0",
                "--num-workers", "0",
                "--no-amp",
                "--auto-resume",
            ]
        )

    assert checkpoint_path.read_bytes() == original_checkpoint
    assert not (tmp_path / "best.pt").exists()
    assert not (tmp_path / "metrics.csv").exists()


def test_missing_pretrained_checkpoint_error_explains_how_to_supply_one(
    tmp_path,
    monkeypatch,
):
    train_jsonl = tmp_path / "train.jsonl"
    val_jsonl = tmp_path / "val.jsonl"
    conversations = _sample_conversations()
    train_jsonl.write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in conversations) + "\n",
        encoding="utf-8",
    )
    val_jsonl.write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in conversations[:2]) + "\n",
        encoding="utf-8",
    )

    scripts_dir = Path(__file__).resolve().parents[2] / "scripts"
    if str(scripts_dir) not in sys.path:
        sys.path.insert(0, str(scripts_dir))
    import train_sft as train_sft_cli

    monkeypatch.setattr(train_sft_cli, "GPT_CONFIG_124M", _tiny_config(256))
    missing_checkpoint = tmp_path / "missing_pretrained.pt"

    with pytest.raises(FileNotFoundError) as error:
        train_sft_cli.main(
            [
                "--train-path", str(train_jsonl),
                "--val-path", str(val_jsonl),
                "--init-checkpoint", str(missing_checkpoint),
                "--checkpoint-path", str(tmp_path / "out.pt"),
                "--best-checkpoint-path", str(tmp_path / "best.pt"),
                "--metrics-path", str(tmp_path / "metrics.csv"),
                "--context-length", "256",
                "--batch-size", "1",
                "--num-workers", "0",
                "--no-amp",
            ]
        )

    message = str(error.value)
    assert str(missing_checkpoint.resolve()) in message
    assert "--init-checkpoint PATH" in message
    assert "No SFT checkpoint is substituted" in message


def _accounting_train_loader(batch_size=1):
    tokenizer = GPT2Tokenizer()
    conversations = [
        {
            "messages": [
                {"role": "user", "content": f"Question {index}?"},
                {"role": "assistant", "content": f"Answer {index}."},
            ]
        }
        for index in range(3)
    ]
    dataset = SFTConversationDataset(
        conversations,
        tokenizer=tokenizer,
        max_length=64,
    )
    return build_sft_dataloader(
        dataset,
        batch_size=batch_size,
        context_length=64,
        shuffle=False,
        pin_memory=False,
    )


def test_final_partial_accumulation_window_steps_scheduler_once():
    config = _tiny_config(64)
    model = GPTModel(config)
    optimizer = build_sft_optimizer(model, lr=1e-3)
    scheduler = build_cosine_scheduler(optimizer, total_steps=2)

    result = train_sft(
        model=model,
        train_loader=_accounting_train_loader(),
        val_loader=None,
        optimizer=optimizer,
        device=torch.device("cpu"),
        num_epochs=1,
        eval_freq=0,
        scheduler=scheduler,
        gradient_accumulation_steps=2,
        use_amp=False,
    )

    assert result["batches_seen"] == 3
    assert result["optimizer_windows"] == 2
    assert result["global_step"] == 2
    assert scheduler.last_epoch == 2


def test_amp_skips_do_not_advance_optimizer_step_or_scheduler(monkeypatch):
    class SkipFirstScaler:
        def __init__(self, *args, **kwargs):
            self.scale_value = 2.0
            self.step_calls = 0

        def scale(self, loss):
            return loss

        def unscale_(self, optimizer):
            return None

        def step(self, optimizer):
            if self.step_calls > 0:
                optimizer.step()
            self.step_calls += 1

        def update(self):
            if self.step_calls == 1:
                self.scale_value = 1.0

        def get_scale(self):
            return self.scale_value

        def state_dict(self):
            return {"scale": self.scale_value}

    monkeypatch.setattr(
        sft_trainer_module.torch.amp,
        "GradScaler",
        SkipFirstScaler,
    )
    config = _tiny_config(64)
    model = GPTModel(config)
    optimizer = build_sft_optimizer(model, lr=1e-3)
    scheduler = build_cosine_scheduler(optimizer, total_steps=2)

    result = train_sft(
        model=model,
        train_loader=_accounting_train_loader(),
        val_loader=None,
        optimizer=optimizer,
        device=torch.device("cpu"),
        num_epochs=1,
        max_steps=1,
        eval_freq=0,
        scheduler=scheduler,
        use_amp=False,
    )

    assert result["global_step"] == 1
    assert result["optimizer_windows"] == 2
    assert result["skipped_amp_updates"] == 1
    assert scheduler.last_epoch == 1
    assert all(parameter.grad is None for parameter in model.parameters())


def test_validation_loss_is_weighted_by_supervised_tokens(monkeypatch):
    model = nn.Linear(1, 1)
    batches = [
        {"loss": torch.tensor(1.0), "tokens": 1},
        {"loss": torch.tensor(3.0), "tokens": 3},
    ]

    def fake_batch_loss(batch, _model, _device):
        return batch["loss"], batch["tokens"]

    monkeypatch.setattr(
        sft_trainer_module,
        "calc_sft_loss_batch",
        fake_batch_loss,
    )
    loss, supervised_tokens = evaluate_sft_model(
        model,
        batches,
        "cpu",
    )

    assert loss == 2.5
    assert supervised_tokens == 4
    assert model.training


def test_sft_generation_uses_shared_prompt_and_restores_training_mode(monkeypatch):
    config = _tiny_config(256)
    model = GPTModel(config)
    tokenizer = GPT2Tokenizer()
    messages = [
        {"role": "system", "content": "नेपालीमा जवाफ दिनुहोस्।"},
        {"role": "user", "content": "नेपालको राजधानी कहाँ हो?"},
    ]
    eos_id = tokenizer.encode(
        "<|endoftext|>",
        allowed_special={"<|endoftext|>"},
    )[0]
    answer_id = tokenizer.encode("Hello")[0]
    captured = {}

    def fake_generate(
        model,
        idx,
        max_new_tokens,
        context_size,
        temperature,
        top_k,
        eos_id,
    ):
        captured["prompt_ids"] = idx[0].tolist()
        captured["max_new_tokens"] = max_new_tokens
        captured["context_size"] = context_size
        captured["eos_id"] = eos_id
        trailing_id = tokenizer.encode(" ignored")[0]
        return torch.cat(
            (idx, idx.new_tensor([[answer_id, eos_id, trailing_id]])),
            dim=1,
        )

    monkeypatch.setattr(sft_trainer_module, "generate", fake_generate)

    answer = generate_sft_response(
        model=model,
        tokenizer=tokenizer,
        messages=messages,
        device=torch.device("cpu"),
        max_new_tokens=100,
    )

    assert answer == "Hello"
    assert captured["prompt_ids"] == tokenizer.encode(format_chat_prompt(messages))
    assert captured["context_size"] == 256
    assert captured["max_new_tokens"] == min(
        100,
        256 - len(captured["prompt_ids"]),
    )
    assert captured["eos_id"] == eos_id
    assert model.training


def test_sft_generation_context_error_restores_training_mode():
    model = GPTModel(_tiny_config(4))
    model.train()

    with pytest.raises(ValueError, match="leaves no room"):
        generate_sft_response(
            model=model,
            tokenizer=GPT2Tokenizer(),
            messages=[{"role": "user", "content": "This prompt is too long."}],
            device=torch.device("cpu"),
        )

    assert model.training
