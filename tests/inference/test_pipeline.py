import json
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn as nn

scripts_dir = Path(__file__).resolve().parents[2] / "scripts"
if str(scripts_dir) not in sys.path:
    sys.path.insert(0, str(scripts_dir))

import inference
import scripts.compare_checkpoints as compare_checkpoints
from llm.gpt.config import GPT_CONFIG_124M
from llm.gpt.model import GPTModel
from llm.inference.gpt2_pipeline import GPT2Pipeline
from llm.inference.pipeline import GPTPipeline
from llm.training.checkpoint import save_checkpoint
from llm.training.sft_trainer import format_chat_prompt


def _tiny_config():
    config = dict(GPT_CONFIG_124M)
    config.update(
        context_length=32,
        emb_dim=32,
        n_heads=4,
        n_layers=1,
        drop_rate=0.0,
    )
    return config


def test_make_prompt_uses_sft_serialization():
    history = [("नमस्ते", "Hello!")]
    current_message = "How do you say water in नेपाली?"

    prompt = inference.make_prompt(history, current_message)

    assert prompt == format_chat_prompt(
        [
            {"role": "user", "content": "नमस्ते"},
            {"role": "assistant", "content": "Hello!"},
            {"role": "user", "content": current_message},
        ]
    )


def test_make_prompt_serializes_optional_system_instructions_exactly():
    history = [("नमस्ते", "Hello!")]
    current_message = "नेपालमा public transport कसरी सुधार्न सकिन्छ?"
    system_prompt = "नेपाली र English स्वाभाविक रूपमा प्रयोग गर्नुहोस्।"

    prompt = inference.make_prompt(
        history,
        current_message,
        system_prompt=system_prompt,
    )

    assert prompt == format_chat_prompt(
        [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": "नमस्ते"},
            {"role": "assistant", "content": "Hello!"},
            {"role": "user", "content": current_message},
        ]
    )
    assert inference.make_prompt([], current_message) == format_chat_prompt(
        [{"role": "user", "content": current_message}]
    )


def test_extract_assistant_response_excludes_prompt_and_following_turns():
    prompt = "system: Reply in English.\nuser: What is 2 + 2?\nassistant: "

    assert inference.extract_assistant_response(
        prompt + "The answer is 4.\nuser: another turn",
        prompt,
    ) == "The answer is 4."
    try:
        inference.extract_assistant_response("not the prompt", prompt)
    except RuntimeError as error:
        assert "did not begin" in str(error)
    else:
        raise AssertionError("prompt mismatch should be reported")


def test_pipeline_uses_checkpoint_config_and_stops_at_eos(tmp_path):
    config = _tiny_config()
    checkpoint_path = tmp_path / "tiny_sft.pt"
    model = GPTModel(config)
    save_checkpoint(
        model=model,
        optimizer=None,
        config=config,
        path=checkpoint_path,
    )

    pipeline = GPT2Pipeline(
        checkpoint_path=str(checkpoint_path),
        device=torch.device("cpu"),
    )

    assert pipeline.config == config
    assert pipeline.context_length == config["context_length"]
    assert pipeline.eos_token_id == 50256

    class AlwaysEosModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.pos_emb = nn.Embedding(config["context_length"], 4)
            self.tok_emb = nn.Embedding(config["vocab_size"], 4)

        def forward(self, token_ids):
            batch, sequence = token_ids.shape
            logits = torch.zeros(batch, sequence, config["vocab_size"])
            logits[:, :, pipeline.eos_token_id] = 100
            return logits

    pipeline.model = AlwaysEosModel()
    output = pipeline.generate(
        "नमस्ते",
        max_new_tokens=8,
        temperature=0.0,
        top_k=None,
    )
    assert output == "नमस्ते"
    assert pipeline.generate_response(
        "नमस्ते",
        max_new_tokens=8,
        temperature=0.0,
        top_k=None,
    ) == ""
    assert pipeline.last_generation_utf8_complete is True


def test_legacy_pipeline_uses_tokenizer_eos_and_decodes_complete_text():
    config = _tiny_config()
    pipeline = GPTPipeline(config=config, device=torch.device("cpu"))

    class AlwaysEosModel(nn.Module):
        def forward(self, token_ids):
            batch, sequence = token_ids.shape
            logits = torch.zeros(batch, sequence, config["vocab_size"])
            logits[:, :, pipeline.eos_token_id] = 100
            return logits

    pipeline.model = AlwaysEosModel()

    assert pipeline.generate("Hello", max_new_tokens=5, temperature=0.0) == "Hello"
    assert pipeline.last_generation_utf8_complete is True


def test_inference_cli_exposes_sampling_options():
    args = inference.parse_args(
        [
            "--checkpoint-path",
            "model.pt",
            "--temperature",
            "0.8",
            "--top-k",
            "40",
            "--system-prompt",
            "नेपालीमा उत्तर दिनुहोस्।",
        ]
    )

    assert args.checkpoint_path == Path("model.pt")
    assert args.temperature == 0.8
    assert args.top_k == 40
    assert args.system_prompt == "नेपालीमा उत्तर दिनुहोस्।"


def test_comparison_defaults_to_three_checkpoints_and_full_validation():
    args, selected = compare_checkpoints.parse_args([])

    assert args.eval_batches == 0
    assert [label for label, _ in selected] == ["pretrained", "sft_10k", "sft_500k"]
    assert all(path.is_absolute() is False for _, path in selected)


def test_fixed_prompt_set_uses_sft_serialization_and_separate_criteria():
    prompt_set = compare_checkpoints.load_prompt_set(compare_checkpoints.PROMPTS_PATH)
    cases = {case["id"]: case for case in prompt_set["prompts"]}

    assert len(cases) >= 17
    assert compare_checkpoints.make_evaluation_prompt(cases["nepali_factual"]) == format_chat_prompt(
        [
            {"role": "system", "content": "नेपाली भाषामा छोटो र स्पष्ट उत्तर दिनुहोस्।"},
            {"role": "user", "content": "नेपालको राजधानी कहाँ हो?"},
        ]
    )
    assert "evaluation_criteria" in cases["nepali_factual"]


def test_evaluation_scope_distinguishes_full_and_partial_subsets():
    ids = ["a", "b", "c", "d"]
    full = compare_checkpoints.get_evaluation_status(4, 0, 1, 4, ids)
    partial = compare_checkpoints.get_evaluation_status(4, 2, 1, 4, ids)

    assert full["scope"] == "full"
    assert full["is_full_validation"] is True
    assert partial["scope"] == "partial"
    assert partial["is_full_validation"] is False
    assert full["validation_subset_sha256"] != partial["validation_subset_sha256"]


def test_generation_is_deterministic_for_fixed_seed_and_echo_is_measured(monkeypatch):
    tokenizer = compare_checkpoints.GPT2Tokenizer()
    token_a = tokenizer.encode("a")[0]
    token_b = tokenizer.encode("b")[0]

    class FixedLogitsModel(nn.Module):
        def forward(self, token_ids, attention_mask=None):
            batch, sequence = token_ids.shape
            logits = torch.zeros(batch, sequence, tokenizer.vocab_size)
            logits[:, :, token_a] = 1.0
            logits[:, :, token_b] = 1.0
            return logits

    monkeypatch.setattr(compare_checkpoints, "DEVICE", torch.device("cpu"))
    case = {
        "id": "determinism",
        "language": "english",
        "category": "smoke",
        "system_prompt": None,
        "messages": [{"role": "user", "content": "Please describe this briefly."}],
    }
    args = SimpleNamespace(
        seed=7,
        max_new_tokens=5,
        temperature=0.8,
        top_k=2,
    )
    model = FixedLogitsModel()
    config = {"context_length": 64}

    first = compare_checkpoints.generate_sample(model, tokenizer, config, case, args)
    second = compare_checkpoints.generate_sample(model, tokenizer, config, case, args)

    assert first["response"] == second["response"]
    assert first["generated_token_count"] == second["generated_token_count"]
    assert compare_checkpoints._prompt_echo(
        "Please describe this briefly.",
        "Please describe this briefly.",
    )


def test_comparison_writes_three_checkpoint_partial_reports_without_overwriting(
    tmp_path,
    monkeypatch,
):
    config = _tiny_config()
    config["context_length"] = 128
    checkpoint_paths = [
        tmp_path / "pretrained.pt",
        tmp_path / "sft_10k.pt",
        tmp_path / "sft_100k.pt",
    ]
    original_hashes = {}
    for path in checkpoint_paths:
        save_checkpoint(
            model=GPTModel(config),
            optimizer=None,
            config=config,
            path=path,
        )
        original_hashes[path] = compare_checkpoints.sha256_file(path)

    validation_path = tmp_path / "validation.jsonl"
    validation_path.write_text(
        "".join(
            json.dumps(record, ensure_ascii=False) + "\n"
            for record in [
                {
                    "messages": [
                        {"role": "user", "content": "Hello?"},
                        {"role": "assistant", "content": "Hello."},
                    ]
                },
                {
                    "messages": [
                        {"role": "user", "content": "नमस्ते?"},
                        {"role": "assistant", "content": "नमस्ते।"},
                    ]
                },
            ]
        ),
        encoding="utf-8",
    )
    prompt_path = tmp_path / "prompts.json"
    prompt_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "seed": 42,
                "prompts": [
                    {
                        "id": "smoke",
                        "language": "english",
                        "category": "greeting",
                        "system_prompt": None,
                        "messages": [{"role": "user", "content": "Hello?"}],
                        "evaluation_criteria": ["Responds to the greeting."],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    results_dir = tmp_path / "comparison"
    monkeypatch.setattr(compare_checkpoints, "DEVICE", torch.device("cpu"))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "compare_checkpoints.py",
            "--checkpoints",
            *(str(path) for path in checkpoint_paths),
            "--validation-path",
            str(validation_path),
            "--prompts-path",
            str(prompt_path),
            "--results-dir",
            str(results_dir),
            "--eval-batches",
            "1",
            "--eval-batch-size",
            "1",
            "--max-new-tokens",
            "1",
            "--temperature",
            "0",
            "--top-k",
            "0",
        ],
    )

    compare_checkpoints.main()

    metrics = json.loads((results_dir / "metrics.json").read_text(encoding="utf-8"))
    generations = json.loads(
        (results_dir / "generations.json").read_text(encoding="utf-8")
    )
    assert set(metrics["checkpoints"]) == {"pretrained", "sft_10k", "sft_500k"}
    assert metrics["evaluation_status"]["scope"] == "partial"
    assert metrics["evaluation_status"]["same_validation_subset_for_all_checkpoints"] is True
    assert len({item["supervised_tokens"] for item in metrics["checkpoints"].values()}) == 1
    assert set(metrics["checkpoint_identities"]) == {"pretrained", "sft_10k", "sft_500k"}
    assert generations["evaluation_status"]["scope"] == "partial"
    assert len(generations["responses"]["pretrained"]) == 1
    assert "evaluation_criteria" not in generations["responses"]["pretrained"][0]
    assert (results_dir / "evaluation_config.json").is_file()
    assert (results_dir / "summary.md").is_file()
    assert (results_dir / "metrics.png").is_file()
    assert all(compare_checkpoints.sha256_file(path) == digest for path, digest in original_hashes.items())

    try:
        compare_checkpoints.main()
    except FileExistsError as error:
        assert "Refusing to overwrite" in str(error)
    else:
        raise AssertionError("existing evaluation output should not be overwritten")


def test_compare_checkpoints_supports_arbitrary_names_and_counts(tmp_path, monkeypatch):
    config = _tiny_config()
    names = ["baseline", "sft_10k", "sft_100k", "pilot_candidate"]
    paths = {}
    for name in names:
        path = tmp_path / f"{name}.pt"
        save_checkpoint(
            model=GPTModel(config),
            optimizer=None,
            config=config,
            path=path,
        )
        paths[name] = path

    validation_path = tmp_path / "validation.jsonl"
    validation_path.write_text(
        json.dumps(
            {
                "messages": [
                    {"role": "user", "content": "Hello?"},
                    {"role": "assistant", "content": "Hello."},
                ]
            }
        )
        + "\n",
        encoding="utf-8",
    )
    prompt_path = tmp_path / "prompts.json"
    prompt_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "seed": 42,
                "prompts": [
                    {
                        "id": "smoke",
                        "language": "english",
                        "category": "greeting",
                        "system_prompt": None,
                        "messages": [{"role": "user", "content": "Hello?"}],
                        "evaluation_criteria": ["Responds to the greeting."],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    results_dir = tmp_path / "four_way"
    monkeypatch.setattr(compare_checkpoints, "DEVICE", torch.device("cpu"))
    argv = [
        "--validation-path",
        str(validation_path),
        "--prompts-path",
        str(prompt_path),
        "--results-dir",
        str(results_dir),
        "--eval-batches",
        "1",
        "--eval-batch-size",
        "1",
        "--max-new-tokens",
        "1",
        "--temperature",
        "0",
        "--top-k",
        "0",
    ]
    for name in names:
        argv.extend(["--checkpoint", f"{name}={paths[name]}"])

    metrics = compare_checkpoints.main(argv)

    assert list(metrics["checkpoints"]) == names
    assert list(metrics["checkpoint_identities"]) == names
    assert len({item["supervised_tokens"] for item in metrics["checkpoints"].values()}) == 1
    assert (results_dir / "summary.md").is_file()

    _, auto_labeled = compare_checkpoints.parse_args(
        ["--checkpoints", *(str(paths[name]) for name in names)]
    )
    assert [label for label, _ in auto_labeled] == names

    _, custom_labeled = compare_checkpoints.parse_args(
        [
            "--checkpoints",
            str(paths["baseline"]),
            str(paths["pilot_candidate"]),
            "--labels",
            "base",
            "cand",
        ]
    )
    assert [label for label, _ in custom_labeled] == ["base", "cand"]