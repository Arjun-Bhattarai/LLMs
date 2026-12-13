from scripts.compare_checkpoints import (
    _markdown_summary,
    compare_measured_dimensions,
)


def _checkpoint_metrics(loss, nepali_loss, english_loss, repeated_words):
    return {
        "validation_loss": loss,
        "perplexity": 1.0,
        "supervised_tokens": 12,
        "per_language_assistant_only": {
            "nepali_devanagari": {"loss": nepali_loss},
            "english": {"loss": english_loss},
        },
        "generation_summary": {
            "prompt_echo_count": 1,
            "mean_repeated_word_fraction": repeated_words,
            "mean_repeated_phrase_fraction": 0.1,
            "empty_responses": 0,
            "premature_eos_candidates": 1,
            "utf8_complete": 1,
            "max_new_tokens_stopped": 1,
            "eos_stopped": 0,
            "response_length_words": {
                "mean": 5.0,
                "minimum": 3,
                "maximum": 7,
            },
            "prompts_evaluated": 1,
        },
        "runtime_seconds": 2.5,
    }


def test_measured_dimension_comparison_uses_metric_direction_and_ignores_missing():
    checkpoints = {
        "pretrained": _checkpoint_metrics(2.0, None, 1.5, 0.4),
        "sft_10k": _checkpoint_metrics(1.5, 1.2, 1.0, 0.2),
        "sft_100k": _checkpoint_metrics(1.7, 1.3, None, 0.2),
    }

    comparison = compare_measured_dimensions(checkpoints)

    assert comparison["overall_validation_loss"]["best_checkpoint_candidates"] == [
        "sft_10k"
    ]
    assert comparison["nepali_devanagari_validation_loss"][
        "best_checkpoint_candidates"
    ] == ["sft_10k"]
    assert comparison["english_validation_loss"]["best_checkpoint_candidates"] == [
        "sft_10k"
    ]
    assert comparison["repeated_word_fraction"]["best_checkpoint_candidates"] == [
        "sft_10k",
        "sft_100k",
    ]
    assert comparison["eos_stops"]["ranking"].startswith("not ranked")
    assert comparison["response_length_words"]["pretrained"]["mean"] == 5.0


def test_markdown_report_includes_metrics_interpretation_and_representative_output():
    checkpoints = {"pretrained": _checkpoint_metrics(2.0, None, 1.5, 0.4)}
    response = {
        "prompt_id": "system_instruction_nepali",
        "language": "nepali",
        "category": "system_instruction",
        "stopping_reason": "eos",
        "utf8_complete": True,
        "response": "पहिलो बुँदा। दोस्रो बुँदा।",
    }
    metrics = {
        "evaluation_status": {
            "is_full_validation": True,
            "scope": "full",
            "sequences_evaluated": 4,
            "sequences_total": 4,
            "batches_evaluated": 4,
            "batches_total": 4,
            "validation_subset_sha256": "abc",
            "same_validation_subset_for_all_checkpoints": True,
        },
        "validation": {"supervised_tokens": 12},
        "checkpoints": checkpoints,
        "dimension_comparison": compare_measured_dimensions(checkpoints),
        "generation_examples": {},
        "checkpoint_identities": {
            "pretrained": {
                "path": "checkpoint.pt",
                "sha256": "abc",
                "size_bytes": 1,
                "global_step": None,
            }
        },
    }

    report = _markdown_summary(metrics, {"pretrained": [response]})

    assert "# Stage C — Full validation evaluation" in report
    assert "Premature-EOS candidates" in report
    assert "Repeat phrases" in report
    assert "system_instruction_nepali" in report
    assert "पहिलो बुँदा। दोस्रो बुँदा।" in report
    assert "No claim of improved model quality" in report
