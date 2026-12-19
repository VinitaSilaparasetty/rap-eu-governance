"""Model family detection, which picks the LoRA targets and pooling for the Gemma replication."""

import pytest

from src.config import ExperimentConfig, is_decoder_model


@pytest.mark.parametrize(
    ("model_name", "decoder"),
    [
        ("google/gemma-3-270m", True),
        ("meta-llama/Llama-3.2-1B", True),
        ("roberta-base", False),
    ],
)
def test_decoder_families_are_recognised(model_name: str, decoder: bool) -> None:
    assert is_decoder_model(model_name) is decoder


def test_gemma_uses_decoder_targets_and_last_token_pooling(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("RAP_BASE_MODEL", "google/gemma-3-270m")
    cfg = ExperimentConfig()
    assert cfg.base_model == "google/gemma-3-270m"
    assert cfg.lora_target_modules == ["q_proj", "v_proj"]
    assert cfg.pooling == "last"


def test_default_model_is_roberta_with_cls_pooling(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("RAP_BASE_MODEL", raising=False)
    cfg = ExperimentConfig()
    assert cfg.base_model == "roberta-base"
    assert cfg.lora_target_modules == ["query", "value"]
    assert cfg.pooling == "cls"
