"""
Unit tests for RAG pipeline components.
"""
import json
import yaml
import pytest


def test_prompts_config_loads():
    """Verify prompt config is valid YAML with required keys."""
    with open("configs/prompts.yaml", "r") as f:
        config = yaml.safe_load(f)

    assert "version" in config
    assert "rag_system_prompt" in config
    assert "template" in config["rag_system_prompt"]
    assert "{context}" in config["rag_system_prompt"]["template"]
    assert "{question}" in config["rag_system_prompt"]["template"]


def test_golden_dataset_format():
    """Verify golden dataset has required structure."""
    with open("eval/golden_dataset.json", "r") as f:
        data = json.load(f)

    assert "examples" in data
    assert len(data["examples"]) > 0

    for example in data["examples"]:
        assert "id" in example
        assert "question" in example
        assert "expected_answer" in example
        assert "category" in example


def test_golden_dataset_has_out_of_scope():
    """Verify golden dataset includes out-of-scope examples for decline testing."""
    with open("eval/golden_dataset.json", "r") as f:
        data = json.load(f)

    categories = [ex["category"] for ex in data["examples"]]
    assert "out_of_scope" in categories, "Golden dataset must include out-of-scope examples"
