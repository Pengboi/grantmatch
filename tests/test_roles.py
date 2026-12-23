"""Tests for central role model configuration loading and validation."""

from pathlib import Path

import pytest

from grantmatch.roles import (
    DEFAULT_JUDGE_MODEL,
    DEFAULT_ROLE_MODEL,
    JUDGE_ROLE,
    ROLES,
    load_models,
)
from grantmatch.vertex import ConfigurationError


def test_roles_tuple_order_and_contents():
    assert ROLES == (
        "orchestrator",
        "discovery",
        "eligibility",
        "strategy",
        "critique",
        "report",
    )
    assert JUDGE_ROLE not in ROLES


def test_default_packaged_config():
    models = load_models()
    assert tuple(models) == (*ROLES, JUDGE_ROLE)
    for role in ROLES:
        assert models[role] == DEFAULT_ROLE_MODEL == "gemini-4-hydrogen"
    assert models[JUDGE_ROLE] == DEFAULT_JUDGE_MODEL == "gemini-3.5-flash"


def test_custom_toml_default_and_per_role_overrides(tmp_path: Path):
    cfg = tmp_path / "models.toml"
    cfg.write_text(
        'default = "gemini-test-override"\n'
        'critique = "gemini-4-hydrogen"\n'
        'report = "gemini-3.1-flash-lite"\n'
        'judge = "gemini-test-override"\n',
        encoding="utf-8",
    )
    models = load_models(path=cfg)
    assert models == {
        "orchestrator": "gemini-test-override",
        "discovery": "gemini-test-override",
        "eligibility": "gemini-test-override",
        "strategy": "gemini-test-override",
        "critique": "gemini-4-hydrogen",
        "report": "gemini-3.1-flash-lite",
        "judge": "gemini-test-override",
    }


def test_empty_toml_uses_defaults(tmp_path: Path):
    cfg = tmp_path / "empty.toml"
    cfg.write_text("", encoding="utf-8")
    assert load_models(path=cfg) == load_models()


def test_override_replaces_only_six_roles_never_judge(tmp_path: Path):
    cfg = tmp_path / "models.toml"
    cfg.write_text(
        'critique = "gemini-3.1-flash-lite"\njudge = "gemini-test-override"\n',
        encoding="utf-8",
    )
    models = load_models(path=cfg, override="gemini-3.5-flash")
    for role in ROLES:
        assert models[role] == "gemini-3.5-flash"
    assert models[JUDGE_ROLE] == "gemini-test-override"


def test_override_with_default_config_keeps_default_judge():
    models = load_models(override="gemini-test-override")
    for role in ROLES:
        assert models[role] == "gemini-test-override"
    assert models[JUDGE_ROLE] == "gemini-3.5-flash"


@pytest.mark.parametrize(
    "content",
    [
        'project = "demo-project"\n',
        'location = "global"\n',
        'unknown_role = "gemini-4-hydrogen"\n',
        '[roles]\norchestrator = "gemini-4-hydrogen"\n',
    ],
)
def test_rejects_unknown_keys(tmp_path: Path, content: str):
    cfg = tmp_path / "bad_keys.toml"
    cfg.write_text(content, encoding="utf-8")
    with pytest.raises(ConfigurationError, match="Unknown model config keys"):
        load_models(path=cfg)


@pytest.mark.parametrize(
    "content",
    [
        'default = "gpt-4o"\n',
        'orchestrator = ""\n',
        'judge = "gemini-"\n',
        'report = "GEMINI-4-HYDROGEN"\n',
        'discovery = "projects/p/locations/global/models/gemini-4-hydrogen"\n',
        "strategy = 123\n",
        "critique = true\n",
        '[orchestrator]\nmodel = "gemini-4-hydrogen"\n',
    ],
)
def test_rejects_invalid_values(tmp_path: Path, content: str):
    cfg = tmp_path / "bad_values.toml"
    cfg.write_text(content, encoding="utf-8")
    with pytest.raises(ConfigurationError):
        load_models(path=cfg)


def test_rejects_invalid_override():
    with pytest.raises(ConfigurationError):
        load_models(override="not-a-gemini-model")
    with pytest.raises(ConfigurationError):
        load_models(override="")
    with pytest.raises(ConfigurationError):
        load_models(override=123)  # type: ignore[arg-type]


def test_rejects_malformed_toml_and_invalid_utf8_and_missing_file(tmp_path: Path):
    bad_toml = tmp_path / "malformed.toml"
    bad_toml.write_text('orchestrator = "unterminated\n', encoding="utf-8")
    with pytest.raises(ConfigurationError, match="Malformed"):
        load_models(path=bad_toml)

    bad_bytes = tmp_path / "binary.toml"
    bad_bytes.write_bytes(b"\xff\xfe")
    with pytest.raises(ConfigurationError, match="Malformed"):
        load_models(path=bad_bytes)

    with pytest.raises(ConfigurationError, match="Cannot read"):
        load_models(path=tmp_path / "does_not_exist.toml")


def test_invalid_config_still_fails_when_override_supplied(tmp_path: Path):
    cfg = tmp_path / "bad.toml"
    cfg.write_text('critique = "invalid-model"\n', encoding="utf-8")
    with pytest.raises(ConfigurationError):
        load_models(path=cfg, override="gemini-4-hydrogen")
