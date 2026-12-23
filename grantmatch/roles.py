"""Central model configuration for GrantMatch agent roles and eval judge."""

import tomllib
from importlib import resources
from pathlib import Path

from .vertex import ConfigurationError, validate_model_id

ROLES: tuple[str, ...] = (
    "orchestrator",
    "discovery",
    "eligibility",
    "strategy",
    "critique",
    "report",
)
JUDGE_ROLE = "judge"
DEFAULT_ROLE_MODEL = "gemini-4-hydrogen"
DEFAULT_JUDGE_MODEL = "gemini-3.5-flash"

_ALLOWED_KEYS = frozenset({"default", *ROLES, JUDGE_ROLE})


def _validate_model(model: object, *, field: str) -> str:
    if not isinstance(model, str):
        raise ConfigurationError(f"Model for '{field}' must be a string.")
    try:
        validate_model_id(model)
    except ConfigurationError as exc:
        raise ConfigurationError(f"Invalid model ID for '{field}': {exc}") from exc
    return model


def load_models(path: Path | None = None, override: str | None = None) -> dict[str, str]:
    """Load and validate role model assignments from sibling or custom TOML config."""
    try:
        raw = (
            resources.files(__package__ or "grantmatch").joinpath("models.toml").read_bytes()
            if path is None
            else Path(path).read_bytes()
        )
    except OSError as exc:
        raise ConfigurationError(f"Cannot read model config: {path}") from exc

    try:
        data = tomllib.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, tomllib.TOMLDecodeError) as exc:
        raise ConfigurationError("Malformed model config TOML.") from exc

    if unknown := sorted(set(data) - _ALLOWED_KEYS):
        raise ConfigurationError(f"Unknown model config keys: {', '.join(unknown)}")

    default_model = (
        _validate_model(data["default"], field="default")
        if "default" in data
        else DEFAULT_ROLE_MODEL
    )
    judge_model = (
        _validate_model(data[JUDGE_ROLE], field=JUDGE_ROLE)
        if JUDGE_ROLE in data
        else DEFAULT_JUDGE_MODEL
    )
    models = {
        role: _validate_model(data[role], field=role) if role in data else default_model
        for role in ROLES
    }

    if override is not None:
        override_model = _validate_model(override, field="override")
        models = {role: override_model for role in ROLES}

    models[JUDGE_ROLE] = judge_model
    return models
