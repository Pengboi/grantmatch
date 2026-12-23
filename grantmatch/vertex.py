"""Explicit, interactive-user Vertex AI configuration. No credentials accessed on import."""

import os
import re
from collections.abc import Mapping
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path

from google.adk.models.google_llm import Gemini
from google.genai import Client, types
from pydantic import Field

# The lighter gemini-3.1-flash-lite passed 14 of the 16 navigator cases; see docs/evaluation.md.
DEFAULT_MODEL = "gemini-3.5-flash"


def provider_error(error: Exception) -> str:
    """Report only error type or HTTP status, including concurrent branch errors."""
    from google.genai.errors import APIError

    if isinstance(error, ExceptionGroup):
        return "; ".join(sorted({provider_error(item) for item in error.exceptions}))
    if isinstance(error, APIError):
        return f"Vertex HTTP {error.code}: check model access, quota and location"
    return type(error).__name__


class ConfigurationError(ValueError):
    """Safe setup hint. Never include credential values or provider error text."""


def validate_model_id(model: str) -> None:
    if not re.fullmatch(r"gemini-[a-z0-9][a-z0-9.-]*", model):
        raise ConfigurationError("Supply a public Gemini model ID.")


@dataclass(frozen=True)
class Target:
    project: str
    model: str = DEFAULT_MODEL
    location: str = "global"

    def __post_init__(self):
        if not re.fullmatch(r"[a-z][a-z0-9-]{4,28}[a-z0-9]", self.project):
            raise ConfigurationError("Supply an explicit project ID, not its display name.")
        validate_model_id(self.model)
        if not re.fullmatch(r"global|[a-z]+(?:-[a-z]+)+[0-9]+", self.location):
            raise ConfigurationError("Use global or a region name.")


class VertexPlanner(Gemini):
    """Use an explicitly constructed Vertex client, never ambient API-key routing."""

    client: Client = Field(exclude=True, repr=False)

    @property
    def api_client(self) -> Client:
        return self.client


def _user_credentials(project: str):
    import google.auth
    from google.oauth2.credentials import Credentials

    conflicts = (
        "GOOGLE_API_KEY",
        "GEMINI_API_KEY",
        "GOOGLE_APPLICATION_CREDENTIALS",
        "GOOGLE_VERTEX_BASE_URL",
        "GOOGLE_GEMINI_BASE_URL",
    )
    if present := [name for name in conflicts if name in os.environ]:
        raise ConfigurationError(
            "Use a user ADC session without these overrides: " + ", ".join(present)
        )
    config = Path(os.environ.get("CLOUDSDK_CONFIG") or Path.home() / ".config" / "gcloud")
    if not (config / "application_default_credentials.json").is_file():
        raise ConfigurationError("User ADC is required. Set it up in your own terminal first.")
    credentials, _ = google.auth.default(quota_project_id=project)
    if not isinstance(credentials, Credentials):
        raise ConfigurationError("Only local authorized-user ADC is supported by this demo.")
    return credentials


@asynccontextmanager
async def vertex_models(project: str, location: str, names: Mapping[str, str]):
    """One authorized client per run, with a distinct model adapter for each role."""
    if not names:
        raise ConfigurationError("At least one role is required.")
    targets = {role: Target(project, model_id, location) for role, model_id in names.items()}
    client = Client(
        vertexai=True,
        project=project,
        location=location,
        credentials=_user_credentials(project),
        http_options=types.HttpOptions(
            timeout=25000, retry_options=types.HttpRetryOptions(attempts=1)
        ),
    )
    try:
        yield {
            role: VertexPlanner(model=target.model, client=client)
            for role, target in targets.items()
        }
    finally:
        try:
            await client.aio.aclose()
        finally:
            client.close()


@asynccontextmanager
async def vertex_planner(target: Target):
    """Single-navigator compatibility mode for the existing evaluation set."""
    async with vertex_models(
        target.project, target.location, {"navigator": target.model}
    ) as models:
        yield models["navigator"]
