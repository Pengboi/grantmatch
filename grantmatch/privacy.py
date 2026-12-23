"""Remove personal details from input before it is stored, searched, logged or sent to a model.

Local detectors always run. Cloud DLP is an optional second pass. A finding is replaced
by its information type in brackets, the same form DLP's replace-with-infoType uses.
"""

import asyncio
import re
from collections import Counter

INFO_TYPES = (
    "EMAIL_ADDRESS",
    "CREDIT_CARD_NUMBER",
    "US_SOCIAL_SECURITY_NUMBER",
    "PHONE_NUMBER",
    "IP_ADDRESS",
)
_PATTERNS = {
    "EMAIL_ADDRESS": re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+\b"),
    "CREDIT_CARD_NUMBER": re.compile(r"(?<![\d-])\d(?:[ -]?\d){12,18}(?![\d-])"),
    "US_SOCIAL_SECURITY_NUMBER": re.compile(r"(?<![\d-])\d{3}-\d{2}-\d{4}(?![\d-])"),
    "PHONE_NUMBER": re.compile(
        r"(?<![\d-])(?:\+?\d{1,3}[ .-]?)?(?:\(\d{3}\)|\d{3})[ .-]?\d{3}[ .-]?\d{4}(?![\d-])"
    ),
    "IP_ADDRESS": re.compile(r"(?<![\d.])(?:\d{1,3}\.){3}\d{1,3}(?![\d.])"),
}


class RedactionError(RuntimeError):
    """The input could not be cleaned, so the turn must not continue."""


def _luhn(digits: str) -> bool:
    total = 0
    for position, char in enumerate(reversed(digits)):
        value = int(char)
        if position % 2:
            value = value * 2 - 9 if value > 4 else value * 2
        total += value
    return total % 10 == 0


def _genuine(kind: str, match: str) -> bool:
    """Cut false positives: a card must pass its checksum and an address its ranges."""
    if kind == "CREDIT_CARD_NUMBER":
        return _luhn(re.sub(r"\D", "", match))
    if kind == "IP_ADDRESS":
        return all(int(octet) <= 255 for octet in match.split("."))
    return True


def scrub(text: str) -> tuple[str, dict[str, int]]:
    """Replace each detected detail with its bracketed type. Return the text and counts."""
    found: Counter[str] = Counter()
    for kind in INFO_TYPES:

        def swap(match: re.Match, kind: str = kind) -> str:
            if not _genuine(kind, match[0]):
                return match[0]
            found[kind] += 1
            return f"[{kind}]"

        text = _PATTERNS[kind].sub(swap, text)
    return text, dict(found)


class LocalRedactor:
    """Offline default. No request leaves the machine."""

    async def __call__(self, text: str) -> tuple[str, dict[str, int]]:
        return scrub(text)


class DlpRedactor:
    """Local detectors first, then Cloud DLP de-identification. One request per turn.

    ``session`` is an authorized HTTP session with a ``post`` method. Any failure
    raises: input that could not be inspected is never passed on.
    """

    def __init__(self, project: str, session, location: str = "global"):
        if not re.fullmatch(r"[a-z][a-z0-9-]{4,28}[a-z0-9]", project):
            raise ValueError("Supply an explicit project ID for Cloud DLP.")
        if not re.fullmatch(r"global|[a-z]+(?:-[a-z]+)+[0-9]+", location):
            raise ValueError("Use global or a region name for Cloud DLP.")
        self._session = session
        self._url = (
            f"https://dlp.googleapis.com/v2/projects/{project}/locations/{location}"
            "/content:deidentify"
        )

    async def __call__(self, text: str) -> tuple[str, dict[str, int]]:
        text, found = scrub(text)
        if not text.strip():
            return text, found
        body = {
            "item": {"value": text},
            "inspectConfig": {"infoTypes": [{"name": name} for name in INFO_TYPES]},
            "deidentifyConfig": {
                "infoTypeTransformations": {
                    "transformations": [
                        {"primitiveTransformation": {"replaceWithInfoTypeConfig": {}}}
                    ]
                }
            },
        }
        try:
            response = await asyncio.to_thread(self._session.post, self._url, json=body, timeout=10)
            if response.status_code != 200:
                raise RedactionError(f"Cloud DLP HTTP {response.status_code}")
            data = response.json()
            cleaned = data["item"]["value"]
            if not isinstance(cleaned, str):
                raise RedactionError("Cloud DLP returned no text")
            counts = Counter(found)
            for summary in data.get("overview", {}).get("transformationSummaries", []):
                name = summary.get("infoType", {}).get("name")
                if name in INFO_TYPES:
                    counts[name] += sum(int(r.get("count", 0)) for r in summary.get("results", []))
        except RedactionError:
            raise
        except Exception as error:
            # Transport and parsing errors can carry request details. Keep only the type.
            raise RedactionError(f"Cloud DLP {type(error).__name__}") from None
        return cleaned, dict(counts)


def dlp_redactor(project: str, location: str = "global") -> DlpRedactor:
    """Build the Cloud DLP redactor with the same explicit user credentials as Vertex AI."""
    from google.auth.transport.requests import AuthorizedSession

    from .vertex import ConfigurationError, _user_credentials

    try:
        redactor = DlpRedactor(project, None, location)
    except ValueError as error:
        raise ConfigurationError(str(error)) from None
    redactor._session = AuthorizedSession(_user_credentials(project))
    return redactor
