"""Select one completed, visible answer from an ADK response."""

from google.adk.models.llm_response import LlmResponse
from google.genai import types


def answer_part(response: LlmResponse) -> types.Part | None:
    """Ignore auxiliary text, but never hide an extra call or mixed content."""
    if response.error_code or response.error_message or response.partial or response.interrupted:
        return None
    answer = None
    for part in (response.content.parts or []) if response.content else []:
        # Accept text or a single function call; reject other modalities and
        # embedded actions even if the model marks them as non-answer content.
        fields = {key for key in part.model_fields_set if getattr(part, key) is not None}
        fields -= {"thought", "thought_signature", "part_metadata"}
        if part.thought and fields == {"text"}:
            continue
        if part.thought or answer is not None or fields not in ({"text"}, {"function_call"}):
            return None
        answer = part
    return answer
