"""Exercise ADK's Gemini request/response integration with a mock, never user credentials."""

import asyncio
import json
from unittest.mock import AsyncMock, Mock

from google.genai import Client, types

from grantmatch.planner import READ_TOOLS, call
from grantmatch.runtime import Conversation
from grantmatch.vertex import VertexPlanner


def test_vertex_request_contract_without_network():
    async def run():
        transport = Mock(spec=Client)
        transport.vertexai = True
        fixture = types.GenerateContentResponse(
            model_version="fixture-model",
            usage_metadata=types.GenerateContentResponseUsageMetadata(total_token_count=123),
            candidates=[
                types.Candidate(
                    content=call("explain_grant", grant_id="G02").content, finish_reason="STOP"
                )
            ],
        )
        generate = AsyncMock(return_value=fixture)
        transport.aio.models.generate_content = generate
        model = VertexPlanner(model="gemini-fixture", client=transport)
        events = []
        async with Conversation(model=model, trace=events.append) as chat:
            await chat.send("match spark 12000")
            generate.assert_not_called()
            events.clear()
            prompt = "Why did our proposal miss G02?"
            result = await chat.send(prompt)
            generate.assert_awaited_once()
            sent = generate.await_args.kwargs
            assert sent["model"] == "gemini-fixture"
            summary, question = (part.text for msg in sent["contents"] for part in msg.parts)
            assert question == prompt
            assert json.loads(summary)["session_summary"]["recent"][0]["ranked"] == ["G01", "G04"]
            # The static prefix is far below Gemini's cache minimum, so no cache is created.
            assert sent["config"].cached_content is None
            transport.aio.caches.create.assert_not_called()
            assert {d.name for t in sent["config"].tools for d in t.function_declarations} == set(
                READ_TOOLS
            )
            assert result["grant_id"] == "G02" and not result["eligible"]
            assert events[0]["tokens"] == 123 and events[0]["model_version"] == "fixture-model"

    asyncio.run(run())
