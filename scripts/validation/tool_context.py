"""Verify the tool-turn window at the HTTP boundary and through episode replay."""
from __future__ import annotations

import asyncio
import json
import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import httpx
from nanobot.config.schema import Config
from nanobot.providers.base import LLMProvider
from nanobot.providers.openai_compat_provider import OpenAICompatProvider
from openai import AsyncOpenAI

from episode_stop import EpisodeWire, FINISH, MOVE
from tool_composition import config
from evoab import AgentConfig, Session
from evoab.agent.context.tool_turn import latest_tool_turn
from evoab.apps.workbench.trace import build_trace
from evoab.envs.protocol.client import EnvironmentClient


def tool_response(*calls):
    items = [{"type": "function_call", "id": f"fc_{key}", "call_id": key,
              "name": name, "arguments": json.dumps(args), "status": "completed"}
             for key, (name, args) in calls]
    events = [{"type": "response.output_item.done", "output_index": i, "item": item}
              for i, item in enumerate(items)]
    events.append({"type": "response.completed", "response": {
        "id": f"resp_{calls[0][0]}", "status": "completed", "output": items,
        "usage": {"input_tokens": 100, "output_tokens": 10, "total_tokens": 110}}})
    return httpx.Response(200, headers={"content-type": "text/event-stream"},
                          content="".join(f"data: {json.dumps(event)}\n\n" for event in events))


class ToolContextTests(unittest.TestCase):
    def test_preserves_initial_reference_and_pending_recovery(self):
        task = {"role": "user", "content": [{"type": "text", "text": "Return to this pose"},
                                            {"type": "image_url", "image_url": {"url": "reference"}}]}
        initial = [task]
        correction = {"role": "user", "content": "Correct the tool arguments"}
        self.assertEqual(latest_tool_turn(initial, [task, correction]), [task, correction])
        action = {"role": "assistant", "tool_calls": [{"id": "latest"}], "content": "Check the pose"}
        receipt = {"role": "tool", "tool_call_id": "latest", "content": "pose"}
        old = {"role": "assistant", "tool_calls": [{"id": "previous"}]}
        before = [task, old, {"role": "tool", "tool_call_id": "previous"}, action, receipt, correction]
        self.assertEqual(latest_tool_turn(initial, before), [task, action, receipt, correction])
        self.assertEqual(len(before), 6)

    def test_wire_retry_multi_tool_images_and_replay(self):
        cfg = Config.model_validate({
            "providers": {"wire": {"api_key": "fixture", "api_base": "http://fixture.invalid/v1",
                                   "api": {"supported_apis": ["responses"], "preferred_api": "responses"}}},
            "model_presets": {"fixture": {"model": "fixture", "provider": "wire", "max_tokens": 512}}})
        capture = ("capture_scene", {})
        replies = iter((tool_response(("first", MOVE)), httpx.ReadTimeout("fixture timeout"),
                        tool_response(("left", capture), ("right", capture)),
                        tool_response(("bad", ("move", {"steps": "invalid"}))), tool_response(("end", FINISH))))
        sent = []

        async def respond(request):
            self.assertEqual(request.url.path, "/v1/responses")
            sent.append(json.loads(request.content))
            reply = next(replies)
            if isinstance(reply, Exception):
                raise reply
            return reply

        with ExitStack() as stack:
            root = Path(stack.enter_context(tempfile.TemporaryDirectory()))
            wire = EpisodeWire()
            stack.callback(wire.artifacts.close)
            sdk = AsyncOpenAI(api_key="fixture", base_url="http://fixture.invalid/v1", max_retries=0,
                              http_client=httpx.AsyncClient(transport=httpx.MockTransport(respond)))
            stack.callback(lambda: asyncio.run(sdk.close()))
            stack.enter_context(patch.object(EnvironmentClient, "_request", side_effect=wire.request))
            stack.enter_context(patch("evoab.agent.models.catalog.presets", return_value=[{"name": "fixture"}]))
            stack.enter_context(patch("evoab.agent.models.catalog.load_config", return_value=cfg))
            stack.enter_context(patch("nanobot.llm_usage.service.record_llm_call"))
            stack.enter_context(patch.object(OpenAICompatProvider, "_ensure_client", return_value=sdk))
            stack.enter_context(patch.object(LLMProvider, "_CHAT_RETRY_DELAYS", (0,)))
            session = Session(config(agent=AgentConfig(model="fixture"), output_dir=root, telemetry="off"))
            stack.callback(session.close)
            run = session.start().run_agent()

            self.assertEqual((len(wire.steps), len(wire.finishes), run.record["stop_reason"]),
                             (1, 1, "completion_claimed"))
            self.assertEqual(len(sent), 5)
            first, timeout, retry, batch, last = sent
            self.assertEqual(timeout, retry)
            for body, expected_ids in zip(sent, ([], ["first"], ["first"], ["left", "right"], ["bad"]), strict=True):
                self.assertNotIn("previous_response_id", body)
                self.assertEqual({k: v for k, v in body.items() if k != "input"},
                                 {k: v for k, v in first.items() if k != "input"})
                self.assertEqual(body["input"][:len(first["input"])], first["input"])
                for item_type in ("function_call", "function_call_output"):
                    self.assertEqual([i["call_id"] for i in body["input"] if i.get("type") == item_type], expected_ids)

            def images(body):
                return [block for item in body["input"] if isinstance(item.get("content"), list)
                        for block in item["content"] if block.get("type") == "input_image"]

            self.assertEqual(len(images(batch)), len(images(first)) + 2)
            self.assertEqual(images(last), images(first))
            trace = build_trace(run.session_dir)
            self.assertEqual(len(trace["rounds"]), 4)
            self.assertEqual([c["name"] for c in trace["calls"]], ["move", "capture_scene", "capture_scene", "move", "finish"])
            rows = [json.loads(line) for line in (run.session_dir / "agent/rounds.jsonl").read_text().splitlines()]
            self.assertEqual([len(row["tool_calls"]) for row in rows], [1, 2, 1, 1])


if __name__ == "__main__":
    unittest.main()
