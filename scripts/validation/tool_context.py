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
from evoab.agent.context.tool_turn import latest_robot_state, latest_tool_turn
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

    def test_robot_state_embodiments_monotonic_update_and_persistence(self):
        task = {"role": "user", "content": "Pick up the mint green scissors by 10 cm."}
        initial = [task]
        # Absent before any state-bearing tool succeeds.
        self.assertIsNone(latest_robot_state(initial))
        self.assertEqual(latest_tool_turn(initial, initial), initial)

        # Dual-arm X5 after move at step 12.
        move_receipt = {
            "role": "tool",
            "tool_call_id": "c1",
            "name": "move",
            "content": json.dumps({
                "call_ok": True,
                "state": {
                    "arms": {
                        "left": {
                            "control_pose": {"position": [-0.3, -0.2, 0.92], "quaternion": [0.707, 0.0, 0.0, 0.707]},
                            "joints": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                            "gripper": 1.0,
                            "gripper_command": 1.0,
                            "metadata": {"gripper_opening_m": 0.08881, "T_world_from_root": [[1, 0, 0, 0]]},
                        },
                        "right": {
                            "control_pose": {"position": [0.39, -0.02, 0.81], "quaternion": [0.64, -0.36, 0.44, 0.52]},
                            "joints": [-0.2, 1.9, 1.4, -0.6, 0.0, 0.0],
                            "gripper": 0.52,
                            "gripper_command": 0.59,
                            "metadata": {"gripper_opening_m": 0.04624},
                        },
                    },
                    "native_steps": 12,
                    "state_version": 12,
                    "ended": False,
                },
            }) + "\n2 image(s) from this call are attached in the next user message.",
        }
        # Historical view_env_state(step=0) must NOT roll back state_version 12.
        old_view_receipt = {
            "role": "tool",
            "tool_call_id": "c2",
            "name": "view_env_state",
            "content": json.dumps({
                "call_ok": True,
                "state": {
                    "arms": {
                        "left": {"control_pose": {"position": [-0.3, -0.2, 0.92], "quaternion": [0.707, 0, 0, 0.707]},
                                 "joints": [0.0] * 6, "gripper": 1.0, "gripper_command": 1.0, "metadata": {}},
                        "right": {"control_pose": {"position": [0.3, -0.2, 0.92], "quaternion": [0.707, 0, 0, 0.707]},
                                  "joints": [0.0] * 6, "gripper": 1.0, "gripper_command": 1.0, "metadata": {}},
                    },
                    "native_steps": 0,
                    "state_version": 0,
                    "ended": False,
                },
            }),
        }
        # Non-state locate turn + failed tool call must keep the step-12 robot_state slot.
        locate_call = {"role": "assistant", "tool_calls": [{"id": "c3"}]}
        locate_receipt = {
            "role": "tool",
            "tool_call_id": "c3",
            "name": "locate",
            "content": json.dumps({"call_ok": True, "method": "pixels", "geometry": {"valid_count": 4}}),
        }
        failed_view = {
            "role": "tool",
            "tool_call_id": "c4",
            "name": "view_env_state",
            "content": json.dumps({"call_ok": False, "error": "Requested cameras must be distinct"}),
        }
        frames = {"left": "x5_grasp_site", "right": "x5_grasp_site"}
        transcript = [
            task,
            {"role": "assistant", "tool_calls": [{"id": "c1"}]}, move_receipt,
            {"role": "assistant", "tool_calls": [{"id": "c2"}]}, old_view_receipt,
            locate_call, locate_receipt, failed_view,
        ]
        window = latest_tool_turn(initial, transcript, arm_control_frames=frames)
        self.assertEqual(len(window), 5)
        slot = json.loads(window[1]["content"])["robot_state"]
        self.assertEqual(slot["frame"], "world")
        self.assertEqual(slot["step"], 12)
        self.assertEqual(slot["state_version"], 12)
        self.assertEqual(slot["source"], "move")
        self.assertNotIn("base", slot)
        self.assertNotIn("torso", slot)
        self.assertEqual(slot["arms"]["right"]["control_frame"], "x5_grasp_site")
        self.assertEqual(slot["arms"]["right"]["pose"]["position_m"], [0.39, -0.02, 0.81])
        self.assertEqual(slot["arms"]["right"]["gripper"]["opening_m"], 0.04624)
        self.assertNotIn("T_world_from_root", slot["arms"]["left"])

        # Single-arm embodiment without joints or opening_m omits empty optional fields.
        single_arm = [{
            "role": "tool", "tool_call_id": "s1", "name": "view_env_state",
            "content": json.dumps({
                "call_ok": True,
                "state": {
                    "arms": {"arm": {
                        "control_pose": {"position": [0.1, 0.2, 0.3], "quaternion": [1.0, 0.0, 0.0, 0.0]},
                        "joints": [], "gripper": 0.8, "gripper_command": 0.8, "metadata": {},
                    }},
                    "native_steps": 3, "state_version": 3,
                },
            }),
        }]
        single_state = latest_robot_state(single_arm, arm_control_frames={"arm": "gripper_center"})
        self.assertEqual(list(single_state["arms"]), ["arm"])
        self.assertNotIn("joints_rad", single_state["arms"]["arm"])
        self.assertNotIn("opening_m", single_state["arms"]["arm"]["gripper"])
        self.assertNotIn("base", single_state)
        self.assertNotIn("torso", single_state)

        # Mobile humanoid embodiment with base, torso, and live get_robot_status.
        humanoid = [{
            "role": "tool", "tool_call_id": "h1", "name": "get_robot_status",
            "content": json.dumps({
                "call_ok": True,
                "measured_at": 123.45,
                "arms": {
                    "left": {
                        "control_frame": "left_grasp_site",
                        "control_pose": {"position": [-0.2, 0.3, 1.0], "quaternion": [1.0, 0.0, 0.0, 0.0]},
                        "joint_angles_rad": {"j1": 0.1, "j2": -0.2},
                        "gripper_opening": 0.9,
                    },
                },
                "base": {"x_m": 0.5, "y_m": -0.1, "yaw_rad": 0.25},
                "torso": {"lift_m": 0.15, "pitch_rad": 0.05, "yaw_rad": 0.0},
            }),
        }]
        humanoid_state = latest_robot_state(humanoid)
        self.assertEqual(humanoid_state["source"], "get_robot_status")
        self.assertEqual(humanoid_state["measured_at"], 123.45)
        self.assertEqual(humanoid_state["arms"]["left"]["joints_rad"], [0.1, -0.2])
        self.assertEqual(humanoid_state["base"], {"x_m": 0.5, "y_m": -0.1, "yaw_rad": 0.25})
        self.assertEqual(humanoid_state["torso"], {"lift_m": 0.15, "pitch_rad": 0.05, "yaw_rad": 0.0})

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

            def robot_states(body):
                found = []
                for item in body["input"]:
                    content = item.get("content")
                    if isinstance(content, str) and content.startswith('{"robot_state":'):
                        found.append(json.loads(content)["robot_state"])
                    elif isinstance(content, list):
                        for block in content:
                            text = block.get("text")
                            if isinstance(text, str) and text.startswith('{"robot_state":'):
                                found.append(json.loads(text)["robot_state"])
                return found

            # Initial request has neither legacy Initial measured state nor robot_state.
            self.assertNotIn("Initial measured state:", json.dumps(first))
            self.assertEqual(robot_states(first), [])
            # After move, retry matches byte-for-byte and carries step-1 robot_state.
            self.assertEqual(len(robot_states(retry)), 1)
            self.assertEqual(robot_states(retry)[0]["source"], "move")
            self.assertEqual(robot_states(retry)[0]["state_version"], 1)
            self.assertIn("control_frame", robot_states(retry)[0]["arms"]["arm"])
            # After capture_scene batch, robot_state updates in place (still single slot).
            self.assertEqual(len(robot_states(batch)), 1)
            self.assertEqual(robot_states(batch)[0]["source"], "capture_scene")
            self.assertEqual(robot_states(batch)[0]["state_version"], 1)
            # After failed move, previous valid robot_state is preserved.
            self.assertEqual(robot_states(last), robot_states(batch))

            for body, expected_ids in zip(sent, ([], ["first"], ["first"], ["left", "right"], ["bad"]), strict=True):
                self.assertNotIn("previous_response_id", body)
                self.assertEqual({k: v for k, v in body.items() if k != "input"},
                                 {k: v for k, v in first.items() if k != "input"})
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
