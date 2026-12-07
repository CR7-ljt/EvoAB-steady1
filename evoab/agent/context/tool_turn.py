"""Select the transcript visible to a tool-calling role on each model request."""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any

from nanobot.agent.context_governance import ContextGovernor, ModelRequestState
from nanobot.providers.base import ProviderCallContext

Message = dict[str, Any]


def arm_control_frames(environment: Any) -> dict[str, str]:
    """Map each declared arm name to its registered control frame."""
    arms = getattr(environment, "arms", None) or ()
    return {arm.name: arm.control_frame for arm in arms if getattr(arm, "name", None) and getattr(arm, "control_frame", None)}


def _decode_tool_payload(content: Any) -> dict[str, Any] | None:
    """Decode the leading JSON object from a successful tool message."""
    if not isinstance(content, str):
        return None
    text = content.lstrip()
    if not text.startswith("{"):
        return None
    try:
        payload, _ = json.JSONDecoder().raw_decode(text)
    except ValueError:
        return None
    if not isinstance(payload, dict) or payload.get("call_ok") is not True or payload.get("error"):
        return None
    return payload


def _format_arm_state(
    arm_data: Mapping[str, Any],
    *,
    control_frame: str | None = None,
) -> dict[str, Any]:
    entry: dict[str, Any] = {}
    frame = arm_data.get("control_frame") or control_frame
    if isinstance(frame, str) and frame:
        entry["control_frame"] = frame
    control_pose = arm_data.get("control_pose")
    if isinstance(control_pose, Mapping) and "position" in control_pose and "quaternion" in control_pose:
        entry["pose"] = {
            "position_m": control_pose["position"],
            "quaternion_wxyz": control_pose["quaternion"],
        }
    joints = arm_data.get("joints")
    if isinstance(joints, list) and joints:
        entry["joints_rad"] = joints
    else:
        joint_angles = arm_data.get("joint_angles_rad")
        if isinstance(joint_angles, Mapping) and joint_angles:
            entry["joints_rad"] = list(joint_angles.values())
    gripper: dict[str, Any] = {}
    if arm_data.get("gripper") is not None:
        gripper["opening"] = arm_data["gripper"]
    elif arm_data.get("gripper_opening") is not None:
        gripper["opening"] = arm_data["gripper_opening"]
    if arm_data.get("gripper_command") is not None:
        gripper["command"] = arm_data["gripper_command"]
    metadata = arm_data.get("metadata")
    if isinstance(metadata, Mapping) and metadata.get("gripper_opening_m") is not None:
        gripper["opening_m"] = metadata["gripper_opening_m"]
    if gripper:
        entry["gripper"] = gripper
    return entry


def _extract_state_entry(
    payload: Mapping[str, Any],
    *,
    source: str,
    frames: Mapping[str, str],
) -> tuple[int | None, float | None, dict[str, Any]] | None:
    """Normalize a state-bearing tool payload into the embodiment-adaptive robot_state schema."""
    state = payload.get("state")
    if isinstance(state, Mapping) and isinstance(state.get("arms"), Mapping) and state["arms"]:
        arms = {
            name: _format_arm_state(data, control_frame=frames.get(name))
            for name, data in state["arms"].items()
            if isinstance(data, Mapping)
        }
        if not arms:
            return None
        step = state.get("native_steps")
        state_version = state.get("state_version")
        if not isinstance(state_version, int) or isinstance(state_version, bool):
            fallback = payload.get("state_version")
            state_version = fallback if isinstance(fallback, int) and not isinstance(fallback, bool) else None
        record: dict[str, Any] = {"frame": "world"}
        if isinstance(step, int) and not isinstance(step, bool):
            record["step"] = step
        if state_version is not None:
            record["state_version"] = state_version
        record["source"] = source
        record["arms"] = arms
        if isinstance(state.get("base"), Mapping):
            record["base"] = dict(state["base"])
        if isinstance(state.get("torso"), Mapping):
            record["torso"] = dict(state["torso"])
        return state_version, None, record

    raw_arms = payload.get("arms")
    measured_at = payload.get("measured_at")
    if isinstance(raw_arms, Mapping) and raw_arms and isinstance(measured_at, (int, float)) and not isinstance(measured_at, bool):
        arms = {
            name: _format_arm_state(data, control_frame=frames.get(name))
            for name, data in raw_arms.items()
            if isinstance(data, Mapping)
        }
        if not arms:
            return None
        record = {
            "frame": "world",
            "measured_at": measured_at,
            "source": source,
            "arms": arms,
        }
        if isinstance(payload.get("base"), Mapping):
            record["base"] = dict(payload["base"])
        if isinstance(payload.get("torso"), Mapping):
            record["torso"] = dict(payload["torso"])
        return None, float(measured_at), record

    return None


def latest_robot_state(
    messages: list[Message],
    *,
    arm_control_frames: Mapping[str, str] | None = None,
) -> dict[str, Any] | None:
    """Return the newest observed robot_state from successful tool messages, preventing rollback."""
    frames = arm_control_frames or {}
    max_version: int | None = None
    max_measured_at: float | None = None
    latest: dict[str, Any] | None = None
    for message in messages:
        if message.get("role") != "tool":
            continue
        payload = _decode_tool_payload(message.get("content"))
        if payload is None:
            continue
        source = str(message.get("name") or "tool")
        extracted = _extract_state_entry(payload, source=source, frames=frames)
        if extracted is None:
            continue
        version, measured_at, record = extracted
        if version is not None:
            if max_version is not None and version < max_version:
                continue
            max_version = version
            latest = record
        elif measured_at is not None:
            if max_measured_at is not None and measured_at < max_measured_at:
                continue
            max_measured_at = measured_at
            latest = record
        else:
            latest = record
    return latest


def robot_state_message(robot_state: Mapping[str, Any]) -> Message:
    """Encode the maintained robot_state slot as a model-visible user message."""
    return {
        "role": "user",
        "content": json.dumps({"robot_state": dict(robot_state)}, ensure_ascii=False),
    }


def latest_tool_turn(
    initial: list[Message],
    messages: list[Message],
    *,
    arm_control_frames: Mapping[str, str] | None = None,
) -> list[Message]:
    """Keep the fixed prompt, maintained robot_state slot, and newest tool-call batch."""
    state = latest_robot_state(messages, arm_control_frames=arm_control_frames)
    prefix = [*initial, robot_state_message(state)] if state is not None else list(initial)
    for index in range(len(messages) - 1, -1, -1):
        message = messages[index]
        if message.get("role") == "assistant" and message.get("tool_calls"):
            return [*prefix, *messages[index:]]
    return [*prefix, *messages[len(initial):]] if state is not None else messages


async def no_history_summary(history: list[Message], previous_summary: str | None) -> None:
    """The SDK reports a context limit if the fixed prompt and one turn cannot fit."""
    return None


class ToolTurnContext(ContextGovernor):
    """Project each request before SDK normalization, budget checks and retries."""

    def __init__(
        self,
        initial: list[Message],
        *,
        arm_control_frames: Mapping[str, str] | None = None,
    ) -> None:
        super().__init__()
        self.initial_messages = initial
        self.arm_control_frames = dict(arm_control_frames or {})

    async def prepare_request(
        self, state: ModelRequestState, messages: list[Message], *,
        tool_definitions: list[Message] | None, transcript: list[Message] | None = None,
    ) -> tuple[list[Message], ProviderCallContext | None]:
        window = latest_tool_turn(
            self.initial_messages,
            messages,
            arm_control_frames=self.arm_control_frames,
        )
        # A provider continuation could bring older turns back into the request.
        return await super().prepare_request(state, window, tool_definitions=tool_definitions, transcript=None)
