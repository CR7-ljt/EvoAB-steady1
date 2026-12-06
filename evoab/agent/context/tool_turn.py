"""Select the transcript visible to a tool-calling role on each model request."""

from typing import Any

from nanobot.agent.context_governance import ContextGovernor, ModelRequestState
from nanobot.providers.base import ProviderCallContext

Message = dict[str, Any]


def latest_tool_turn(initial: list[Message], messages: list[Message]) -> list[Message]:
    """Keep the fixed prompt and everything since the newest tool-call batch."""
    for index in range(len(messages) - 1, -1, -1):
        message = messages[index]
        if message.get("role") == "assistant" and message.get("tool_calls"):
            return [*initial, *messages[index:]]
    return messages


async def no_history_summary(history: list[Message], previous_summary: str | None) -> None:
    """The SDK reports a context limit if the fixed prompt and one turn cannot fit."""
    return None


class ToolTurnContext(ContextGovernor):
    """Project each request before SDK normalization, budget checks and retries."""

    def __init__(self, initial: list[Message]) -> None:
        super().__init__()
        self.initial_messages = initial

    async def prepare_request(
        self, state: ModelRequestState, messages: list[Message], *,
        tool_definitions: list[Message] | None, transcript: list[Message] | None = None,
    ) -> tuple[list[Message], ProviderCallContext | None]:
        window = latest_tool_turn(self.initial_messages, messages)
        # A provider continuation could bring older turns back into the request.
        return await super().prepare_request(state, window, tool_definitions=tool_definitions, transcript=None)
