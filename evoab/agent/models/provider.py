"""Keep explicit OpenAI token breakdowns through nanobot's per-attempt observer."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from types import SimpleNamespace

from nanobot.llm_usage.types import LLMUsage
from nanobot.providers import factory
from nanobot.providers.fallback_provider import FallbackProvider
from nanobot.providers.openai_compat_provider import OpenAICompatProvider
from nanobot.providers.openai_responses import ResponsesBackend
from nanobot.providers.routing import resolve_provider_route

from evoab.records.artifacts.usage import normalize_usage


def _field(obj, name):
    return obj.get(name) if isinstance(obj, dict) else getattr(obj, name, None)


@dataclass(frozen=True, slots=True)
class _DetailedUsage(LLMUsage):
    reasoning_tokens: int | None = None
    accounting_complete: bool = True

    def with_timing(self, *, generation_ms, ttft_ms):
        timed = LLMUsage.with_timing(self, generation_ms=generation_ms, ttft_ms=ttft_ms)
        return _DetailedUsage(**asdict(timed), reasoning_tokens=self.reasoning_tokens,
                              accounting_complete=self.accounting_complete)


def _reported_reasoning(usage, raw, details):
    count = _field(_field(raw, details), "reasoning_tokens")
    if usage is not None and count is not None:
        valid = type(count) is int and count >= 0
        return _DetailedUsage(**asdict(usage), reasoning_tokens=count if valid else None, accounting_complete=valid)
    return usage


class _Responses(ResponsesBackend):
    async def sdk_request(self, client, body, **options):
        if body.get("stream"):
            return await super().sdk_request(client, body, **options)
        raw_usage = None

        async def create(**kwargs):
            nonlocal raw_usage
            response = await client.responses.create(**kwargs)
            raw_usage = _field(response, "usage")
            return response

        # Leave request building, retries, parsing and conversation state to nanobot.
        result = await super().sdk_request(SimpleNamespace(responses=SimpleNamespace(create=create)), body, **options)
        result.usage = _reported_reasoning(result.usage, raw_usage, "output_tokens_details")
        return result

    @staticmethod
    async def consume(events, *, on_response_event=None, **options):
        raw_usage = None

        async def observe(event):
            nonlocal raw_usage
            if usage := _field(event.get("response"), "usage"):
                raw_usage = usage
            if on_response_event:
                await on_response_event(event)

        result = await ResponsesBackend.consume(events, on_response_event=observe, **options)
        result.usage = _reported_reasoning(result.usage, raw_usage, "output_tokens_details")
        return result


class _OpenAIProvider(OpenAICompatProvider):
    @classmethod
    def _extract_usage(cls, response):
        # Both Chat Completions and its stream accumulator call this decoder.
        raw = _field(response, "usage")
        try:
            usage = super()._extract_usage(response)
        except (TypeError, ValueError, OverflowError):
            # An invalid usage counter must not turn a valid completion into a provider failure.
            counts = normalize_usage(raw, requests=1)
            usage = LLMUsage.reported(input_tokens=counts["input_tokens"], output_tokens=counts["output_tokens"],
                                      total_tokens=counts["total_tokens"])
            return _DetailedUsage(**asdict(usage), reasoning_tokens=counts["reasoning_tokens"], accounting_complete=False)
        return _reported_reasoning(usage, raw, "completion_tokens_details")


def make_provider(config, preset):
    """Use the configured nanobot routes and attach breakdowns on compatible leaves."""
    def make_leaf(item):
        setup = resolve_provider_route(config, preset=item)
        if setup.backend != "openai_compat":
            return factory._make_provider_core(config, preset=item)
        settings = setup.provider_config
        provider = _OpenAIProvider(
            api_key=settings.api_key if settings else None, api_base=config.get_api_base(setup.model, preset=item),
            default_model=setup.model, provider_name=setup.provider_name, spec=setup.spec, model_api=setup.model_api,
            extra_headers=factory._provider_extra_headers(setup.spec, settings),
            extra_body=settings.extra_body if settings else None, extra_query=settings.extra_query if settings else None,
            proxy=config.network.resolve_proxy(settings.use_proxy) if settings else None,
        )
        provider._responses = _Responses()
        provider.generation = item.to_generation_settings()
        return provider

    primary = make_leaf(preset)
    fallbacks = factory._resolve_fallback_presets(config, preset)
    if not fallbacks:
        return primary
    return FallbackProvider(primary=primary, fallback_presets=fallbacks, provider_factory=make_leaf,
                            primary_context_window_tokens=preset.context_window_tokens,
                            fallback_preset_names=[item if isinstance(item, str) else None
                                                   for item in config.agents.defaults.fallback_models])
