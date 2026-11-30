"""Keep explicit OpenAI token breakdowns through nanobot's per-attempt observer."""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import asdict, dataclass, replace
import logging
import time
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


def _wire_usage(usage, raw):
    if raw is None:
        return usage
    invalid = []
    counts = normalize_usage(raw, requests=1, invalid=invalid)
    details = _field(raw, "completion_tokens_details") or _field(raw, "output_tokens_details")
    reasoning = _field(details, "reasoning_tokens")
    if invalid or usage is None:
        usage = LLMUsage.reported(input_tokens=counts["input_tokens"], output_tokens=counts["output_tokens"],
                                  total_tokens=counts["total_tokens"], cache_read_tokens=counts["cached_input_tokens"],
                                  cache_write_tokens=counts["cache_write_tokens"])
    if invalid or reasoning is not None or usage.total_tokens == 0:
        return _DetailedUsage(**asdict(usage), reasoning_tokens=counts["reasoning_tokens"],
                              accounting_complete=not invalid)
    return usage


@dataclass
class _WireAttempt:
    started_at_ms: int
    start_ns: int
    headers_ns: int | None = None
    status: int | None = None


_wire_attempts: ContextVar[list[_WireAttempt] | None] = ContextVar("evoab_model_requests", default=None)


@contextmanager
def _track_requests():
    token = _wire_attempts.set([])
    try:
        yield
    finally:
        _wire_attempts.reset(token)


async def _request_started(request):
    attempts = _wire_attempts.get()
    if attempts is not None and request.method == "POST" and request.url.path.rstrip("/").endswith(("/responses", "/chat/completions")):
        attempt = _WireAttempt(time.time_ns() // 1_000_000, time.monotonic_ns())
        attempts.append(attempt)
        request.extensions["evoab_model_attempt"] = attempt


async def _response_headers(response):
    attempt = response.request.extensions.get("evoab_model_attempt")
    if attempt is not None:
        attempt.headers_ns = time.monotonic_ns()
        attempt.status = response.status_code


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
        result.usage = _wire_usage(result.usage, raw_usage)
        return result

    @staticmethod
    async def consume(events, *, on_response_event=None, **options):
        raw_usage = None

        async def observe(event):
            nonlocal raw_usage
            if (usage := _field(event.get("response"), "usage")) is not None:
                raw_usage = usage
            if on_response_event:
                await on_response_event(event)

        result = await ResponsesBackend.consume(events, on_response_event=observe, **options)
        result.usage = _wire_usage(result.usage, raw_usage)
        return result


class _OpenAIProvider(OpenAICompatProvider):
    @classmethod
    def _extract_usage(cls, response):
        # Both Chat Completions and its stream accumulator call this decoder.
        raw = _field(response, "usage")
        try:
            usage = super()._extract_usage(response)
        except (TypeError, ValueError, OverflowError):
            usage = None
        return _wire_usage(usage, raw)

    def _usage_for_call(self, response, kwargs):
        usage = response.usage
        if isinstance(usage, _DetailedUsage) and usage.total_tokens == 0:
            return usage.with_timing(generation_ms=response.generation_ms, ttft_ms=response.ttft_ms)
        return super()._usage_for_call(response, kwargs)

    async def _safe_chat(self, **kwargs):
        with _track_requests():
            return await super()._safe_chat(**kwargs)

    async def _safe_chat_stream(self, **kwargs):
        with _track_requests():
            return await super()._safe_chat_stream(**kwargs)

    async def _ensure_client(self):
        sdk = await super()._ensure_client()
        hooks = sdk._client.event_hooks
        if _request_started not in hooks["request"]:
            hooks["request"].append(_request_started)
            hooks["response"].append(_response_headers)
        return sdk

    def _record_llm_call(self, response, kwargs, *, observer, usage, started_at_ms, started_at_ns, finished_at_ns, stream):
        attempts = _wire_attempts.get()
        if attempts is None:
            return super()._record_llm_call(response, kwargs, observer=observer, usage=usage, stream=stream,
                                            started_at_ms=started_at_ms, started_at_ns=started_at_ns, finished_at_ns=finished_at_ns)
        if not attempts:
            return response
        last = attempts[-1]
        if len(attempts) > 1 and response.ttft_ms is not None:
            response.ttft_ms = max(0, response.ttft_ms - (last.start_ns - started_at_ns) // 1_000_000)
            if usage is not None:
                usage = usage.with_timing(generation_ms=response.generation_ms, ttft_ms=response.ttft_ms)

        def observe_requests(final):
            for prior, following in zip(attempts, attempts[1:]):
                # Responses feature negotiation can retry inside one nanobot call.
                end = prior.headers_ns if prior.status is not None and prior.status >= 400 else following.start_ns
                rejected = replace(final, started_at_ms=prior.started_at_ms,
                                   duration_ms=max(0, (end - prior.start_ns) // 1_000_000),
                                   finish_reason="error", usage=None, error_kind="endpoint_fallback",
                                   error_status_code=prior.status if prior.status is not None and prior.status >= 400 else None)
                try:
                    observer(rejected)
                except Exception:
                    logging.getLogger(__name__).exception("Could not record an intermediate provider request")
            observer(final)

        return super()._record_llm_call(response, kwargs, observer=observe_requests, usage=usage, stream=stream,
                                        started_at_ms=last.started_at_ms, started_at_ns=last.start_ns, finished_at_ns=finished_at_ns)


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
