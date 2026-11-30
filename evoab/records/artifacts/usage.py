"""Normalize and aggregate per-run model token usage and timing across all episode sources."""

from __future__ import annotations

import json
import threading
import time
from collections.abc import Iterable
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path
from typing import Any

USAGE_KEYS = (
    "requests",
    "input_tokens",
    "cached_input_tokens",
    "cache_write_tokens",
    "uncached_input_tokens",
    "output_tokens",
    "reasoning_tokens",
    "estimated_tokens",
    "total_tokens",
)

LLM_CALLS_FILE = "llm_calls.jsonl"


@dataclass(frozen=True, slots=True)
class LLMCallScope:
    """Run-local attribution attached to physical model call attempts."""

    run_dir: Path
    role: str = "main"
    phase: str = "agent"
    preset: str | None = None


_LLM_CALL_SCOPE: ContextVar[LLMCallScope | None] = ContextVar("evoab_llm_call_scope", default=None)
_LLM_CALLS_LOCK = threading.Lock()


def empty_usage() -> dict[str, int]:
    """Return a zeroed canonical usage dictionary with strictly integer fields."""
    return {key: 0 for key in USAGE_KEYS}


def _get(obj: Any, key: str) -> Any:
    if obj is None:
        return None
    if isinstance(obj, dict):
        return obj.get(key)
    return getattr(obj, key, None)


def _first_int(*values: Any) -> int:
    for value in values:
        if value is None or isinstance(value, bool):
            continue
        try:
            return max(0, int(value))
        except (TypeError, ValueError):
            continue
    return 0


def _first_float(*values: Any) -> float | None:
    for value in values:
        if value is None or isinstance(value, bool):
            continue
        try:
            return max(0.0, float(value))
        except (TypeError, ValueError):
            continue
    return None


def normalize_usage(raw: Any, *, requests: int | None = None) -> dict[str, int]:
    """Convert provider, runtime, or persisted usage payloads into canonical integer counts."""
    if raw is None:
        return {**empty_usage(), "requests": max(0, int(requests)) if requests is not None else 0}
    input_details = _get(raw, "input_tokens_details") or _get(raw, "prompt_tokens_details")
    output_details = _get(raw, "output_tokens_details") or _get(raw, "completion_tokens_details")
    input_tokens = _first_int(_get(raw, "input_tokens"), _get(raw, "prompt_tokens"))
    output_tokens = _first_int(_get(raw, "output_tokens"), _get(raw, "completion_tokens"))
    cached_tokens = _first_int(
        _get(raw, "cached_input_tokens"),
        _get(raw, "cache_read_tokens"),
        _get(raw, "cache_read_input_tokens"),
        _get(input_details, "cached_tokens"),
    )
    cache_write_tokens = _first_int(
        _get(raw, "cache_write_tokens"),
        _get(raw, "cache_creation_input_tokens"),
        _get(input_details, "cache_write_tokens"),
        _get(input_details, "cache_creation_tokens"),
    )
    if cached_tokens + cache_write_tokens > input_tokens:
        input_tokens = cached_tokens + cache_write_tokens
    uncached_input_tokens = max(0, input_tokens - cached_tokens - cache_write_tokens)
    total_tokens = _first_int(_get(raw, "total_tokens")) or (input_tokens + output_tokens)
    explicit_reasoning = _first_int(
        _get(raw, "reasoning_tokens"),
        _get(raw, "thinking_tokens"),
        _get(output_details, "reasoning_tokens"),
    )
    hidden_reasoning = max(0, total_tokens - (input_tokens + output_tokens))
    reasoning_tokens = explicit_reasoning if explicit_reasoning > 0 else hidden_reasoning
    raw_estimated = _get(raw, "estimated_tokens")
    if raw_estimated is not None and not isinstance(raw_estimated, bool):
        estimated_tokens = _first_int(raw_estimated)
    elif _get(raw, "estimated") is True:
        estimated_tokens = total_tokens
    else:
        estimated_tokens = 0
    has_tokens = any((
        input_tokens,
        cached_tokens,
        cache_write_tokens,
        output_tokens,
        reasoning_tokens,
        estimated_tokens,
        total_tokens,
    ))
    if requests is not None:
        req_count = max(0, int(requests))
    elif (raw_requests := _get(raw, "requests")) is not None and not isinstance(raw_requests, bool):
        req_count = _first_int(raw_requests)
    else:
        req_count = 1 if has_tokens else 0
    return {
        "requests": req_count,
        "input_tokens": input_tokens,
        "cached_input_tokens": cached_tokens,
        "cache_write_tokens": cache_write_tokens,
        "uncached_input_tokens": uncached_input_tokens,
        "output_tokens": output_tokens,
        "reasoning_tokens": reasoning_tokens,
        "estimated_tokens": estimated_tokens,
        "total_tokens": total_tokens,
    }


def add_usage(target: dict[str, int], addition: Any, *, requests: int | None = None) -> dict[str, int]:
    """Accumulate one usage record into ``target`` in place and return ``target``."""
    normalized = normalize_usage(addition, requests=requests)
    for key in USAGE_KEYS:
        target[key] = target.get(key, 0) + normalized[key]
    return target


def sum_usages(items: Iterable[Any], *, requests_per_item: int | None = None) -> dict[str, int]:
    """Sum an iterable of usage payloads into one canonical usage dictionary."""
    totals = empty_usage()
    for item in items:
        add_usage(totals, item, requests=requests_per_item)
    return totals


def _has_usage(usage: dict[str, int]) -> bool:
    return any(usage.get(key, 0) > 0 for key in USAGE_KEYS)


@contextmanager
def llm_call_scope(
    run_dir: str | Path | None,
    *,
    role: str | None = None,
    phase: str = "agent",
    preset: str | None = None,
):
    """Bind run-local call attribution so physical provider calls append to ``llm_calls.jsonl``."""
    if run_dir is None:
        yield None
        return
    current = _LLM_CALL_SCOPE.get()
    resolved = LLMCallScope(
        run_dir=Path(run_dir),
        role=role or (current.role if current is not None else "main"),
        phase=phase,
        preset=preset if preset is not None else (current.preset if current is not None else None),
    )
    token = _LLM_CALL_SCOPE.set(resolved)
    try:
        yield resolved
    finally:
        _LLM_CALL_SCOPE.reset(token)


def current_llm_call_scope() -> LLMCallScope | None:
    """Return the active run-local LLM call attribution scope, if any."""
    return _LLM_CALL_SCOPE.get()


def record_run_llm_call(call: Any, *, preset: str | None = None) -> dict[str, Any] | None:
    """Append one physical provider call attempt to the active run's ``llm_calls.jsonl``."""
    scope = _LLM_CALL_SCOPE.get()
    if scope is None:
        return None
    try:
        started_at_ms = _first_int(_get(call, "started_at_ms"))
        duration_ms = _first_int(_get(call, "duration_ms"))
        started_at = round(started_at_ms / 1000.0, 4) if started_at_ms else round(time.time(), 4)
        latency_s = round(duration_ms / 1000.0, 4)
        raw_usage = _get(call, "usage")
        usage = normalize_usage(raw_usage, requests=1)
        ttft_ms = _first_int(_get(raw_usage, "ttft_ms"))
        generation_ms = _first_int(_get(raw_usage, "generation_ms"))
        row: dict[str, Any] = {
            "started_at": started_at,
            "latency_s": latency_s,
            "role": scope.role,
            "phase": scope.phase,
            "preset": preset or scope.preset,
            "provider": str(_get(call, "provider") or ""),
            "model": str(_get(call, "model") or ""),
            "finish_reason": str(_get(call, "finish_reason") or ""),
            "stream": bool(_get(call, "stream")),
            "error_status_code": _get(call, "error_status_code"),
            "error_kind": _get(call, "error_kind"),
            "ttft_ms": ttft_ms or None,
            "generation_ms": generation_ms or None,
            "estimated": usage["estimated_tokens"] > 0,
            "usage": usage,
        }
        path = scope.run_dir / LLM_CALLS_FILE
        with _LLM_CALLS_LOCK:
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
        return row
    except Exception:  # noqa: BLE001 - accounting must never interrupt model execution
        return None


def _read_json(path: Path) -> dict[str, Any] | None:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return value if isinstance(value, dict) else None


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return []
    records: list[dict[str, Any]] = []
    for line in lines:
        if not line.strip():
            continue
        try:
            item = json.loads(line)
        except ValueError:
            continue
        if isinstance(item, dict):
            records.append(item)
    return records


def collect_rounds_usage(path: Path) -> dict[str, int]:
    """Sum token usage from a native agent's ``rounds.jsonl``."""
    totals = empty_usage()
    if not path.is_file():
        return totals
    for row in _read_jsonl(path):
        add_usage(totals, row.get("usage"), requests=1)
    return totals


def _collect_direct_calls(path: Path) -> dict[str, int]:
    """Sum token usage from stateless Direct inferences in ``direct/calls.jsonl``.

    Chunk calls emitted inside an agent session (mixed ``act``) write rows without
    ``attempts``; their model usage lives in ``agent/rounds.jsonl``, avoiding double counts.
    """
    totals = empty_usage()
    if not path.is_file():
        return totals
    for record in _read_jsonl(path):
        attempts = record.get("attempts")
        if not isinstance(attempts, list):
            continue
        for attempt in attempts:
            if isinstance(attempt, dict):
                add_usage(totals, attempt.get("usage"), requests=1)
    return totals


def _collect_reviews(run_dir: Path) -> dict[str, int]:
    totals = empty_usage()
    actor_dir = run_dir / "actor_sessions"
    if not actor_dir.is_dir():
        return totals
    for path in sorted(actor_dir.glob("*/*.review-*.json")):
        review = _read_json(path)
        if not review:
            continue
        usage = review.get("usage")
        if isinstance(usage, dict) and (usage or review.get("finish_reason")):
            add_usage(totals, usage, requests=1)
    return totals


def _collect_obs_prompt(run_dir: Path) -> dict[str, int]:
    totals = empty_usage()
    targets = _read_json(run_dir / "obs_toolpackage" / "targets.json")
    if not targets:
        return totals
    prompt_usage = targets.get("prompt_usage")
    if isinstance(prompt_usage, dict):
        normalized = normalize_usage(prompt_usage)
        if _has_usage(normalized):
            add_usage(totals, normalized)
    return totals


def _episode_llm_calls(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return [row for row in _read_jsonl(path) if row.get("phase") != "verifier"]


def has_native_primary_records(run_dir: Path) -> bool:
    """Return whether ``run_dir`` has primary built-in agent or Direct usage artifacts."""
    return (
        (run_dir / LLM_CALLS_FILE).is_file()
        or (run_dir / "agent" / "rounds.jsonl").is_file()
        or (run_dir / "direct" / "calls.jsonl").is_file()
    )


def has_native_usage_records(run_dir: Path) -> bool:
    """Return whether ``run_dir`` contains any native-runtime usage artifact paths."""
    return (
        has_native_primary_records(run_dir)
        or (run_dir / "roles").is_dir()
        or (run_dir / "actor_sessions").is_dir()
        or (run_dir / "obs_toolpackage" / "targets.json").is_file()
    )


def collect_run_accounting(
    run_dir: Path,
    *,
    fallback_agent_usage: dict[str, int] | None = None,
    entry_role: str = "main",
) -> dict[str, Any]:
    """Collect total, per-source, per-role, and per-phase usage for an episode."""
    run_dir = Path(run_dir)
    by_role: dict[str, dict[str, int]] = {}
    by_phase: dict[str, dict[str, int]] = {}

    def _record_bucket(role: str, phase: str, usage: dict[str, int]) -> None:
        if not _has_usage(usage):
            return
        add_usage(by_role.setdefault(role, empty_usage()), usage, requests=usage["requests"])
        add_usage(by_phase.setdefault(phase, empty_usage()), usage, requests=usage["requests"])

    root_calls = _episode_llm_calls(run_dir / LLM_CALLS_FILE)
    agent_calls = [row for row in root_calls if row.get("phase") in (None, "agent", "compaction")]
    direct_calls = [row for row in root_calls if row.get("phase") == "direct"]
    reviewer_calls = [row for row in root_calls if row.get("phase") == "reviewer"]

    agent = empty_usage()
    if agent_calls:
        for row in agent_calls:
            row_usage = normalize_usage(row.get("usage"), requests=1)
            add_usage(agent, row_usage, requests=1)
            _record_bucket(str(row.get("role") or entry_role), str(row.get("phase") or "agent"), row_usage)
    else:
        agent = collect_rounds_usage(run_dir / "agent" / "rounds.jsonl")
        _record_bucket(entry_role, "agent", agent)

    direct = empty_usage()
    if direct_calls:
        for row in direct_calls:
            row_usage = normalize_usage(row.get("usage"), requests=1)
            add_usage(direct, row_usage, requests=1)
            _record_bucket(str(row.get("role") or entry_role), "direct", row_usage)
    else:
        direct = _collect_direct_calls(run_dir / "direct" / "calls.jsonl")
        _record_bucket(entry_role, "direct", direct)

    if not _has_usage(agent) and not _has_usage(direct) and isinstance(fallback_agent_usage, dict):
        fallback = normalize_usage(fallback_agent_usage)
        if _has_usage(fallback):
            agent = fallback
            _record_bucket(entry_role, "agent", fallback)

    roles = empty_usage()
    roles_dir = run_dir / "roles"
    if roles_dir.is_dir():
        for role_dir in sorted(roles_dir.iterdir()):
            if not role_dir.is_dir():
                continue
            report = _read_json(role_dir / "report.json") or {}
            default_role = str(report.get("role") or role_dir.name.split("_", 1)[-1] or role_dir.name)
            role_calls = _episode_llm_calls(role_dir / LLM_CALLS_FILE)
            if role_calls:
                for row in role_calls:
                    row_usage = normalize_usage(row.get("usage"), requests=1)
                    add_usage(roles, row_usage, requests=1)
                    _record_bucket(
                        str(row.get("role") or default_role),
                        str(row.get("phase") or "agent"),
                        row_usage,
                    )
                continue
            role_rounds = collect_rounds_usage(role_dir / "agent" / "rounds.jsonl")
            role_direct = _collect_direct_calls(role_dir / "direct" / "calls.jsonl")
            if _has_usage(role_rounds) or _has_usage(role_direct):
                add_usage(roles, role_rounds, requests=role_rounds["requests"])
                add_usage(roles, role_direct, requests=role_direct["requests"])
                _record_bucket(default_role, "agent", role_rounds)
                _record_bucket(default_role, "direct", role_direct)
            elif isinstance(report.get("usage"), dict):
                rep_usage = normalize_usage(report["usage"])
                add_usage(roles, rep_usage, requests=rep_usage["requests"])
                _record_bucket(default_role, "agent", rep_usage)

    reviewer = empty_usage()
    if reviewer_calls:
        for row in reviewer_calls:
            row_usage = normalize_usage(row.get("usage"), requests=1)
            add_usage(reviewer, row_usage, requests=1)
            _record_bucket(str(row.get("role") or "reviewer"), "reviewer", row_usage)
    else:
        reviewer = _collect_reviews(run_dir)
        _record_bucket("reviewer", "reviewer", reviewer)

    obs_prompt = _collect_obs_prompt(run_dir)
    _record_bucket("obs_prompt", "obs_prompt", obs_prompt)

    sources = (
        ("agent", agent),
        ("direct", direct),
        ("roles", roles),
        ("reviewer", reviewer),
        ("obs_prompt", obs_prompt),
    )
    by_source = {name: bucket for name, bucket in sources if _has_usage(bucket)}
    totals = empty_usage()
    for bucket in by_source.values():
        add_usage(totals, bucket, requests=bucket["requests"])
    return {
        "usage": totals,
        "usage_by_source": by_source,
        "usage_by_role": by_role,
        "usage_by_phase": by_phase,
    }


def collect_run_usage(
    run_dir: Path,
    *,
    fallback_agent_usage: dict[str, int] | None = None,
) -> tuple[dict[str, int], dict[str, dict[str, int]]]:
    """Collect total and per-source token usage for all episode-execution model calls."""
    accounting = collect_run_accounting(run_dir, fallback_agent_usage=fallback_agent_usage)
    return accounting["usage"], accounting["usage_by_source"]


def _merge_intervals(intervals: Iterable[tuple[float, float]]) -> float:
    valid = sorted((s, e) for s, e in intervals if e > s)
    if not valid:
        return 0.0
    merged: list[list[float]] = [[valid[0][0], valid[0][1]]]
    for start, end in valid[1:]:
        if start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return sum(end - start for start, end in merged)


def collect_run_timing(
    run_dir: Path,
    *,
    started_at: float | None = None,
    ready_at: float | None = None,
    agent_started_at: float | None = None,
    finalize_started_at: float | None = None,
    finished_at: float | None = None,
    entry_role: str = "main",
) -> dict[str, Any]:
    """Compute a structured per-run timing breakdown without requiring ``--telemetry standard``."""
    run_dir = Path(run_dir)
    events = _read_jsonl(run_dir / "trajectory.jsonl")

    ev_opened = next((_first_float(e.get("timestamp")) for e in events if e.get("type") == "SessionOpened"), None)
    ev_agent_done = next(
        (_first_float(e.get("timestamp")) for e in reversed(events) if e.get("type") == "AgentRunFinished"),
        None,
    )
    ev_closed = next(
        (_first_float(e.get("timestamp")) for e in reversed(events) if e.get("type") == "SessionClosed"),
        None,
    )

    t_start = started_at if started_at is not None else ev_opened
    t_work_start = (
        agent_started_at
        if agent_started_at is not None
        else (ready_at if ready_at is not None else ev_opened)
    )
    t_finalize = finalize_started_at if finalize_started_at is not None else ev_agent_done
    t_end = finished_at if finished_at is not None else (ev_closed or t_finalize or t_work_start or t_start)

    startup_s = max(0.0, (t_work_start - t_start)) if (t_start is not None and t_work_start is not None) else 0.0
    if t_work_start is not None and t_finalize is not None and t_finalize >= t_work_start:
        agent_s = max(0.0, t_finalize - t_work_start)
        finalize_s = max(0.0, (t_end - t_finalize)) if t_end is not None else 0.0
    elif t_work_start is not None and t_end is not None:
        agent_s = max(0.0, t_end - t_work_start)
        finalize_s = 0.0
    else:
        agent_s = 0.0
        finalize_s = 0.0
    total_s = max(0.0, (t_end - t_start)) if (t_start is not None and t_end is not None) else (startup_s + agent_s + finalize_s)

    # 1. Model call latency (physical calls preferred, artifact fallbacks when absent).
    llm_intervals: list[tuple[float, float]] = []
    llm_unanchored_s = 0.0
    llm_by_phase: dict[str, float] = {}
    llm_by_role: dict[str, float] = {}

    def _add_llm(role: str, phase: str, dur: float | None, start: float | None = None) -> None:
        nonlocal llm_unanchored_s
        if dur is None or dur <= 0:
            return
        llm_by_phase[phase] = llm_by_phase.get(phase, 0.0) + dur
        llm_by_role[role] = llm_by_role.get(role, 0.0) + dur
        if start is not None and start > 0:
            llm_intervals.append((start, start + dur))
        else:
            llm_unanchored_s += dur

    root_calls = _episode_llm_calls(run_dir / LLM_CALLS_FILE)
    root_phases = {str(r.get("phase") or "agent") for r in root_calls}
    for row in root_calls:
        _add_llm(
            str(row.get("role") or entry_role),
            str(row.get("phase") or "agent"),
            _first_float(row.get("latency_s")),
            _first_float(row.get("started_at")),
        )

    if not ({"agent", "compaction"} & root_phases):
        for row in _read_jsonl(run_dir / "agent" / "rounds.jsonl"):
            timing = row.get("timing") if isinstance(row.get("timing"), dict) else {}
            r_start = _first_float(row.get("started_at"))
            r_end = _first_float(row.get("finished_at"))
            llm_dur = _first_float(timing.get("llm_s"))
            if llm_dur is None and r_start is not None and r_end is not None:
                llm_dur = max(0.0, (r_end - r_start) - (_first_float(timing.get("tool_s")) or 0.0))
            _add_llm(entry_role, "agent", llm_dur, r_start)

    if "direct" not in root_phases:
        for record in _read_jsonl(run_dir / "direct" / "calls.jsonl"):
            attempts = record.get("attempts")
            if not isinstance(attempts, list):
                continue
            for attempt in attempts:
                if isinstance(attempt, dict):
                    _add_llm(
                        entry_role,
                        "direct",
                        _first_float(attempt.get("latency_s"), attempt.get("elapsed_s")),
                        _first_float(attempt.get("started_at")),
                    )

    roles_dir = run_dir / "roles"
    if roles_dir.is_dir():
        for role_dir in sorted(roles_dir.iterdir()):
            if not role_dir.is_dir():
                continue
            report = _read_json(role_dir / "report.json") or {}
            default_role = str(report.get("role") or role_dir.name.split("_", 1)[-1] or role_dir.name)
            role_calls = _episode_llm_calls(role_dir / LLM_CALLS_FILE)
            if role_calls:
                for row in role_calls:
                    _add_llm(
                        str(row.get("role") or default_role),
                        str(row.get("phase") or "agent"),
                        _first_float(row.get("latency_s")),
                        _first_float(row.get("started_at")),
                    )
                continue
            for row in _read_jsonl(role_dir / "agent" / "rounds.jsonl"):
                timing = row.get("timing") if isinstance(row.get("timing"), dict) else {}
                r_start = _first_float(row.get("started_at"))
                r_end = _first_float(row.get("finished_at"))
                llm_dur = _first_float(timing.get("llm_s"))
                if llm_dur is None and r_start is not None and r_end is not None:
                    llm_dur = max(0.0, (r_end - r_start) - (_first_float(timing.get("tool_s")) or 0.0))
                _add_llm(default_role, "agent", llm_dur, r_start)
            for record in _read_jsonl(role_dir / "direct" / "calls.jsonl"):
                attempts = record.get("attempts")
                if not isinstance(attempts, list):
                    continue
                for attempt in attempts:
                    if isinstance(attempt, dict):
                        _add_llm(
                            default_role,
                            "direct",
                            _first_float(attempt.get("latency_s"), attempt.get("elapsed_s")),
                            _first_float(attempt.get("started_at")),
                        )

    if "reviewer" not in root_phases:
        actor_dir = run_dir / "actor_sessions"
        if actor_dir.is_dir():
            for path in sorted(actor_dir.glob("*/*.review-*.json")):
                review = _read_json(path)
                if not review:
                    continue
                started_ns = _first_int(review.get("started_wall_ns"))
                _add_llm(
                    "reviewer",
                    "reviewer",
                    _first_float(review.get("elapsed_s")),
                    (started_ns / 1e9) if started_ns else None,
                )

    obs_targets = _read_json(run_dir / "obs_toolpackage" / "targets.json")
    prompt_usage = (obs_targets or {}).get("prompt_usage")
    if isinstance(prompt_usage, dict) and _first_int(prompt_usage.get("requests")) > 0:
        _add_llm("obs_prompt", "obs_prompt", _first_float(prompt_usage.get("elapsed_s")))

    llm_s = _merge_intervals(llm_intervals) + llm_unanchored_s

    # 2. Tool execution & queue wait timing.
    exec_records: dict[str, dict[str, Any]] = {}
    for event in events:
        if event.get("type") != "ToolExecution":
            continue
        eid = str(event.get("execution_id") or event.get("job_id") or event.get("call_id") or "")
        if not eid:
            continue
        rec = exec_records.setdefault(eid, {"name": str(event.get("tool_name") or "")})
        if event.get("tool_name") and not rec["name"]:
            rec["name"] = str(event["tool_name"])
        phase = event.get("phase")
        ts = _first_float(event.get("timestamp"))
        if phase in ("queued", "started", "finished") and ts is not None:
            rec[f"{phase}_at"] = ts

    tools_by_name: dict[str, dict[str, Any]] = {}
    tool_intervals: list[tuple[float, float]] = []
    queue_wait_s = 0.0

    for rec in exec_records.values():
        name = rec["name"]
        if not name:
            continue
        q_at = rec.get("queued_at")
        s_at = rec.get("started_at")
        f_at = rec.get("finished_at")
        q_wait = max(0.0, s_at - q_at) if (q_at is not None and s_at is not None) else 0.0
        dur = max(0.0, f_at - s_at) if (s_at is not None and f_at is not None) else 0.0
        queue_wait_s += q_wait
        entry = tools_by_name.setdefault(name, {"calls": 0, "duration_s": 0.0, "queue_wait_s": 0.0})
        entry["calls"] += 1
        entry["duration_s"] += dur
        entry["queue_wait_s"] += q_wait
        # Delegation tools wrap sub-role LLM + robot work already counted above.
        if not name.startswith("delegate_") and s_at is not None and f_at is not None and f_at > s_at:
            tool_intervals.append((s_at, f_at))

    # Include non-executor harness tools (e.g. run_program in code channel) from rounds.jsonl.
    round_paths = [run_dir / "agent" / "rounds.jsonl"]
    if roles_dir.is_dir():
        round_paths.extend(sorted(roles_dir.glob("*/agent/rounds.jsonl")))
    round_tool_fallback_s = 0.0
    for rpath in round_paths:
        for row in _read_jsonl(rpath):
            timing = row.get("timing") if isinstance(row.get("timing"), dict) else {}
            round_tool_fallback_s += _first_float(timing.get("tool_s")) or 0.0
            for call in row.get("tool_calls") or ():
                if not isinstance(call, dict):
                    continue
                cname = str(call.get("name") or "")
                if not cname or cname in exec_records or cname in tools_by_name and cname != "run_program":
                    continue
                c_start = _first_float(call.get("started_at"))
                c_end = _first_float(call.get("finished_at"))
                c_dur = _first_float(call.get("duration_s"))
                if c_dur is None and c_start is not None and c_end is not None:
                    c_dur = max(0.0, c_end - c_start)
                if c_dur is None:
                    continue
                # Only add here if trajectory ToolExecution did not already record this tool type.
                if cname not in {r["name"] for r in exec_records.values()}:
                    entry = tools_by_name.setdefault(cname, {"calls": 0, "duration_s": 0.0, "queue_wait_s": 0.0})
                    entry["calls"] += 1
                    entry["duration_s"] += c_dur
                    if not cname.startswith("delegate_") and c_start is not None and c_end is not None and c_end > c_start:
                        tool_intervals.append((c_start, c_end))

    tools_s = _merge_intervals(tool_intervals) if tool_intervals else round_tool_fallback_s

    rounded_tools = {
        name: {
            "calls": item["calls"],
            "duration_s": round(item["duration_s"], 3),
            "queue_wait_s": round(item["queue_wait_s"], 3),
        }
        for name, item in sorted(tools_by_name.items(), key=lambda kv: (-kv[1]["duration_s"], kv[0]))
    }

    result: dict[str, Any] = {
        "startup_s": round(startup_s, 3),
        "agent_s": round(agent_s, 3),
        "finalize_s": round(finalize_s, 3),
        "total_s": round(total_s, 3),
        "llm_s": round(llm_s, 3),
        "llm_by_phase": {k: round(v, 3) for k, v in llm_by_phase.items() if v > 0},
        "llm_by_role": {k: round(v, 3) for k, v in llm_by_role.items() if v > 0},
        "tools_s": round(tools_s, 3),
        "queue_wait_s": round(queue_wait_s, 3),
        "tools_by_name": rounded_tools,
    }

    # 3. Optional telemetry span breakdown (--telemetry standard) without requiring telemetry on.
    trace_path = run_dir / "telemetry" / "trace.jsonl"
    if trace_path.is_file():
        env_intervals: list[tuple[float, float]] = []
        perc_intervals: list[tuple[float, float]] = []
        for span in _read_jsonl(trace_path):
            if span.get("kind") != "span":
                continue
            start_ns = _first_int(span.get("start_wall_ns"))
            dur_ns = _first_int(span.get("duration_ns"))
            if not start_ns or not dur_ns:
                continue
            s_sec = start_ns / 1e9
            e_sec = s_sec + dur_ns / 1e9
            name = str(span.get("name") or "")
            attrs = span.get("attributes") if isinstance(span.get("attributes"), dict) else {}
            target = str(attrs.get("url") or attrs.get("path") or "")
            if name == "rpc.client" and "/chat/completions" not in target and "/responses" not in target:
                if "/segment" in target or "sam3" in target:
                    perc_intervals.append((s_sec, e_sec))
                else:
                    env_intervals.append((s_sec, e_sec))
            elif "perception" in name or "sam3" in name or "locate" in name:
                perc_intervals.append((s_sec, e_sec))
        if env_intervals or perc_intervals:
            result["env_rpc_s"] = round(_merge_intervals(env_intervals), 3)
            result["perception_s"] = round(_merge_intervals(perc_intervals), 3)

    return result
