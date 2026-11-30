#!/usr/bin/env python3
"""Offline checks for fine-grained token usage and per-step timing accounting."""

from __future__ import annotations

import asyncio
import io
import json
import os
import sys
import tempfile
import time
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from evoab.agent.act.action.runner import DirectConfig, DirectPolicy
from evoab.agent.act.code.runner import ProgramTools
from evoab.agent.contracts import AgentResult
from evoab.agent.loop import _scoped_compaction
from evoab.apps.workbench import Workbench
from evoab.apps.workbench.cli import main as workbench_main
from evoab.apps.workbench.runs import USAGE_CACHE, collect_usage, summarize_run, usage_totals
from evoab.apps.workbench.trace import _usage as trace_usage, build_trace
from evoab.envs.observation.toolpackage.config import (
    AutoPromptConfig,
    ObservationPipelineConfig,
    TargetsConfig,
)
from evoab.envs.observation.toolpackage.pipeline import ObservationPipeline
from evoab.envs.observation.toolpackage.prompts import resolve_targets, resolve_targets_with_metadata
from evoab.recipe.episodes import SEQUENCE_SUMMARY, run_sequence
from evoab.records.artifacts.records import RunRecord, RunResult
from evoab.records.artifacts.run import build_run_result
from evoab.records.artifacts.trajectory import TRAJECTORY, encode_event
from evoab.records.artifacts.usage import (
    LLM_CALLS_FILE,
    USAGE_KEYS,
    add_usage,
    collect_run_accounting,
    collect_run_timing,
    collect_run_usage,
    empty_usage,
    llm_call_scope,
    normalize_usage,
    record_run_llm_call,
    sum_usages,
)
from evoab.records.events.core import EventBus, ToolExecution
from evoab.runtime.serial import SerialToolExecutor
from evoab.servers.verifier.model import evaluate as evaluate_verifier
from evoab.tools.toolkit import ToolDef, ToolOutput, Toolkit


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def _write_sealed_run(
    run_dir: Path,
    *,
    usage: dict | None = None,
    timing: dict | None = None,
    usage_by_phase: dict | None = None,
    usage_by_role: dict | None = None,
    model: str = "test-model",
    task_success: bool = True,
) -> None:
    summary: dict = {
        "config": {"integration": "calvin", "agent_backend": "native", "model": model, "task": "open_drawer"},
        "elapsed_s": 12.3,
        "agent_finished": True,
        "stop_reason": None,
        "turns_used": 2,
    }
    if usage is not None:
        summary["usage"] = usage
    if timing is not None:
        summary["timing"] = timing
    if usage_by_phase is not None:
        summary["usage_by_phase"] = usage_by_phase
    if usage_by_role is not None:
        summary["usage_by_role"] = usage_by_role
    with (run_dir / TRAJECTORY).open("w", encoding="utf-8") as handle:
        handle.write(encode_event({"type": "run_summary", "event_seq": 1, "timestamp": 100.0, "summary": summary}))
        handle.write(encode_event({
            "type": "SessionClosed", "event_seq": 2, "timestamp": 101.0,
            "task_success": task_success, "accepted": True, "failure_category": None,
        }))


class UsageHelpersTests(unittest.TestCase):
    def test_normalize_and_sum_across_provider_shapes_and_hidden_reasoning(self):
        openai_raw = {
            "prompt_tokens": 1200,
            "completion_tokens": 300,
            "prompt_tokens_details": {"cached_tokens": 400, "cache_write_tokens": 100},
            "completion_tokens_details": {"reasoning_tokens": 120},
            "total_tokens": 1500,
        }
        # nanobot LLMUsage has no .reasoning_tokens attribute; hidden thinking tokens exceed input + output.
        nanobot_hidden = SimpleNamespace(
            input_tokens=500,
            output_tokens=100,
            cache_read_tokens=200,
            cache_write_tokens=50,
            estimated_tokens=0,
            total_tokens=690,
        )
        estimated_obj = SimpleNamespace(
            input_tokens=80,
            output_tokens=20,
            cache_read_tokens=None,
            cache_write_tokens=None,
            estimated_tokens=100,
            total_tokens=100,
        )
        n1 = normalize_usage(openai_raw)
        n2 = normalize_usage(nanobot_hidden)
        n3 = normalize_usage(estimated_obj)
        self.assertEqual(n1, {
            "requests": 1,
            "input_tokens": 1200,
            "cached_input_tokens": 400,
            "cache_write_tokens": 100,
            "uncached_input_tokens": 700,
            "output_tokens": 300,
            "reasoning_tokens": 120,
            "estimated_tokens": 0,
            "total_tokens": 1500,
        })
        self.assertEqual(n2, {
            "requests": 1,
            "input_tokens": 500,
            "cached_input_tokens": 200,
            "cache_write_tokens": 50,
            "uncached_input_tokens": 250,
            "output_tokens": 100,
            "reasoning_tokens": 90,
            "estimated_tokens": 0,
            "total_tokens": 690,
        })
        self.assertEqual(n3["estimated_tokens"], 100)
        self.assertEqual(n3["uncached_input_tokens"], 80)

        total = sum_usages([openai_raw, nanobot_hidden, estimated_obj])
        self.assertEqual(total, {
            "requests": 3,
            "input_tokens": 1780,
            "cached_input_tokens": 600,
            "cache_write_tokens": 150,
            "uncached_input_tokens": 1030,
            "output_tokens": 420,
            "reasoning_tokens": 210,
            "estimated_tokens": 100,
            "total_tokens": 2290,
        })
        # Strictly integer values (never bool) for runs.py _add() compatibility.
        for val in total.values():
            self.assertIs(type(val), int)

        zero = normalize_usage({"requests": 0, "input_tokens": 0, "output_tokens": 0})
        self.assertEqual(zero, empty_usage())
        self.assertEqual(normalize_usage({"input_tokens": True, "output_tokens": False}), empty_usage())

    def test_trace_usage_reads_fine_grained_fields(self):
        parsed = trace_usage({
            "usage": {
                "input_tokens": 100,
                "cached_input_tokens": 20,
                "cache_write_tokens": 10,
                "output_tokens": 50,
                "total_tokens": 175,
            }
        })
        self.assertEqual(parsed, {
            "input": 100,
            "cached": 20,
            "cache_write": 10,
            "uncached": 70,
            "output": 50,
            "reasoning": 25,
            "estimated": 0,
            "total": 175,
        })


class PhysicalLLMCallLedgerTests(unittest.TestCase):
    def test_llm_call_scope_captures_retries_compaction_roles_reviewer_and_excludes_verifier(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run_ledger"
            run_dir.mkdir()

            def _fake_call(
                *,
                inp: int,
                out: int,
                total: int | None = None,
                cache_read: int = 0,
                cache_write: int = 0,
                duration_ms: int = 400,
                started_at_ms: int = 1_700_000_000_000,
                finish_reason: str = "stop",
                error_status_code: int | None = None,
                error_kind: str | None = None,
            ):
                usage = SimpleNamespace(
                    input_tokens=inp,
                    output_tokens=out,
                    total_tokens=total or (inp + out),
                    cache_read_tokens=cache_read,
                    cache_write_tokens=cache_write,
                    estimated_tokens=0,
                    ttft_ms=80,
                    generation_ms=duration_ms - 80,
                )
                return SimpleNamespace(
                    started_at_ms=started_at_ms,
                    duration_ms=duration_ms,
                    provider="openai",
                    model="gpt-test",
                    stream=True,
                    finish_reason=finish_reason,
                    error_status_code=error_status_code,
                    error_kind=error_kind,
                    usage=usage,
                )

            async def _exercise():
                with llm_call_scope(run_dir, role="main", phase="agent", preset="p-main"):
                    # Attempt 1 failed (429 retry), attempt 2 succeeded with hidden reasoning (+40).
                    record_run_llm_call(
                        _fake_call(inp=0, out=0, total=0, duration_ms=150, started_at_ms=1_000_000,
                                   finish_reason="error", error_status_code=429, error_kind="rate_limit")
                    )
                    record_run_llm_call(
                        _fake_call(inp=1000, out=100, total=1140, cache_read=300, cache_write=100,
                                   duration_ms=600, started_at_ms=1_000_200, finish_reason="tool_calls")
                    )
                    # Compaction nested inside main agent scope preserves role="main" and sets phase="compaction".
                    compact_fn = _scoped_compaction(
                        lambda: record_run_llm_call(
                            _fake_call(inp=2000, out=150, total=2150, cache_read=1500,
                                       duration_ms=500, started_at_ms=1_001_000)
                        ),
                        session_dir=run_dir,
                        role="main",
                        preset="p-main",
                    )
                    await compact_fn()

            asyncio.run(_exercise())

            # Also write rounds.jsonl to verify llm_calls.jsonl takes precedence without double counting.
            _write_jsonl(run_dir / "agent" / "rounds.jsonl", [
                {"iteration": 1, "started_at": 1000.0, "finished_at": 1000.9,
                 "usage": {"input_tokens": 1000, "output_tokens": 100, "total_tokens": 1140}},
            ])

            # Delegated role with its own llm_calls.jsonl.
            role_dir = run_dir / "roles" / "001_controller"
            with llm_call_scope(role_dir, role="controller", phase="direct", preset="p-ctrl"):
                record_run_llm_call(
                    _fake_call(inp=400, out=50, total=450, cache_read=100,
                               duration_ms=300, started_at_ms=1_002_000)
                )

            # Reviewer call on root run_dir.
            with llm_call_scope(run_dir, role="reviewer", phase="reviewer", preset="p-rev"):
                record_run_llm_call(
                    _fake_call(inp=600, out=40, total=655, cache_read=200,
                               duration_ms=250, started_at_ms=1_003_000)
                )

            # Post-seal verifier call in llm_calls.jsonl must NOT inflate episode execution usage.
            with llm_call_scope(run_dir, role="verifier", phase="verifier", preset="p-ver"):
                record_run_llm_call(
                    _fake_call(inp=900, out=80, total=980, duration_ms=400, started_at_ms=1_005_000)
                )

            acc = collect_run_accounting(run_dir)
            self.assertEqual(acc["usage"]["requests"], 5)  # 2 agent (incl retry) + 1 compaction + 1 role + 1 reviewer
            self.assertEqual(acc["usage"]["input_tokens"], 1000 + 2000 + 400 + 600)
            self.assertEqual(acc["usage"]["cached_input_tokens"], 300 + 1500 + 100 + 200)
            self.assertEqual(acc["usage"]["cache_write_tokens"], 100)
            self.assertEqual(acc["usage"]["uncached_input_tokens"], (1000 - 400) + (2000 - 1500) + (400 - 100) + (600 - 200))
            self.assertEqual(acc["usage"]["reasoning_tokens"], 40 + 15)
            self.assertEqual(acc["usage"]["total_tokens"], 1140 + 2150 + 450 + 655)

            self.assertEqual(set(acc["usage_by_phase"]), {"agent", "compaction", "direct", "reviewer"})
            self.assertEqual(acc["usage_by_phase"]["agent"]["requests"], 2)
            self.assertEqual(acc["usage_by_phase"]["compaction"]["total_tokens"], 2150)
            self.assertEqual(acc["usage_by_role"]["main"]["total_tokens"], 1140 + 2150)
            self.assertEqual(acc["usage_by_role"]["controller"]["total_tokens"], 450)
            self.assertEqual(acc["usage_by_role"]["reviewer"]["total_tokens"], 655)


class PerStepTimingAndHookTests(unittest.TestCase):
    def test_program_tools_records_duration_and_timing_avoids_nested_double_count(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            images = root / "images"
            images.mkdir()
            tools = ProgramTools(SerialToolExecutor(Toolkit()), cwd=root, env={}, image_dir=images)
            out = tools.call("run_program", {"code": "import time; time.sleep(0.02); print('done')"}).output
            assert out is not None
            self.assertTrue(out.success)
            self.assertGreaterEqual(out.extra["duration_s"], 0.01)

            # Simulate code-mode run_dir where run_program [10.0, 12.0] wraps nested move [10.4, 11.2].
            run_dir = root / "code_run"
            run_dir.mkdir()
            with (run_dir / TRAJECTORY).open("w", encoding="utf-8") as h:
                h.write(encode_event({"type": "SessionOpened", "event_seq": 1, "timestamp": 9.5}))
                h.write(encode_event({"type": "ToolExecution", "event_seq": 2, "timestamp": 10.35,
                                      "execution_id": "e1", "tool_name": "move", "phase": "queued"}))
                h.write(encode_event({"type": "ToolExecution", "event_seq": 3, "timestamp": 10.40,
                                      "execution_id": "e1", "tool_name": "move", "phase": "started"}))
                h.write(encode_event({"type": "ToolExecution", "event_seq": 4, "timestamp": 11.20,
                                      "execution_id": "e1", "tool_name": "move", "phase": "finished", "success": True}))
                h.write(encode_event({"type": "SessionClosed", "event_seq": 5, "timestamp": 12.5,
                                      "task_success": True, "accepted": True}))
            _write_jsonl(run_dir / "agent" / "rounds.jsonl", [{
                "iteration": 1,
                "started_at": 9.6,
                "finished_at": 12.0,
                "timing": {"round_s": 2.4, "llm_s": 0.4, "tool_s": 2.0, "queue_wait_s": 0.05},
                "tool_calls": [{
                    "id": "c1", "name": "run_program", "arguments": {"code": "robot.move()"},
                    "started_at": 10.0, "finished_at": 12.0, "duration_s": 2.0,
                }],
                "usage": {"input_tokens": 300, "output_tokens": 50, "total_tokens": 350},
            }])

            timing = collect_run_timing(
                run_dir, started_at=9.0, agent_started_at=9.5, finalize_started_at=12.1, finished_at=12.5,
            )
            self.assertAlmostEqual(timing["startup_s"], 0.5, places=2)
            self.assertAlmostEqual(timing["agent_s"], 2.6, places=2)
            self.assertAlmostEqual(timing["finalize_s"], 0.4, places=2)
            self.assertAlmostEqual(timing["llm_s"], 0.4, places=2)
            # Merged [10.0, 12.0] and [10.4, 11.2] -> 2.0s (NOT 2.8s!).
            self.assertAlmostEqual(timing["tools_s"], 2.0, places=2)
            self.assertAlmostEqual(timing["queue_wait_s"], 0.05, places=2)
            self.assertAlmostEqual(timing["tools_by_name"]["run_program"]["duration_s"], 2.0, places=2)
            self.assertAlmostEqual(timing["tools_by_name"]["move"]["duration_s"], 0.8, places=2)

            # Trace attaches nested move under run_program as a script call.
            tr = build_trace(run_dir)
            self.assertEqual(len(tr["rounds"]), 1)
            self.assertEqual(tr["rounds"][0]["timing"]["llm_s"], 0.4)
            self.assertEqual(len(tr["calls"]), 1)
            self.assertEqual(tr["calls"][0]["executor"], "script")
            self.assertEqual(len(tr["calls"][0]["nested"]), 1)
            self.assertEqual(tr["calls"][0]["nested"][0]["name"], "move")

    def test_recording_hook_measures_llm_tool_and_queue_wait(self):
        import types
        try:
            from evoab.agent.calls import ImageInbox, RecordingHook, RobotTool
        except ImportError:
            hook_mod = types.ModuleType("nanobot.agent.hook")
            hook_mod.AgentHook = type("AgentHook", (), {"__init__": lambda self, reraise=False: None})
            base_mod = types.ModuleType("nanobot.agent.tools.base")
            base_mod.Tool = type("Tool", (), {})
            base_mod.ToolResult = type("ToolResult", (), {"error": staticmethod(lambda text: text)})
            help_mod = types.ModuleType("nanobot.utils.helpers")
            help_mod.build_image_content_blocks = lambda data, mime, name, label: [{"type": "image", "name": name}]
            with patch.dict(sys.modules, {
                "nanobot": types.ModuleType("nanobot"),
                "nanobot.agent": types.ModuleType("nanobot.agent"),
                "nanobot.agent.hook": hook_mod,
                "nanobot.agent.tools": types.ModuleType("nanobot.agent.tools"),
                "nanobot.agent.tools.base": base_mod,
                "nanobot.utils": types.ModuleType("nanobot.utils"),
                "nanobot.utils.helpers": help_mod,
            }):
                sys.modules.pop("evoab.agent.calls", None)
                from evoab.agent.calls import ImageInbox, RecordingHook, RobotTool
                sys.modules.pop("evoab.agent.calls", None)
        with tempfile.TemporaryDirectory() as tmp:
            hook = RecordingHook(Path(tmp), role="main")
            bus = EventBus()
            bus.subscribe(hook.observe_event)

            tk = Toolkit()
            tk.register_tools([ToolDef(
                name="slow_move",
                spec={"name": "slow_move", "description": "test tool", "input_schema": {"type": "object", "properties": {}}},
                handler=lambda: (time.sleep(0.02), ToolOutput(success=True, extra={"ok": True}))[1],
            )])
            executor = SerialToolExecutor(tk)
            executor.bind_event_bus(bus)
            tool = RobotTool(executor.get_tool_schemas()[0], executor, ImageInbox(), hook=hook)

            async def _sim_round():
                ctx = SimpleNamespace(
                    iteration=1,
                    messages=[{"role": "user", "content": "go"}],
                    response=SimpleNamespace(content="moving", reasoning_content=None, finish_reason="tool_calls"),
                    usage=SimpleNamespace(
                        input_tokens=200, output_tokens=30, total_tokens=245,
                        cache_read_tokens=50, cache_write_tokens=20, estimated_tokens=0,
                    ),
                    tool_calls=[SimpleNamespace(id="tc1", name="slow_move", arguments={})],
                    tool_events=[{"name": "slow_move", "status": "ok"}],
                    stop_reason=None,
                    error=None,
                )
                await hook.before_iteration(ctx)
                await hook.before_model_request()
                await asyncio.sleep(0.015)
                await hook.before_execute_tools(ctx)
                # Inject synthetic 10ms queue wait before started.
                bus.emit(ToolExecution(timestamp_unix_s=100.00, execution_id="q1", tool_name="slow_move", phase="queued", role="main"))
                bus.emit(ToolExecution(timestamp_unix_s=100.01, execution_id="q1", tool_name="slow_move", phase="started", role="main"))
                await tool.execute()
                await hook.after_iteration(ctx)

            asyncio.run(_sim_round())
            rows = [json.loads(line) for line in hook.path.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(rows), 1)
            row = rows[0]
            self.assertGreaterEqual(row["timing"]["llm_s"], 0.01)
            self.assertGreaterEqual(row["timing"]["tool_s"], 0.015)
            self.assertGreaterEqual(row["timing"]["queue_wait_s"], 0.009)
            self.assertEqual(row["usage"]["reasoning_tokens"], 15)
            self.assertEqual(row["usage"]["cache_write_tokens"], 20)
            self.assertGreaterEqual(row["tool_calls"][0]["duration_s"], 0.015)


class PerRunAggregationTests(unittest.TestCase):
    def test_native_agent_mixed_mode_no_double_count_and_invalidates_stale_cache(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "calvin_native_1000_abcd1234"
            run_dir.mkdir()
            _write_jsonl(run_dir / "agent" / "rounds.jsonl", [
                {"iteration": 1, "usage": {"input_tokens": 1000, "cached_input_tokens": 300, "cache_write_tokens": 50,
                                           "output_tokens": 120, "reasoning_tokens": 30, "total_tokens": 1120}},
                {"iteration": 2, "usage": {"input_tokens": 1500, "cached_input_tokens": 800,
                                           "output_tokens": 80, "reasoning_tokens": 10, "total_tokens": 1580}},
            ])
            _write_jsonl(run_dir / "direct" / "calls.jsonl", [
                {"index": 1, "start_step": 0, "tool": "emit_eef_actions", "targets": [[0, 0, 0, 1, 0, 0, 0, 0]], "executed": [{"row": 0, "step": 1}]},
            ])
            # Old cache with schema_version=2 must be invalidated by schema_version=3.
            _write_sealed_run(run_dir, usage=None)
            (run_dir / USAGE_CACHE).write_text(json.dumps({
                "schema_version": 2, "requests": 1, "input_tokens": 100, "total_tokens": 110,
            }), encoding="utf-8")

            totals, by_source = collect_run_usage(run_dir)
            self.assertEqual(list(by_source), ["agent"])
            expected = {
                "requests": 2,
                "input_tokens": 2500,
                "cached_input_tokens": 1100,
                "cache_write_tokens": 50,
                "uncached_input_tokens": 1350,
                "output_tokens": 200,
                "reasoning_tokens": 40,
                "estimated_tokens": 0,
                "total_tokens": 2700,
            }
            self.assertEqual(totals, expected)
            self.assertEqual(collect_usage(run_dir), expected)

            summary = summarize_run(run_dir)
            assert summary is not None
            self.assertEqual(summary["usage"], expected)
            agg = usage_totals([summary])
            self.assertEqual(agg["overall"]["total_tokens"], 2700)
            self.assertEqual(agg["overall"]["cache_write_tokens"], 50)
            self.assertEqual(agg["overall"]["requests"], 2)

    def test_all_sources_and_workbench_cli_show_and_trace(self):
        with tempfile.TemporaryDirectory() as tmp:
            runs_root = Path(tmp)
            run_dir = runs_root / "calvin_native_1000_feedbeef"
            run_dir.mkdir()
            _write_jsonl(run_dir / "agent" / "rounds.jsonl", [
                {
                    "iteration": 1,
                    "started_at": 100.0,
                    "finished_at": 102.0,
                    "timing": {"round_s": 2.0, "llm_s": 0.6, "tool_s": 1.4, "queue_wait_s": 0.05},
                    "input": [{"role": "user", "content": "open drawer"}],
                    "content": "Calling move",
                    "tool_calls": [{"id": "c1", "name": "move", "arguments": {}, "started_at": 100.6, "finished_at": 102.0, "duration_s": 1.4}],
                    "usage": {"input_tokens": 400, "cached_input_tokens": 50, "cache_write_tokens": 25, "output_tokens": 60, "total_tokens": 470},
                },
            ])
            _write_jsonl(run_dir / "roles" / "001_worker" / "agent" / "rounds.jsonl", [
                {"iteration": 1, "usage": {"input_tokens": 200, "output_tokens": 40, "total_tokens": 240}},
            ])
            _write_jsonl(run_dir / "roles" / "002_ctrl" / "direct" / "calls.jsonl", [
                {"index": 1, "attempts": [
                    {"attempt": 1, "latency_s": 0.3, "usage": {"input_tokens": 150, "cached_input_tokens": 25, "output_tokens": 30, "total_tokens": 180}},
                    {"attempt": 2, "latency_s": 0.4, "usage": {"input_tokens": 160, "cached_input_tokens": 25, "output_tokens": 35, "total_tokens": 195}},
                ]},
            ])
            report_dir = run_dir / "roles" / "003_mock"
            report_dir.mkdir(parents=True)
            (report_dir / "report.json").write_text(json.dumps({
                "role": "mock",
                "usage": {"requests": 1, "input_tokens": 100, "output_tokens": 20, "reasoning_tokens": 5, "total_tokens": 120},
            }), encoding="utf-8")
            review_dir = run_dir / "actor_sessions" / "sess1"
            review_dir.mkdir(parents=True)
            (review_dir / "00.review-00.json").write_text(json.dumps({
                "finish_reason": "tool_calls",
                "elapsed_s": 0.5,
                "usage": {"input_tokens": 300, "cached_input_tokens": 100, "output_tokens": 50, "reasoning_tokens": 10, "total_tokens": 350},
            }), encoding="utf-8")
            obs_dir = run_dir / "obs_toolpackage"
            obs_dir.mkdir(parents=True)
            (obs_dir / "targets.json").write_text(json.dumps({
                "prompt_usage": {
                    "strategy": "vlm", "model": "vlm-x", "requests": 1, "elapsed_s": 0.25,
                    "input_tokens": 250, "output_tokens": 45, "total_tokens": 295,
                },
                "targets": [],
            }), encoding="utf-8")

            acc = collect_run_accounting(run_dir)
            timing = collect_run_timing(run_dir, started_at=99.5, agent_started_at=100.0, finalize_started_at=103.0, finished_at=103.2)
            self.assertEqual(set(acc["usage_by_source"]), {"agent", "roles", "reviewer", "obs_prompt"})
            self.assertEqual(acc["usage"]["requests"], 7)
            self.assertEqual(acc["usage"]["cache_write_tokens"], 25)
            self.assertEqual(acc["usage"]["reasoning_tokens"], 10 + 5 + 10)  # 10 inferred in round 1 + 5 mock + 10 reviewer
            self.assertEqual(acc["usage"]["total_tokens"], 470 + 240 + 180 + 195 + 120 + 350 + 295)

            _write_sealed_run(
                run_dir,
                usage=acc["usage"],
                timing=timing,
                usage_by_phase=acc["usage_by_phase"],
                usage_by_role=acc["usage_by_role"],
            )
            bench = Workbench(runs_root)
            found = bench.find_run("feedbeef")
            self.assertEqual(found["timing"]["llm_s"], timing["llm_s"])

            buf = io.StringIO()
            with redirect_stdout(buf):
                rc1 = workbench_main(["runs", "show", "--runs-root", str(runs_root), "feedbeef"])
                rc2 = workbench_main(["runs", "trace", "--runs-root", str(runs_root), "feedbeef"])
            self.assertEqual((rc1, rc2), (0, 0))
            out_text = buf.getvalue()
            self.assertIn("cache_write", out_text)
            self.assertIn("usage_by_phase", out_text)
            self.assertIn("timing", out_text)
            self.assertIn("(llm 0.6s, tool 1.4s)", out_text)

    def test_build_run_result_and_run_result_properties(self):
        args = SimpleNamespace(
            integration="calvin", agent_backend="native", model="preset-a", task="open_drawer",
            instruction="open drawer", max_turns=10, episode_timeout_s=60, reasoning_effort="low",
            telemetry="off",
        )
        outcome = SimpleNamespace(success=True, accepted=True, retryable=False, failure_category=None, metadata={})
        agent_res = AgentResult(success=True, message="done", turns_used=1, usage={"requests": 1, "input_tokens": 10, "output_tokens": 5, "total_tokens": 15})
        usage = normalize_usage(agent_res.usage)
        timing = {"startup_s": 0.1, "agent_s": 0.8, "finalize_s": 0.1, "total_s": 1.0, "llm_s": 0.5, "tools_s": 0.3, "queue_wait_s": 0.0, "tools_by_name": {}}
        rec = build_run_result(
            args, agent_result=agent_res, error_msg=None, elapsed_s=1.0, outcome=outcome,
            usage=usage, usage_by_source={"agent": usage}, usage_by_role={"main": usage},
            usage_by_phase={"agent": usage}, timing=timing,
        )
        self.assertEqual(set(rec["usage"]), set(USAGE_KEYS))
        rr = RunResult(Path("."), rec, 0)
        self.assertEqual(rr.usage["total_tokens"], 15)
        self.assertEqual(rr.timing["llm_s"], 0.5)


class DirectPolicyObsVerifierAndSequenceTests(unittest.TestCase):
    def test_direct_policy_tracks_fine_grained_tokens(self):
        with tempfile.TemporaryDirectory() as tmp:
            from PIL import Image
            from evoab.envs.protocol.contracts import (
                ArmControlCapabilities, ArmDescription, CameraDescription, EnvironmentDescription,
            )
            desc = EnvironmentDescription(
                arms=[ArmDescription(
                    name="arm", control_frame="grasp", grasp_site_description="grasp",
                    rotation_radius_m=0.1, joint_names=["j1", "j2"],
                    control=ArmControlCapabilities(commands=["joints"], gripper="continuous"),
                )],
                cameras=[CameraDescription(name="front", has_depth=False, has_calibration=False)],
                control_frequency_hz=10.0, max_episode_steps=2,
            )
            img = Path(tmp) / "f.png"
            Image.new("RGB", (8, 8)).save(img)

            class _Env:
                def capture(self, req):
                    del req
                    return {
                        "state_version": 0, "captured_at": 1.0,
                        "cameras": {"front": {}},
                        "state": {"native_steps": 0, "ended": False, "arms": {
                            "arm": {"control_pose": {"position": [0, 0, 0], "quaternion": [1, 0, 0, 0]},
                                    "joints": [0.0, 0.0], "gripper": 1.0, "gripper_command": 1.0}
                        }},
                    }

                def step(self, req):
                    del req
                    ep.state.state_version += 1
                    ep.state.native_steps += 1
                    ep.state.ended = True
                    return SimpleNamespace(execution_status="completed", feedback={}, snapshot=None, state=ep.state)

            ep = SimpleNamespace(
                description=SimpleNamespace(environment=desc),
                env=_Env(),
                state=SimpleNamespace(state_version=0, native_steps=0, ended=False),
                latest_snapshot=None,
                image_paths=lambda snap: {"front": str(img)},
                accept_primitive=lambda reply: None,
            )

            class _Model:
                def describe(self):
                    return {"preset": "p", "model": "m"}

                def complete(self, messages, tools=None, tool_choice=None):
                    del messages, tools, tool_choice
                    return SimpleNamespace(
                        content="", reasoning="", finish_reason="tool_calls", error=None,
                        started_at=1.0, latency_s=0.12,
                        tool_calls=[{"name": "emit_joint_actions", "arguments": {"actions": [[0.01, 0.01, 0.0]], "note": "ok"}}],
                        usage={"input_tokens": 500, "cached_input_tokens": 200, "cache_write_tokens": 40,
                               "output_tokens": 60, "reasoning_tokens": 25, "total_tokens": 560},
                    )

            policy = DirectPolicy(
                ep, _Model(), integration="calvin", instruction="test", output_dir=Path(tmp),
                config=DirectConfig(representation="joint_abs", min_horizon=1, max_horizon=2, history_length=1, history_stride=1, max_calls=1),
            )
            outcome = policy.run()
            self.assertEqual(outcome.usage["cache_write_tokens"], 40)
            self.assertEqual(outcome.usage["uncached_input_tokens"], 260)
            totals, by_source = collect_run_usage(Path(tmp))
            self.assertEqual(totals, outcome.usage)
            self.assertEqual(list(by_source), ["direct"])
            timing = collect_run_timing(Path(tmp))
            self.assertAlmostEqual(timing["llm_s"], 0.12, places=2)

    def test_obs_toolpackage_and_verifier_and_sequence_summary(self):
        class _FakeResp:
            def raise_for_status(self):
                return None

            def json(self):
                return {
                    "choices": [{"message": {"content": json.dumps({"targets": [{"label": "cup", "prompt": "blue cup"}]})}}],
                    "usage": {
                        "prompt_tokens": 800,
                        "completion_tokens": 45,
                        "prompt_tokens_details": {"cached_tokens": 120, "cache_write_tokens": 30},
                        "completion_tokens_details": {"reasoning_tokens": 15},
                        "total_tokens": 845,
                    },
                }

        cfg = AutoPromptConfig(
            enabled=True, strategy="vlm", vlm_base_url="http://127.0.0.1:9999/v1",
            vlm_model="vlm-test", vlm_api_key_env="TEST_OBS_VLM_KEY", include_first_frame=False,
        )
        with patch.dict(os.environ, {"TEST_OBS_VLM_KEY": "secret"}), \
             patch("evoab.envs.observation.toolpackage.prompts.httpx.post", return_value=_FakeResp()):
            targets, meta = resolve_targets_with_metadata(
                task="pick_cup", instruction="Pick up the blue cup",
                targets_config=TargetsConfig(), auto_prompt=cfg,
            )
            self.assertEqual([t.prompt for t in targets], ["blue cup"])
            self.assertEqual(meta["cache_write_tokens"], 30)
            self.assertEqual(meta["uncached_input_tokens"], 650)
            self.assertEqual([t.prompt for t in resolve_targets(
                task="pick_cup", instruction="Pick up the blue cup",
                targets_config=TargetsConfig(), auto_prompt=cfg,
            )], ["blue cup"])

            with tempfile.TemporaryDirectory() as tmp:
                run_dir = Path(tmp)
                pipeline = ObservationPipeline(
                    ObservationPipelineConfig(auto_prompt=cfg, plugins=[]),
                    archive_dir=run_dir / "obs_toolpackage",
                    processors=[],
                )
                try:
                    pipeline.ensure_targets("pick_cup", "Pick up the blue cup")
                    pipeline.set_targets([{"label": "mug", "prompt": "blue mug"}])
                finally:
                    pipeline.close()
                totals, _ = collect_run_usage(run_dir)
                self.assertEqual(totals["total_tokens"], 845)
                self.assertEqual(totals["cache_write_tokens"], 30)

        # Verifier batch usage + latency_s
        skipped = evaluate_verifier(
            "verifier-preset", {}, {}, [], [], max_camera_groups=4, images_per_request=12, native_event_seq=1,
        )
        self.assertEqual(skipped["usage"], empty_usage())
        self.assertEqual(skipped["latency_s"], 0.0)

        with tempfile.TemporaryDirectory() as tmp:
            from PIL import Image
            p1, p2 = Path(tmp) / "a.png", Path(tmp) / "b.png"
            Image.new("RGB", (4, 4)).save(p1)
            Image.new("RGB", (4, 4)).save(p2)
            samples = [
                {"event_seq": 2, "snapshot_ref": "s1", "native_step": 0, "image_paths": {"front": p1}},
                {"event_seq": 3, "snapshot_ref": "s2", "native_step": 8, "image_paths": {"front": p2}},
            ]
            replies = iter([
                SimpleNamespace(
                    error=None, latency_s=0.35,
                    content=json.dumps({"observations": "arm moved", "evidence": [2]}),
                    usage={"input_tokens": 900, "cached_input_tokens": 100, "output_tokens": 70, "reasoning_tokens": 20, "total_tokens": 970},
                ),
                SimpleNamespace(
                    error=None, latency_s=0.45,
                    content=json.dumps({"result": "success", "evidence": [2, 3], "failure_reason": "No failure observed.", "lesson": "Completed cleanly."}),
                    usage={"input_tokens": 1100, "cached_input_tokens": 200, "output_tokens": 90, "reasoning_tokens": 30, "total_tokens": 1190},
                ),
            ])

            class _FakeClient:
                model = "vlm-verifier"

                def __init__(self, preset):
                    self.preset = preset

                def complete(self, messages):
                    del messages
                    return next(replies)

                def close(self):
                    return None

            with patch("evoab.servers.verifier.model.ModelClient", _FakeClient):
                verdict = evaluate_verifier(
                    "verifier-preset", {"task": "open_drawer"}, {"task_success": True},
                    [], samples, max_camera_groups=1, images_per_request=1, native_event_seq=10,
                )
            self.assertAlmostEqual(verdict["latency_s"], 0.8, places=2)
            self.assertEqual(verdict["usage"]["total_tokens"], 2160)

        # Multi-episode sequence_summary.json rollup
        with tempfile.TemporaryDirectory() as tmp:
            out_root = Path(tmp) / "runs"
            exp_root = Path(tmp) / "exp"
            out_root.mkdir()
            exp_root.mkdir()
            ep_idx = 0

            def _fake_call(cmd):
                del cmd
                nonlocal ep_idx
                ep_idx += 1
                ep_dir = out_root / f"calvin_native_{1000 + ep_idx}_ep{ep_idx}"
                ep_dir.mkdir()
                _write_sealed_run(
                    ep_dir,
                    usage=normalize_usage({"input_tokens": 300 * ep_idx, "output_tokens": 50, "total_tokens": 300 * ep_idx + 50}),
                    timing={"startup_s": 0.2, "agent_s": 1.5, "finalize_s": 0.1, "total_s": 1.8, "llm_s": 0.6,
                            "tools_s": 0.9, "queue_wait_s": 0.02,
                            "tools_by_name": {"move": {"calls": 2, "duration_s": 0.9, "queue_wait_s": 0.02}}},
                    task_success=(ep_idx == 2),
                )
                return 1 if ep_idx == 1 else 0

            seq_args = SimpleNamespace(
                recipe_id="code_iterate",
                output_dir=str(out_root),
                experience_dir=str(exp_root),
                recipe=SimpleNamespace(loop=SimpleNamespace(episodes=SimpleNamespace(repeat=3, stop_on_success=True))),
            )
            with patch("evoab.recipe.episodes.subprocess.call", side_effect=_fake_call):
                code = run_sequence(["run", "--benchmark", "calvin"], seq_args)
            self.assertEqual(code, 0)
            seq = json.loads((exp_root / SEQUENCE_SUMMARY).read_text(encoding="utf-8"))
            self.assertTrue((out_root / SEQUENCE_SUMMARY).is_file())
            self.assertEqual(seq["episodes_run"], 2)  # stopped early on episode 2 success
            self.assertEqual(seq["success_count"], 1)
            self.assertEqual(seq["usage"]["requests"], 2)
            self.assertEqual(seq["usage"]["total_tokens"], 350 + 650)
            self.assertAlmostEqual(seq["timing"]["llm_s"], 1.2, places=2)
            self.assertEqual(seq["timing"]["tools_by_name"]["move"]["calls"], 4)


class SessionFinalizeUsageAndTimingTests(unittest.TestCase):
    def test_session_finalize_persists_entry_delegated_usage_and_sdk_tool_timing(self):
        from scripts.validation.recipe_composition import assembled, config, delegation_recipe
        from evoab.agent.loop import NativeAgent
        from evoab.records.events.subscribers import EventJsonlSubscriber
        from evoab.runtime import connect_execution_events
        from evoab.session import Session
        from evoab.tools.client import ToolClient

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run_dir = root / "run_001"
            recipe_path = root / "delegation.yaml"
            recipe_path.write_text(json.dumps(delegation_recipe().model_dump(mode="json")), encoding="utf-8")

            def fake_run_direct(agent, *, episode, integration, instruction, session_dir):
                del episode, integration, instruction
                self.assertEqual(agent.role, "controller")
                _write_jsonl(Path(session_dir) / "direct" / "calls.jsonl", [
                    {"index": 1, "attempts": [
                        {"attempt": 1, "latency_s": 0.25,
                         "usage": {"input_tokens": 300, "cached_input_tokens": 50, "output_tokens": 40, "reasoning_tokens": 10, "total_tokens": 340}},
                    ]},
                ])
                return AgentResult(
                    success=True, message="moved", turns_used=1, steps_used=1,
                    usage={"requests": 1, "input_tokens": 300, "cached_input_tokens": 50, "output_tokens": 40, "reasoning_tokens": 10, "total_tokens": 340},
                )

            with assembled(config(recipe=str(recipe_path)), run_dir) as (assembly, *_), \
                    patch.object(NativeAgent, "run_direct", fake_run_direct), \
                    patch.object(NativeAgent, "validate_config", classmethod(lambda cls, args, explicit: None)):
                args = assembly.integration_session.args
                args.agent_backend, args.model = "native", "preset-a"
                session = Session._from_resolved(args)
                session._assembly = assembly
                session._ready_at = session._started + 0.05
                session._subscriptions.add(EventJsonlSubscriber(assembly.session_dir, artifacts=assembly.artifacts))
                assembly.toolkit.set_event_bus(session.events)
                connect_execution_events(assembly.executor, session.events)
                session._tools = ToolClient(assembly.executor, session._require_active)

                # Exercise a direct Python SDK tool call on the session as well!
                tool_names = assembly.toolkit.get_tool_names()
                if "get_robot_status" in tool_names:
                    session.tools.call("get_robot_status")

                _write_jsonl(assembly.session_dir / "agent" / "rounds.jsonl", [
                    {"iteration": 1, "started_at": 100.0, "finished_at": 100.5,
                     "timing": {"round_s": 0.5, "llm_s": 0.3, "tool_s": 0.2, "queue_wait_s": 0.0},
                     "usage": {"input_tokens": 700, "cached_input_tokens": 100, "cache_write_tokens": 20,
                               "output_tokens": 80, "reasoning_tokens": 20, "total_tokens": 780}},
                ])
                role_report = session._run_role("controller", "reach cup")
                self.assertEqual(role_report["usage"]["total_tokens"], 340)
                self.assertIn("timing", role_report)
                session._agent_result = AgentResult(success=True, message="done", turns_used=1)
                result = session.finish()
                assert result is not None
                self.assertEqual(result.usage["total_tokens"], 1120)
                self.assertEqual(result.usage["cache_write_tokens"], 20)
                self.assertEqual(result.record["usage_by_role"]["planner"]["total_tokens"], 780)
                self.assertEqual(result.record["usage_by_role"]["controller"]["total_tokens"], 340)
                self.assertEqual(result.record["usage_by_phase"]["agent"]["total_tokens"], 780)
                self.assertEqual(result.record["usage_by_phase"]["direct"]["total_tokens"], 340)
                self.assertGreaterEqual(result.timing["llm_s"], 0.5)
                if "get_robot_status" in tool_names:
                    self.assertIn("get_robot_status", result.timing["tools_by_name"])
                reopened = RunRecord.open(assembly.session_dir)
                self.assertEqual(reopened.result["timing"], result.timing)

    def test_legacy_q0_with_obs_rule_and_malformed_artifacts_and_vlm_hybrid_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "legacy_q0"
            meta_path = run_dir / "q0" / "sessions" / "s1" / "api" / "r1" / "attempt_0" / "meta.json"
            meta_path.parent.mkdir(parents=True)
            meta_path.write_text(json.dumps({
                "usage": {"prompt_tokens": 400, "completion_tokens": 50, "total_tokens": 450},
            }), encoding="utf-8")
            obs_dir = run_dir / "obs_toolpackage"
            obs_dir.mkdir()
            (obs_dir / "targets.json").write_text(json.dumps({
                "prompt_usage": {"strategy": "rule", **empty_usage()}, "targets": [],
            }), encoding="utf-8")
            self.assertEqual(collect_usage(run_dir)["total_tokens"], 450)
            self.assertEqual(collect_usage(run_dir)["requests"], 1)

            _write_jsonl(run_dir / "direct" / "calls.jsonl", [{"index": 1, "attempts": 123}])
            totals, _ = collect_run_usage(run_dir)
            self.assertEqual(totals, empty_usage())

        class _BadJsonResp:
            def raise_for_status(self):
                return None

            def json(self):
                return {
                    "choices": [{"message": {"content": "not-json"}}],
                    "usage": {"prompt_tokens": 310, "completion_tokens": 12, "total_tokens": 322},
                }

        cfg = AutoPromptConfig(
            enabled=True, strategy="hybrid", vlm_base_url="http://127.0.0.1:9999/v1",
            vlm_model="vlm-test", vlm_api_key_env="TEST_OBS_VLM_KEY", include_first_frame=False,
        )
        with patch.dict(os.environ, {"TEST_OBS_VLM_KEY": "secret"}), \
             patch("evoab.envs.observation.toolpackage.prompts.httpx.post", return_value=_BadJsonResp()):
            targets, meta = resolve_targets_with_metadata(
                task="pick_cup", instruction="Pick up the blue cup",
                targets_config=TargetsConfig(), auto_prompt=cfg,
            )
            self.assertTrue(any("blue cup" in t.prompt for t in targets))
            self.assertEqual(meta["strategy"], "hybrid_rule_fallback")
            self.assertEqual(meta["requests"], 1)
            self.assertEqual(meta["total_tokens"], 322)

            # Strict strategy="vlm" preserves spent usage in pipeline & targets.json while keeping _targets=None for retry.
            strict_cfg = AutoPromptConfig(
                enabled=True, strategy="vlm", vlm_base_url="http://127.0.0.1:9999/v1",
                vlm_model="vlm-test", vlm_api_key_env="TEST_OBS_VLM_KEY", include_first_frame=False,
            )
            with tempfile.TemporaryDirectory() as tmp2:
                strict_dir = Path(tmp2)
                pipeline = ObservationPipeline(
                    ObservationPipelineConfig(auto_prompt=strict_cfg, plugins=[]),
                    archive_dir=strict_dir / "obs_toolpackage",
                    processors=[],
                )
                try:
                    with self.assertRaises(ValueError):
                        pipeline.ensure_targets("pick_cup", "Pick up the blue cup")
                    self.assertFalse(pipeline.status()["targets_resolved"])
                    self.assertEqual(pipeline.status()["prompt_usage"]["total_tokens"], 322)
                    totals, _ = collect_run_usage(strict_dir)
                    self.assertEqual(totals["total_tokens"], 322)
                    self.assertEqual(totals["requests"], 1)
                finally:
                    pipeline.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
