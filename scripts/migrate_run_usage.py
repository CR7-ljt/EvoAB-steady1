"""Import archived run accounting into llm_calls.jsonl once, without changing sealed records."""

import argparse
import fcntl
import gzip
import json
from collections import defaultdict
from pathlib import Path

from evoab.records.artifacts.trajectory import read_run_records
from evoab.records.artifacts.usage import (
    LLM_CALLS_FILE, append_call_lines, empty_usage, normalize_usage, open_call_ledger, sum_usages,
)


def archived_usage(directory):
    summary = read_run_records(directory).result or {}
    buckets = dict(summary.get("usage_by_source") or {})
    if not buckets and summary.get("usage", {}).get("requests"):
        buckets["unattributed"] = summary["usage"]
    verification = (summary.get("verification") or {}).get("usage")
    if verification and verification.get("requests"):
        buckets["verifier"] = verification
    for source, raw in buckets.items():
        usage = normalize_usage(raw)
        if usage["requests"]:
            yield {"phase": source, "role": "unattributed", "usage": usage}
    if any(buckets.get(source, {}).get("requests") for source in ("agent", "direct", "unattributed")):
        return
    # Q0 recorded actual attempts before the built-in agent wrote sealed totals.
    attempts = sorted(directory.glob("q0/sessions/*/api/*/attempt_*/meta.json"))
    if attempts:
        for path in attempts:
            attempt = json.loads(path.read_text(encoding="utf-8"))
            if attempt.get("usage"):
                yield {"phase": "agent", "role": "unattributed", "model": attempt.get("model"),
                       "usage": normalize_usage(attempt["usage"], requests=1)}
    else:
        for path in sorted(directory.glob("*_responses/exchange_*/response.body.gz")):
            with gzip.open(path, "rt", errors="replace") as body:
                text = body.read()
            try:
                usage = json.loads(text).get("usage") or {}
            except ValueError:
                usage = {}
                for line in text.splitlines():
                    if line.startswith("data:") and '"usage"' in line:
                        event = json.loads(line.removeprefix("data:"))
                        usage = event.get("usage") or (event.get("response") or {}).get("usage") or usage
            yield {"phase": "agent", "role": "unattributed", "usage": normalize_usage(usage, requests=1)}


def migrate(directory: Path) -> int:
    candidates = list(archived_usage(directory))
    if not candidates:
        return 0
    by_phase = defaultdict(list)
    for row in candidates:
        by_phase[row["phase"]].append(row)
    with open_call_ledger(directory / LLM_CALLS_FILE, "a+b", buffering=0) as ledger:
        fcntl.flock(ledger, fcntl.LOCK_EX)
        ledger.seek(0)
        existing = [json.loads(line) for line in ledger if line.strip()]
        rows = []
        for phase, archived in by_phase.items():
            covered = []
            for row in existing:
                source = "roles" if row.get("role_run") else row.get("phase")
                if source == "compaction":
                    source = "agent"
                if source == phase or (phase == "unattributed" and source != "verifier"):
                    covered.append(row)
            if not covered:
                rows.extend({**row, "origin": "archived"} for row in archived)
                continue
            known = sum_usages(row["usage"] for row in covered)
            original = sum_usages(row["usage"] for row in archived)
            delta = {key: value - known[key] for key, value in original.items()}
            if all(value <= 0 for value in delta.values()):
                continue
            # Restore only the missing share of a sealed total. Incompatible totals cannot be combined.
            if delta["requests"] > 0 and all(value >= 0 for value in delta.values()) and normalize_usage(delta) == delta:
                rows.append({"phase": phase, "role": "unattributed", "origin": "archived", "usage": delta})
            elif not any(row.get("accounting_complete") is False for row in covered):
                rows.append({"phase": phase, "role": "unattributed", "origin": "archived",
                             "usage": empty_usage(), "accounting_complete": False})
        append_call_lines(ledger, b"".join((json.dumps(row) + "\n").encode() for row in rows))
        return len(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path)
    for run_dir in parser.parse_args().runs:
        print(f"{run_dir}: imported {migrate(run_dir)} accounting records")
