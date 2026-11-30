"""Import archived run accounting into llm_calls.jsonl once, without changing sealed records."""

import argparse
import fcntl
import gzip
import json
from pathlib import Path

from evoab.records.artifacts.trajectory import read_run_records
from evoab.records.artifacts.usage import LLM_CALLS_FILE, normalize_usage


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
    with (directory / LLM_CALLS_FILE).open("a+b") as ledger:
        fcntl.flock(ledger, fcntl.LOCK_EX)
        ledger.seek(0)
        existing = [json.loads(line) for line in ledger if line.strip()]
        covered = {row.get("phase") for row in existing}
        primary = any(row.get("phase") != "verifier" for row in existing)
        rows = [{**row, "origin": "archived"} for row in candidates if row["phase"] not in covered
                and (row["phase"] == "verifier" or not primary)]
        start = ledger.tell()
        try:
            ledger.write(b"".join((json.dumps(row) + "\n").encode() for row in rows))
            ledger.flush()
        except OSError:
            ledger.truncate(start)
            raise
        return len(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path)
    for run_dir in parser.parse_args().runs:
        print(f"{run_dir}: imported {migrate(run_dir)} accounting records")
