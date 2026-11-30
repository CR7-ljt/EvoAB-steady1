"""One read-only queue scan for the review station's periodic job."""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from merge_policy import REPO, REVIEWER, REVIEW_PREFIX, gh, pages


def accepted_review(number, head):
    reviews = pages(f"pulls/{number}/reviews?per_page=100")
    for review in reversed(reviews):
        lines = (review.get("body") or "").splitlines()
        if (review["commit_id"] != head or str(review["user"]["id"]) != REVIEWER
                or len(lines) < 3 or not lines[0].startswith(REVIEW_PREFIX)):
            continue
        if review["state"] == "DISMISSED":
            return None
        return lines[:2]
    return None


def scan(state_path):
    now = int(time.time())
    previous = json.loads(state_path.read_text()) if state_path.exists() else None
    main = gh("api", f"repos/{REPO}/git/ref/heads/main")["object"]["sha"]
    pulls = pages("pulls?state=open&base=main&per_page=100")
    current = {}
    for pr in pulls:
        if pr["draft"] or any(label["name"] == "do-not-merge" for label in pr["labels"]):
            continue
        number, head = str(pr["number"]), pr["head"]["sha"]
        old = (previous or {}).get(number, {})
        item = {"head": head, "base": main}
        current[number] = item
        # Start with future PRs and revisions. A draft becoming ready also enters.
        if previous is None or (old.get("baseline") and old["head"] == head):
            item["baseline"] = True
            continue
        if old.get("head") == head:
            if old.get("done") and (old.get("done") != "routine-fix" or old["base"] == main):
                current[number] = old
                continue
            if old.get("base") == main and now - old.get("notified", 0) < 600:
                current[number] = old
                continue
        receipt = accepted_review(number, head)
        if receipt:
            verdict = receipt[0][len(REVIEW_PREFIX):]
            if verdict in {"owner-required", "changes-requested"} or (
                verdict == "routine-fix" and receipt[1] == "Reviewed base: " + main
            ):
                item["done"] = verdict
                continue
        subprocess.run(["stillfail-job", "notify",
                        f"Review {REPO} PR #{number}, head {head}, main {main}. "
                        "Use the station PR review instructions in trusted main AGENTS.md. "
                        "Post the exact-head COMMENT verdict with rationale on the PR. "
                        "Dispatch merge-approved.yml on main for routine-fix."], check=True)
        item["notified"] = now
    temp = state_path.with_suffix(".tmp")
    temp.write_text(json.dumps(current))
    os.replace(temp, state_path)


if __name__ == "__main__":
    scan(Path(sys.argv[1]))
