"""Select a reviewed PR head. Run only from the trusted default-branch checkout."""
import json
import os
import subprocess
import sys
from pathlib import PurePosixPath

REPO = os.environ["GITHUB_REPOSITORY"]
REVIEWER = os.environ["EVOAB_REVIEWER_ID"]
REVIEW_PREFIX = "EvoAB agent review: "
REQUIRED = {
    "build", "install (macos-15, 3.12, pip)", "install (ubuntu-latest, 3.11, pip)",
    "install (ubuntu-latest, 3.12, pip)", "install (ubuntu-latest, 3.12, uv)",
}


def gh(*args):
    return json.loads(subprocess.check_output(["gh", *args], text=True))


def pages(endpoint):
    return [row for page in gh("api", "--paginate", "--slurp", f"repos/{REPO}/{endpoint}")
            for row in page]


def routine_path(name):
    path = PurePosixPath(name)
    if name in {"README.md", "CHANGELOG.md"}:
        return True
    if path.name.lower() in {"agents.md", "claude.md", "security.md", "skill.md"}:
        return False
    if path.parts[0] == "docs":
        return path.suffix == ".md" and not name.startswith("docs/agent_skills/")
    if path.parts[0] != "evoab" or path.suffix not in {".py", ".js", ".css", ".html"}:
        return False
    return not name.startswith(("evoab/embody/", "evoab/envs/r1_lite", "evoab/envs/docker/",
                                "evoab/envs/protocol/", "evoab/tools/gripper/", "evoab/runtime/",
                                "evoab/servers/", "evoab/resources/", "evoab/agent/act/"))


def agent_approved(reviews, head, base):
    # Ignore quoted markers, issue comments and other identities. The newest
    # signed verdict supersedes earlier ones, including a dismissed decision.
    decisions = [r for r in reviews if str(r["user"]["id"]) == REVIEWER
                 and (r.get("body") or "").startswith(REVIEW_PREFIX)]
    if not decisions:
        return False
    review = decisions[-1]
    lines = review["body"].splitlines()
    return (review["state"] == "COMMENTED" and review["commit_id"] == head
            and lines[:2] == [REVIEW_PREFIX + "routine-fix", "Reviewed base: " + base]
            and bool("\n".join(lines[2:]).strip()))


def eligible_head(number, *, scan=False):
    fields = ("state,isDraft,baseRefName,headRefOid,labels,reviewDecision,"
              "mergeable,mergeStateStatus,changedFiles")
    pr = gh("pr", "view", str(number), "-R", REPO, "--json", fields)
    if (pr["state"] != "OPEN" or pr["isDraft"] or pr["baseRefName"] != "main"
            or pr["mergeable"] != "MERGEABLE"
            or any(label["name"] == "do-not-merge" for label in pr["labels"])):
        return ""
    head = pr["headRefOid"]
    if pr["reviewDecision"] == "APPROVED":
        if scan or pr["mergeStateStatus"] == "CLEAN":
            return head
        # Only designated mergers can update main. Read the review decision
        # above without bypass rights, then check readiness as the actual merger.
        if pr["mergeStateStatus"] == "BLOCKED" and os.environ.get("MERGE_TOKEN"):
            status = subprocess.check_output(
                ["gh", "pr", "view", str(number), "-R", REPO, "--json", "mergeStateStatus"],
                env={**os.environ, "GH_TOKEN": os.environ["MERGE_TOKEN"]}, text=True)
            if json.loads(status)["mergeStateStatus"] == "CLEAN":
                return head
        return ""
    if (pr["reviewDecision"] != "REVIEW_REQUIRED"
            or pr["mergeStateStatus"] not in {"BLOCKED", "CLEAN"}):
        return ""
    reviews = pages(f"pulls/{number}/reviews?per_page=100")
    base = gh("api", f"repos/{REPO}/git/ref/heads/main")["object"]["sha"]
    if not agent_approved(reviews, head, base):
        return ""
    files = pages(f"pulls/{number}/files?per_page=100")
    if not files or len(files) != pr["changedFiles"] or any(
        not routine_path(file["filename"]) or not routine_path(file.get("previous_filename", file["filename"]))
        for file in files
    ):
        return ""
    # Require successful checks, including any checks added to main's rules.
    result = subprocess.run(["gh", "pr", "checks", str(number), "-R", REPO, "--required",
                             "--json", "name,state"], text=True, stdout=subprocess.PIPE)
    if result.returncode:
        return ""
    checks = json.loads(result.stdout)
    return head if (REQUIRED <= {c["name"] for c in checks}
                    and all(c["state"] == "SUCCESS" for c in checks)) else ""


if __name__ == "__main__":
    if sys.argv[1] == "scan":
        pulls = pages("pulls?state=open&base=main&per_page=100")
        print(json.dumps([p["number"] for p in pulls if not p["draft"] and eligible_head(p["number"], scan=True)]))
    else:
        print(eligible_head(int(sys.argv[1])))
