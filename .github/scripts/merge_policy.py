"""Select a reviewed PR head. Run only from the trusted default-branch checkout."""
import json
import os
import subprocess
import sys
from pathlib import PurePosixPath
from urllib.parse import urlencode, urlsplit

REPO = os.environ["GITHUB_REPOSITORY"]
CODERABBIT_APP = 347564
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
    if any(part.startswith(".") for part in path.parts):
        return False
    if path.name.lower() in {"agents.md", "claude.md", "security.md", "skill.md"}:
        return False
    if path.parts[0] == "docs":
        return path.suffix == ".md" and not name.startswith("docs/agent_skills/")
    if path.parts[0] != "evoab" or path.suffix not in {".py", ".js", ".css", ".html"}:
        return False
    return not name.startswith(("evoab/embody/", "evoab/envs/r1_lite", "evoab/envs/docker/",
                                "evoab/envs/protocol/", "evoab/tools/gripper/", "evoab/runtime/",
                                "evoab/servers/", "evoab/resources/", "evoab/agent/act/"))


def check_for_pr(run, number):
    # Fork check runs can have an empty pull_requests array. In that case use
    # only an explicit provider link identifying this repository and PR.
    refs = run.get("pull_requests", [])
    if len(refs) == 1:
        ref = refs[0]
        return (ref["number"] == number and ref["base"]["ref"] == "main"
                and str(ref["base"]["repo"]["id"]) == os.environ["GITHUB_REPOSITORY_ID"])
    url = urlsplit(run.get("details_url") or "")
    return (url.scheme == "https" and url.netloc == "app.coderabbit.ai"
            and url.path == f"/change-stack/{REPO}/pull/{number}")


def routine_check(number, head):
    # Pin the provider-generated identity observed during setup. The display
    # title is not an identity; nested checks can choose the same title.
    name = os.environ.get("ROUTINE_CHECK_NAME", "")
    if not name.startswith("CodeRabbit / "):
        return False
    query = urlencode({"app_id": CODERABBIT_APP, "check_name": name, "filter": "latest",
                       "per_page": 100})
    result = gh("api", "--paginate", "--slurp", f"repos/{REPO}/commits/{head}/check-runs?{query}")
    matches = [run for page in result for run in page["check_runs"]
               if run["app"]["id"] == CODERABBIT_APP and run["name"] == name
               and run["head_sha"] == head and check_for_pr(run, number)]
    if len(matches) != 1:
        return False
    run = matches[0]
    if run["status"] != "completed" or run["conclusion"] != "success":
        return False
    events = pages(f"issues/{number}/timeline?per_page=100")
    return not any(e["event"] == "base_ref_changed" and e["created_at"] >= run["started_at"]
                   for e in events)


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
    if not routine_check(number, head):
        return ""
    base = gh("api", f"repos/{REPO}/git/ref/heads/main")["object"]["sha"]
    comparison = gh("api", f"repos/{REPO}/compare/{base}...{head}?per_page=1")
    files = comparison["files"]
    # GitHub returns at most 300 files. A possibly truncated diff needs people.
    if (comparison["status"] != "ahead" or not files or len(files) >= 300
            or len(files) != pr["changedFiles"]):
        return ""
    if any(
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
