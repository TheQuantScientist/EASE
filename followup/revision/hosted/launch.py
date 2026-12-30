"""Launch the real workload experiment on isolated refs of the authorized pilot repository."""

import argparse
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
import gzip
import json
import os
from pathlib import Path
import random
import subprocess
import time
import urllib.error
import urllib.request

from followup.hosted.client import GitHub, NoRedirectAuth, clock_offset
from live_inputs import PACKAGES

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
CASES = ("black-04", "black-05", "tqdm-01", "tqdm-02", "tqdm-03", "pysnooper-03")
ARMS = ("complete-a", "complete-b", "native", "quota")
INCUMBENT = {"complete-a": "trial/october25-06-complete", "complete-b": "trial/october25-06-complete",
             "native": "trial/october25-06-failfast", "quota": "trial/icse24-05-quota"}
GENERAL = "pytest iniconfig packaging pluggy exceptiongroup tomli typing-extensions setuptools"
DEPS = {
    "black": "appdirs attrs click toml pathspec regex typed-ast mypy-extensions",
    "tqdm": "nose six decorator more-itertools",
    "pysnooper": "python-toolbox six decorator future",
}


class AuthorizedGitHub(GitHub):
    def __init__(self, executable, repository):
        self.repo = f"/repos/{repository}"
        token = subprocess.run([executable, "auth", "token", "--hostname", "github.com"],
                               capture_output=True, text=True, check=True)
        self.token = token.stdout.strip()
        self.etags = {}
        self.opener = urllib.request.build_opener(NoRedirectAuth)


def workload_specs():
    manifest = json.loads((ROOT / "live-inputs.json").read_text(encoding="utf-8"))
    sources = {item["url"]: item for item in manifest["inventory"]}
    cases = {}
    for case in manifest["cases"]:
        if case["id"] not in CASES:
            continue
        assets = {key: sources[f"https://codeload.github.com/{case['upstream']}/zip/{case[key]}"]
                  for key in ("buggy", "fixed")}
        packages = GENERAL.split() + DEPS[case["project"].casefold()].split()
        cases[case["id"]] = {"id": case["id"], "project": case["project"], "upstream": case["upstream"],
                             "selector": case["selectors"][0], "sources": assets,
                             "packages": [f"{name}=={PACKAGES[name]}" for name in packages]}
    assert set(cases) == set(CASES)
    return cases


def git_base(gh, branch, files):
    head = gh("GET", f"{gh.repo}/git/ref/heads/{branch}")["object"]["sha"]
    tree = gh("GET", f"{gh.repo}/git/commits/{head}")["tree"]["sha"]
    return head, tree, files


def configure(gh, incumbent):
    repository = gh("GET", gh.repo)
    if not repository["private"] or not repository["permissions"]["push"]:
        raise RuntimeError("The pilot must be private and writable")
    local = {"ease-live/worker.py": HERE / "worker.py", "ease-live/pytest_worker.py": ROOT / "live_worker.py"}
    if incumbent:
        local["agent.py"] = HERE / "incumbent_agent.py"
        files = {remote: source.read_text(encoding="utf-8-sig") for remote, source in local.items()}
        return {arm: git_base(gh, branch, files) for arm, branch in INCUMBENT.items()}
    local[".github/workflows/ease-real-workload.yml"] = HERE / "workflow.yml"
    files = {remote: source.read_text(encoding="utf-8-sig") for remote, source in local.items()}
    base = git_base(gh, repository["default_branch"], files)
    return {arm: base for arm in ARMS}


def launch(gh, base, name, trial, incumbent):
    head, tree, static_files = base[trial["arm"]]
    branch = f"trial/ease-live-{name}" if incumbent else f"ease-live/{name}"
    try:
        reference = gh("GET", f"{gh.repo}/git/ref/heads/{branch}")
    except RuntimeError as error:
        if "404" not in str(error):
            raise
    else:
        return reference["object"]["sha"]
    files = {**static_files, "ease-live/trial.json": json.dumps(trial, indent=2)}
    new = gh("POST", f"{gh.repo}/git/trees", {"base_tree": tree, "tree": [
        {"path": path, "mode": "100644", "type": "blob", "content": data}
        for path, data in files.items()]})["sha"]
    sha = gh("POST", f"{gh.repo}/git/commits", {"message": f"EASE live experiment {name}",
                                           "tree": new, "parents": [head]})["sha"]
    gh("POST", f"{gh.repo}/git/refs", {"ref": f"refs/heads/{branch}", "sha": sha})
    return sha


def capture(gh, base, name, trial, incumbent):
    sha = launch(gh, base, name, trial, incumbent)
    path = ".github/workflows/pilot.yml" if incumbent else ".github/workflows/ease-real-workload.yml"
    result = {"trial": name, "arm": trial["arm"], "case": trial["case"]["id"],
              "block": trial["block"], "spec": trial, "sha": sha, "client_checks": [], "checks": []}
    print(f"launched {name} {sha[:9]}", flush=True)
    deadline = time.monotonic() + 1200
    seen = set()
    run = None
    while time.monotonic() < deadline:
        checks = gh("GET", f"{gh.repo}/commits/{sha}/check-runs?filter=all&per_page=100")["check_runs"]
        for c in checks:
            if c["id"] in seen or not c["name"].startswith("ease-live-"):
                continue
            seen.add(c["id"])
            result["client_checks"].append({"id": c["id"], "name": c["name"], "seen_at": time.time()})
        runs = gh("GET", f"{gh.repo}/actions/runs?head_sha={sha}")["workflow_runs"]
        matching = [r for r in runs if r["path"].split("@")[0] == path]
        if matching:
            run = matching[0]
            if run["status"] == "completed":
                break
        time.sleep(2.0)
    result["run"] = ({k: run[k] for k in ("id", "status", "conclusion", "html_url", "run_attempt",
                                          "created_at", "updated_at")} if run else None)
    if run:
        jobs = gh("GET", f"{gh.repo}/actions/runs/{run['id']}/jobs?per_page=100")["jobs"]
        if incumbent:
            for job in jobs:
                if job["name"].startswith("test ("):
                    lane = int(job["name"].removeprefix("test (").removesuffix(")"))
                    job["name"] = "quota-coordinator" if lane == 6 else f"workload-{lane}"
        result["jobs"] = [job for job in jobs if job["name"].startswith(("workload-", "quota-coordinator"))]
    latest = gh("GET", f"{gh.repo}/commits/{sha}/check-runs?filter=all&per_page=100")["check_runs"]
    for check in latest:
        if check["name"].startswith("ease-live-"):
            result["checks"].append({"id": check["id"], "name": check["name"],
                                     "created_at": check["started_at"], "conclusion": check["conclusion"],
                                     "data": json.loads(check["output"]["text"])})
    result["native_cancellation_logs"] = {}
    if trial["arm"] == "native":
        for job in result.get("jobs", []):
            if job["conclusion"] != "cancelled" or not job["name"].startswith("workload-"):
                continue
            entry = {"events": []}
            try:
                content = gh("GET", f"{gh.repo}/actions/jobs/{job['id']}/logs", raw=True).decode("utf-8", "replace")
                for line in content.splitlines():
                    if " EASE {" in line:
                        record = json.loads(line.split(" EASE ", 1)[1])
                        if record["event"] in ("test_start", "native_signal"):
                            entry["events"].append(record)
            except (RuntimeError, ValueError, OSError) as error:
                entry["log_available"] = False
                entry["error"] = str(error)
            else:
                entry["log_available"] = True
            result["native_cancellation_logs"][job["name"]] = entry
    return result


def schedule(specs, phase, blocks, attempt=""):
    if phase == "preflight":
        plan = [("black-04", 0, "native"), ("tqdm-02", 0, "quota"),
                ("pysnooper-03", 0, "complete-a"), ("black-05", 0, "complete-a"),
                ("tqdm-01", 0, "complete-a"), ("tqdm-03", 0, "complete-a")]
    else:
        blocks_to_run = [(case, block) for case in CASES for block in range(blocks)]
        rng = random.Random(687237)
        rng.shuffle(blocks_to_run)
        plan = [(case, block, arm) for case, block in blocks_to_run for arm in rng.sample(ARMS, len(ARMS))]
    for case, block, arm in plan:
        name = f"{arm}-{phase}{attempt}-{case}-{block:02}"
        yield name, {"arm": arm, "case": specs[case], "block": block,
                     "seed": f"ease-workload-687237-{case}-{block}"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("preflight", "confirmatory"))
    parser.add_argument("--blocks", type=int, default=3)
    parser.add_argument("--concurrency", type=int, choices=(1, 2, 3), default=3)
    parser.add_argument("--repo", required=True, help="Private sandbox repository as owner/name")
    parser.add_argument("--cli", default=os.environ.get("EASE_GH", "gh"))
    parser.add_argument("--reuse-existing", action="store_true")
    parser.add_argument("--attempt", default="")
    args = parser.parse_args()
    if not 1 <= args.blocks <= 3:
        parser.error("--blocks must be between 1 and 3")
    specs = workload_specs()
    mode = "-incumbent" if args.reuse_existing else ""
    output = HERE / f"{args.phase}{mode}{args.attempt}.jsonl.gz"
    completed = set()
    if output.exists():
        with gzip.open(output, "rt", encoding="utf-8") as stream:
            completed = {record["trial"] for line in stream if (record := json.loads(line))
                         .get("run") and record["run"]["status"] == "completed"}
    gh = AuthorizedGitHub(args.cli, args.repo)
    base = configure(gh, args.reuse_existing)
    before = clock_offset()

    def one(name, trial):
        try:
            return capture(AuthorizedGitHub(args.cli, args.repo), base, name, trial, args.reuse_existing)
        except (RuntimeError, OSError, ValueError, KeyError, subprocess.SubprocessError) as error:
            return {"trial": name, "case": trial["case"]["id"], "block": trial["block"],
                    "arm": trial["arm"], "error": str(error)}

    todo = [(name, trial) for name, trial in schedule(specs, args.phase, args.blocks, args.attempt)
            if name not in completed]
    pending = {}
    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        while todo or pending:
            while todo and len(pending) < args.concurrency:
                name, trial = todo[0]
                slots = 6 + int(trial["arm"] == "quota")
                if sum(pending.values()) + slots > 20:
                    break
                todo.pop(0)
                pending[pool.submit(one, name, trial)] = slots
            completed_runs, _ = wait(pending, return_when=FIRST_COMPLETED)
            for finished in completed_runs:
                del pending[finished]
                result = finished.result()
                result["client_sntp_start"] = before
                with gzip.open(output, "at", encoding="utf-8") as stream:
                    stream.write(json.dumps(result, separators=(",", ":")) + "\n")
                if result.get("run"):
                    print(f"{result['trial']} {result['run']['id']} {result['run']['conclusion']} "
                          f"{len(result['checks'])} records", flush=True)
                else:
                    print(f"{result['trial']} {result.get('error', 'run unavailable')}", flush=True)


if __name__ == "__main__":
    main()