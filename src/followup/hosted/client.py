"""External client: selects incidents, launches hosted runs, polls the REST API and archives the evidence."""

import argparse
import base64
import gzip
import json
import os
import random
import socket
import struct
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
ARMS = ("complete", "failfast", "independent", "quota", "grace", "hybrid")
MAX_JOBS = 20          # The free plan allows 20 concurrent jobs.
MAX_BILLED = 1100      # Stop launching beyond this many estimated billed minutes.

WORKFLOW = """name: pilot
on:
  push:
    branches: ['trial/**']
permissions:
  contents: read
  checks: write
  actions: read
jobs:
  test:
    runs-on: ubuntu-24.04
    timeout-minutes: 7
    strategy:
      fail-fast: {failfast}
      matrix:
        config: {configs}
    steps:
      - uses: actions/checkout@v4
      - run: exec python3 agent.py ${{{{ matrix.config }}}}
        env:
          TOKEN: ${{{{ github.token }}}}
"""


def credential():
    ask = subprocess.run([os.environ["PILOT_GIT"], "-c", "credential.helper=", "-c", "credential.helper=manager", "credential", "fill"],
                         input="protocol=https\nhost=github.com\n\n", capture_output=True, text=True, check=True,
                         env={**os.environ, "GCM_INTERACTIVE": "never", "GIT_TERMINAL_PROMPT": "0"})
    return next(line[9:] for line in ask.stdout.splitlines() if line.startswith("password="))


class NoRedirectAuth(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return urllib.request.Request(newurl, headers={"User-Agent": "pilot-client"})  # Drop the token on redirects.


class GitHub:
    def __init__(self):
        self.token, self.etags = credential(), {}
        self.opener = urllib.request.build_opener(NoRedirectAuth)

    def __call__(self, method, path, body=None, raw=False):
        headers = {"Authorization": f"Bearer {self.token}", "Accept": "application/vnd.github+json", "User-Agent": "pilot-client"}
        cached = self.etags.get(path) if method == "GET" and not raw else None
        if cached:
            headers["If-None-Match"] = cached[0]
        data = json.dumps(body).encode() if body is not None else None
        for attempt in range(5):
            try:
                with self.opener.open(urllib.request.Request("https://api.github.com" + path, data, headers, method=method), timeout=20) as r:
                    content = r.read()
                    if raw:
                        return content
                    value = json.loads(content) if content else None
                    if method == "GET" and r.headers.get("ETag"):
                        self.etags[path] = (r.headers["ETag"], value)
                    return value
            except urllib.error.HTTPError as error:
                if error.code == 304:
                    return cached[1]
                if error.code in (401, 404, 410, 422) or attempt == 4:
                    raise RuntimeError(f"{method} {path}: {error.code} {error.read()[:300]!r}") from None
                time.sleep(float(error.headers.get("Retry-After") or 2**attempt))
            except OSError:
                if attempt == 4:
                    raise
                time.sleep(2**attempt)


def clock_offset():
    best = None
    for host in ("time.windows.com", "time.google.com", "pool.ntp.org") * 2:
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
                s.settimeout(1)
                a = time.time()
                s.sendto(b"\x1b" + 47 * b"\0", (host, 123))
                reply = s.recv(48)
                b = time.time()
            rx, tx = (struct.unpack("!II", reply[i:i + 8]) for i in (32, 40))
            server = sum(x[0] - 2208988800 + x[1] / 2**32 for x in (rx, tx)) / 2
            if best is None or b - a < best["rtt"]:
                best = {"offset": server - (a + b) / 2, "rtt": b - a, "host": host}
        except OSError:
            pass
    return best


def select():
    from replay import KEY, load
    from grace_audit import grace_for_budget
    incidents = []
    for corpus in ("icse24", "october25"):
        jobs = load(corpus, "primary")
        cut = int(jobs.drop_duplicates(KEY).red.quantile(.7))
        last = jobs.groupby(KEY, sort=False).end.transform("max")
        training = jobs.loc[jobs.hidden & last.lt(cut - 86400), "at_risk_cost"].to_numpy()
        hold = jobs[jobs.red.ge(cut)].copy()
        hold["hf"] = hold.hidden & hold.failed.eq(1)
        hold["finish"] = hold.end - hold.groupby(KEY).start.transform("min")
        g = hold.groupby(KEY).agg(n=("finish", "size"), nh=("hidden", "sum"), hf=("hf", "sum"), failures=("failed", "sum"), last=("finish", "max")).reset_index()
        red = hold[~hold.hidden].groupby(KEY).finish.max().rename("tred").reset_index()
        g = g.merge(red, on=KEY)
        pool = g[g.n.between(4, 8) & g.nh.ge(2) & g.hf.ge(1) & g.failures.lt(g.n) & g.tred.between(20, 90)
                 & g["last"].le(240) & (g["last"] - g.tred).ge(45)]
        rng = random.Random(f"hosted-pilot-{corpus}")
        repos = rng.sample(sorted(pool.repo.unique()), 6)
        for repo in repos:
            options = pool[pool.repo.eq(repo)].sort_values(KEY)
            chosen = options.iloc[[rng.randrange(len(options))]][KEY]
            rows = hold.merge(chosen, on=KEY).sort_values(["finish", "job_id"])
            incidents.append({"id": f"{corpus}-{len(incidents):02}", "corpus": corpus, "eligible_groups": len(pool),
                              "eligible_repositories": int(pool.repo.nunique()), "source": {k: str(chosen.iloc[0][k]) for k in KEY},
                              "tau_grace": round(grace_for_budget(training, .2), 1), "tau_hybrid": round(grace_for_budget(training, .1), 1),
                              "jobs": [{"seconds": int(f), "failed": int(y)} for f, y in zip(rows.finish, rows.failed)]})
    (HERE / "incidents.json").write_text(json.dumps(incidents, indent=1) + "\n", encoding="utf-8")
    minutes = sum(-(-(j["seconds"] + 8) // 60) for i in incidents for j in i["jobs"])
    for i in incidents:
        print(i["id"], i["eligible_groups"], i["tau_grace"], i["tau_hybrid"], [(j["seconds"], "FAIL" if j["failed"] else "ok") for j in i["jobs"]])
    print("complete-arm billed minutes:", minutes)


def trial_of(incident, arm, attempt=0):
    tau = {"grace": incident["tau_grace"], "hybrid": incident["tau_hybrid"]}.get(arm, 0)
    p = {"independent": .2, "quota": .2, "hybrid": .1 / .9}.get(arm, 0)
    jobs = list(incident["jobs"])
    random.Random(incident["id"]).shuffle(jobs)     # Matrix position carries no information about finish order.
    return {"arm": arm, "p": p, "tau": tau, "seed": f"{incident['id']}-draw", "jobs": jobs}


class Pilot:
    def __init__(self, repo, output):
        self.gh, self.repo, self.output = GitHub(), f"/repos/{repo}", output
        self.lock, self.billed, self.active = threading.Condition(), 0, 0

    def base(self):
        ref = self.gh("GET", f"{self.repo}/git/ref/heads/main")["object"]["sha"]
        return ref, self.gh("GET", f"{self.repo}/git/commits/{ref}")["tree"]["sha"]

    def launch(self, name, trial):
        head, tree = self.base()
        flow = WORKFLOW.format(failfast=str(trial["arm"] == "failfast").lower(), configs=list(range(len(trial["jobs"]))))
        files = {"trial.json": json.dumps(trial), "agent.py": (HERE / "agent.py").read_text(encoding="utf-8-sig"), ".github/workflows/pilot.yml": flow}
        new = self.gh("POST", f"{self.repo}/git/trees", {"base_tree": tree, "tree": [
            {"path": p, "mode": "100644", "type": "blob", "content": c} for p, c in files.items()]})["sha"]
        sha = self.gh("POST", f"{self.repo}/git/commits", {"message": name, "tree": new, "parents": [head]})["sha"]
        self.gh("POST", f"{self.repo}/git/refs", {"ref": f"refs/heads/trial/{name}", "sha": sha})
        return sha

    def observe(self, name, incident, arm):
        trial = trial_of(incident, arm)
        clocks, seen, run_id, started = [clock_offset()], [], None, time.time()
        sha = self.launch(name, trial)
        known, run_state = {}, None
        polls = 0
        while True:
            tick = time.time()
            for check in self.gh("GET", f"{self.repo}/commits/{sha}/check-runs?per_page=100&filter=all")["check_runs"]:
                state = (check["status"], check["conclusion"])
                if known.get(check["id"]) != state:
                    known[check["id"]] = state
                    seen.append({"t": time.time(), "kind": "check", "name": check["name"], "status": state[0], "conclusion": state[1],
                                 "started_at": check["started_at"], "completed_at": check["completed_at"]})
            runs = self.gh("GET", f"{self.repo}/actions/runs?head_sha={sha}")["workflow_runs"]
            if runs:
                run_id = runs[0]["id"]
                state = (runs[0]["status"], runs[0]["conclusion"])
                if state != run_state:
                    run_state = state
                    seen.append({"t": time.time(), "kind": "run", "status": state[0], "conclusion": state[1]})
            polls += 1
            if run_state and run_state[0] == "completed":
                break
            if time.time() - started > 900:
                seen.append({"t": time.time(), "kind": "client_timeout"})
                if run_id:
                    self.gh("POST", f"{self.repo}/actions/runs/{run_id}/cancel")
                break
            time.sleep(max(0, 1 - (time.time() - tick)))
        with self.lock:                                  # Runners are free again; archive the evidence afterwards.
            self.active -= len(trial["jobs"])
            self.lock.notify_all()
        clocks.append(clock_offset())
        record = {"trial": name, "incident": incident["id"], "arm": arm, "spec": trial, "sha": sha, "run_id": run_id,
                  "client": seen, "clocks": clocks, "polls": polls, "watched_s": time.time() - started}
        record["jobs"] = [{k: j[k] for k in ("id", "name", "status", "conclusion", "created_at", "started_at", "completed_at", "steps")}
                          for j in self.gh("GET", f"{self.repo}/actions/runs/{run_id}/jobs?per_page=100")["jobs"]
                          if j["name"].startswith("test (")]   # Custom checks are listed here too.
        try:
            record["timing"] = self.gh("GET", f"{self.repo}/actions/runs/{run_id}/timing")
        except RuntimeError as error:
            record["timing"] = {"error": str(error)[:200]}
        record["events"] = []
        for job in record["jobs"]:
            for wait in (0, 2, 5, 10):
                time.sleep(wait)
                try:
                    text = self.gh("GET", f"{self.repo}/actions/jobs/{job['id']}/logs", raw=True).decode("utf-8", "replace")
                    record["events"] += [json.loads(line.split("EV ", 1)[1]) for line in text.splitlines() if " EV {" in line]
                    break
                except (RuntimeError, OSError) as error:
                    missing = str(error)[:120]
            else:
                record.setdefault("missing_logs", []).append({"job": job["name"], "error": missing})
        return record

    def run(self, plan):
        def one(name, incident, arm):
            try:
                record = self.observe(name, incident, arm)
            except Exception as error:  # Keep failures of the harness in the evidence.
                record = {"trial": name, "incident": incident["id"], "arm": arm, "harness_error": repr(error)}
                with self.lock:                          # Conservative: a failure after the run ended is counted once more.
                    self.lock.notify_all()
            with self.lock:
                with gzip.open(self.output, "at", encoding="utf-8") as f:
                    f.write(json.dumps(record, separators=(",", ":")) + "\n")
            print(name, "error " + record["harness_error"] if "harness_error" in record else f"done in {record['watched_s']:.0f}s", flush=True)

        threads, plan = [], list(plan)
        while plan:
            with self.lock:                              # First trial in the random order that fits the free runners.
                fits = lambda: next((t for t in plan if self.active + len(t[1]["jobs"]) <= MAX_JOBS), None)
                self.lock.wait_for(fits, timeout=1200)
                chosen = fits()
            if chosen is None:
                print("No runner capacity became free; stopping launches.", flush=True)
                break
            plan.remove(chosen)
            name, incident, arm = chosen
            size = len(incident["jobs"])
            estimate = sum(-(-(j["seconds"] + 10) // 60) for j in incident["jobs"])
            with self.lock:
                if self.billed + estimate > MAX_BILLED:
                    print("Billing guard reached; stopping launches.", flush=True)
                    break
                self.billed += estimate
                self.active += size
            thread = threading.Thread(target=one, args=(name, incident, arm))
            thread.start()
            threads.append(thread)
            time.sleep(2)
        for thread in threads:
            thread.join()


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("select", "setup", "smoke", "run"))
    cli.add_argument("--repo")
    args = cli.parse_args()
    if args.action == "select":
        return select()
    if args.action == "setup":
        owner, name = args.repo.split("/")
        made = GitHub()("POST", "/user/repos", {"name": name, "private": True, "auto_init": True, "has_issues": False, "has_wiki": False,
                                                "description": "Private measurement repository"})
        assert made["private"] and made["owner"]["login"] == owner
        print("created", made["full_name"], "private:", made["private"], "default branch:", made["default_branch"])
        return None
    incidents = json.loads((HERE / "incidents.json").read_text(encoding="utf-8"))
    if args.action == "smoke":
        shortest = min(incidents, key=lambda i: max(j["seconds"] for j in i["jobs"]))
        Pilot(args.repo, HERE / "smoke.jsonl.gz").run([(f"smoke-{int(time.time())}-{arm}", shortest, arm) for arm in ("failfast", "independent", "hybrid")])
        return None
    output = HERE / "trials.jsonl.gz"
    if output.exists():
        raise SystemExit("trials.jsonl.gz already exists; refusing to mix runs")
    rng = random.Random("hosted-pilot-order")
    plan = []
    for incident in rng.sample(incidents, len(incidents)):
        plan += [(f"{incident['id']}-{arm}", incident, arm) for arm in rng.sample(ARMS, len(ARMS))]
    Pilot(args.repo, output).run(plan)
    return None


if __name__ == "__main__":
    main()
