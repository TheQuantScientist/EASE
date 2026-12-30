"""Runs inside each hosted matrix job: executes the workload and applies the continuation policy."""

import json
import os
import random
import signal
import socket
import struct
import subprocess
import sys
import time
import urllib.error
import urllib.request

ME = int(sys.argv[1])
TRIAL = json.load(open("trial.json", encoding="utf-8"))
ARM, SPEC = TRIAL["arm"], TRIAL["jobs"][ME]
API = f"{os.environ['GITHUB_API_URL']}/repos/{os.environ['GITHUB_REPOSITORY']}"
SHA = os.environ["GITHUB_SHA"]
ETAGS = {}


def log(event, **values):
    print("EV " + json.dumps({"event": event, "t": time.time(), "job": ME, **values}), flush=True)


def call(method, path, body=None):
    headers = {"Authorization": f"Bearer {os.environ['TOKEN']}", "Accept": "application/vnd.github+json",
               "User-Agent": "matrix-agent"}
    if method == "GET" and path in ETAGS:
        headers["If-None-Match"] = ETAGS[path][0]
    data = json.dumps(body).encode() if body is not None else None
    for attempt in range(4):
        try:
            with urllib.request.urlopen(urllib.request.Request(API + path, data, headers, method=method), timeout=10) as r:
                value = json.load(r)
                if method == "GET" and r.headers.get("ETag"):
                    ETAGS[path] = (r.headers["ETag"], value)
                return value
        except urllib.error.HTTPError as error:
            if error.code == 304:
                return ETAGS[path][1]
            log("api_error", code=error.code, path=path, remaining=error.headers.get("x-ratelimit-remaining"))
        except OSError as error:
            log("api_error", code=str(error), path=path)
        time.sleep(.5 * 2**attempt)
    return None


def post_check(name, conclusion, payload):
    return call("POST", "/check-runs", {"name": name, "head_sha": SHA, "status": "completed", "conclusion": conclusion,
                                        "output": {"title": name, "summary": conclusion, "text": json.dumps(payload)}})


def checks(name):
    found = call("GET", f"/commits/{SHA}/check-runs?check_name={name}&filter=all&per_page=100")
    return sorted((found or {}).get("check_runs", []), key=lambda c: c["id"])


def clock_offset():
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.settimeout(1)
            a = time.time()
            s.sendto(b"\x1b" + 47 * b"\0", ("time.windows.com", 123))
            reply = s.recv(48)
            b = time.time()
        rx, tx = (struct.unpack("!II", reply[i:i + 8]) for i in (32, 40))
        server = sum(x[0] - 2208988800 + x[1] / 2**32 for x in (rx, tx)) / 2
        return {"offset": server - (a + b) / 2, "rtt": b - a}
    except OSError as error:
        return {"error": str(error)}


def draw_plan(roster):
    p, n = TRIAL["p"], len(roster)
    rng = random.Random(TRIAL["seed"])
    uniform = [rng.random() for _ in TRIAL["jobs"]]
    rounding, order = rng.random(), rng.sample(range(len(TRIAL["jobs"])), len(TRIAL["jobs"]))
    if ARM == "quota":
        size = int(n * p) + (rounding < n * p - int(n * p))
        keep = [j for j in order if j in roster][:size]
    else:
        keep = [j for j in roster if uniform[j] < p]
    return {"p": p, "tau": TRIAL["tau"], "roster": roster, "keep": sorted(keep), "uniform": uniform, "rounding": rounding}


def lead(failed_at):
    """Publish red first. Only then freeze the roster, draw, and publish the plan."""
    mine = post_check("ci-verdict", "failure", {"job": ME, "failed_at": failed_at})
    log("verdict_posted", ok=bool(mine))
    if not mine or checks("ci-verdict")[0]["id"] != mine["id"]:
        log("not_leader")
        return
    done = {ME}
    for check in (call("GET", f"/commits/{SHA}/check-runs?filter=all&per_page=100") or {}).get("check_runs", []):
        if check["name"].startswith("result-"):
            result = json.loads(check["output"]["text"])
            if result["t"] <= failed_at:
                done.add(result["job"])
    plan = {"first_red": failed_at, "leader": ME, **draw_plan([j for j in range(len(TRIAL["jobs"])) if j not in done])}
    log("plan", **plan)
    post_check("audit-plan", "neutral", plan)
    log("plan_posted")


def main():
    log("start", arm=ARM, clock=clock_offset())
    controlled = ARM not in ("complete", "failfast")
    signal.signal(signal.SIGINT, lambda *_: (log("platform_cancel"), sys.exit(130)))
    signal.signal(signal.SIGTERM, lambda *_: (log("platform_cancel"), sys.exit(143)))
    work = subprocess.Popen([sys.executable, "-c", f"import time; time.sleep({SPEC['seconds']}); raise SystemExit({SPEC['failed']})"])
    plan, next_poll = None, time.time() + 2
    while work.poll() is None:
        now = time.time()
        if controlled and plan is None and now >= next_poll:
            found = checks("audit-plan")
            next_poll = time.time() + 2
            if found:
                plan = json.loads(found[0]["output"]["text"])
                log("plan_seen", keep=ME in plan["keep"], first_red=plan["first_red"])
        if plan and ME not in plan["keep"] and now >= plan["first_red"] + plan["tau"]:
            work.kill()
            work.wait()
            log("stopped")
            post_check(f"result-{ME}", "cancelled", {"job": ME, "t": time.time(), "outcome": None})
            return 0
        time.sleep(.1)
    failed_at = time.time()
    log("finished", failed=work.returncode)
    if controlled:
        if work.returncode and plan is None and not checks("ci-verdict"):
            lead(failed_at)
        post_check(f"result-{ME}", "failure" if work.returncode else "success",
                   {"job": ME, "t": failed_at, "outcome": work.returncode})
        log("result_posted")
    return work.returncode


sys.exit(main())
