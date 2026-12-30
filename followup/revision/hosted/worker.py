"""Run pinned upstream tests on Actions and coordinate post-red continuation."""

import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath
import random
import signal
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
SPEC = json.loads((HERE / "trial.json").read_text(encoding="utf-8"))
SHA = os.environ["GITHUB_SHA"]
BASE = f'{os.environ["GITHUB_API_URL"]}/repos/{os.environ["GITHUB_REPOSITORY"]}'
PREFIX = "ease-live-"
ARM = SPEC["arm"]
N = 6
P = .2


def announce(event, **fields):
    print("EASE " + json.dumps({"event": event, "timestamp": time.time(), **fields}), flush=True)


def api(method, path, body=None):
    headers = {"Authorization": f'Bearer {os.environ["PILOT_TOKEN"]}',
               "Accept": "application/vnd.github+json", "User-Agent": "ease-real-workloads"}
    data = None if body is None else json.dumps(body).encode()
    for attempt in range(3):
        req = urllib.request.Request(BASE + path, data, headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=8) as response:
                return json.load(response)
        except urllib.error.HTTPError as error:
            if error.code < 500 or attempt == 2:
                raise
        except (OSError, TimeoutError):
            if attempt == 2:
                raise
        time.sleep(.5 * 2**attempt)
    raise AssertionError("Unreachable")


def record(name, state, values):
    announce(name, **values)
    return api("POST", "/check-runs", {"name": PREFIX + name,
                                       "head_sha": SHA, "status": "completed", "conclusion": state,
                                       "output": {"title": name, "summary": state, "text": json.dumps(values)}})


def records(name=None):
    where = f"&check_name={PREFIX}{name}" if name is not None else ""
    checks = api("GET", f"/commits/{SHA}/check-runs?per_page=100&filter=all{where}")["check_runs"]
    return [(check["name"][len(PREFIX):], json.loads(check["output"]["text"]))
            for check in checks if check["name"].startswith(PREFIX)]


def coordinate():
    deadline = time.monotonic() + 280
    while time.monotonic() < deadline:
        outcomes = {value["lane"]: value for name, value in records()
                    if name.startswith("outcome-")}
        failures = [row for row in outcomes.values() if row["outcome"] == "failure"]
        if failures:
            first = min(failures, key=lambda row: (row["end"], row["lane"]))
            verdict = record("verdict", "failure", {"first": first["lane"], "first_red": first["end"]})
            current = {row["lane"]: row for name, row in records() if name.startswith("outcome-")}
            roster = [lane for lane in range(N) if lane not in current]
            rng = random.Random(SPEC["seed"])
            count = len(roster) // 5 + (rng.randrange(5) < len(roster) % 5)
            keep = sorted(rng.sample(roster, count))
            record("plan", "neutral", {"first": first["lane"], "first_red": first["end"],
                                       "published": time.time(), "verdict_id": verdict["id"],
                                       "roster": roster, "keep": keep, "p": P})
            return 0
        if len(outcomes) == N:
            announce("all_completed_without_failure")
            return 0
        time.sleep(.8)
    announce("no_terminal_coordinator")
    return 1


def test_environment(root):
    permitted = ("PATH", "LANG", "LC_ALL", "TZ", "LD_LIBRARY_PATH", "SSL_CERT_FILE")
    env = {key: os.environ[key] for key in permitted if key in os.environ}
    env.update(HOME=str(root), TMPDIR=str(root), PYTEST_DISABLE_PLUGIN_AUTOLOAD="1",
               PYTHONDONTWRITEBYTECODE="1", PIP_DISABLE_PIP_VERSION_CHECK="1")
    return env


def source_archive(case, revision):
    asset = case["sources"][revision]
    req = urllib.request.Request(asset["url"], headers={"User-Agent": "ease-real-workloads"})
    with urllib.request.urlopen(req, timeout=60) as response:
        data = response.read()
    if hashlib.sha256(data).hexdigest() != asset["sha256"]:
        raise ValueError(f"Archive checksum mismatch for {case['id']} {revision}")
    return ZipFile(io.BytesIO(data))


def write_source(archive, root, predicate):
    for member in archive.infolist():
        if member.is_dir():
            continue
        parts = PurePosixPath(member.filename).parts[1:]
        if not parts or any(part in (".", "..") or ":" in part or "\\" in part for part in parts):
            raise ValueError(f"Unexpected source archive member {member.filename}")
        if predicate(parts):
            path = root.joinpath(*parts)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(archive.read(member))


def prepare(root, lane, env):
    case = SPEC["case"]
    tests = PurePosixPath(case["selector"].split("::")[0]).parts[:-1]
    in_tests = lambda parts: parts[:len(tests)] == tests
    worktree = root / "upstream"
    if lane >= 4:
        with source_archive(case, "fixed") as bundle:
            write_source(bundle, worktree, lambda parts: True)
    else:
        with source_archive(case, "buggy") as bundle:
            write_source(bundle, worktree, lambda parts: not in_tests(parts))
        with source_archive(case, "fixed") as bundle:
            write_source(bundle, worktree, in_tests)
    deps = root / "deps"
    subprocess.run([sys.executable, "-m", "pip", "install", "--quiet", "--no-deps",
                    "--target", str(deps), *case["packages"]], check=True, timeout=120, env=env)
    return worktree, deps


def terminate(process):
    if process and process.poll() is None:
        try:
            os.killpg(process.pid, signal.SIGTERM)
            process.wait(timeout=2)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait(timeout=2)
        except ProcessLookupError:
            pass


def workload(lane):
    process = None
    started = time.time()
    case = SPEC["case"]
    role = ("regression", "full_test_module", "fixed_regression")[lane // 2]
    selector = case["selector"].split("::")[0] if role == "full_test_module" else case["selector"]

    def cancelled(signum, _):
        announce("native_signal", lane=lane, signum=signum)
        terminate(process)
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, cancelled)
    signal.signal(signal.SIGINT, cancelled)
    with tempfile.TemporaryDirectory(prefix="ease-project-") as directory:
        root = Path(directory)
        env = test_environment(root)
        result_file = root / "test-result.json"
        try:
            tree, deps = prepare(root, lane, env)
            work_start = time.time()
            announce("test_start", lane=lane, role=role, selector=selector, python=sys.version.split()[0])
            # cwd, env and inherited file descriptors exclude the private repo token.
            process = subprocess.Popen([sys.executable, str(HERE / "pytest_worker.py"), str(tree),
                                        str(deps), str(result_file), selector], cwd=root, env=env,
                                       start_new_session=True)
            plan = None
            next_poll = time.monotonic()
            while process.poll() is None:
                if ARM == "quota" and plan is None and time.monotonic() >= next_poll:
                    plans = records("plan")
                    plan = plans[0][1] if plans else None
                    next_poll = time.monotonic() + .55
                if plan and lane in plan["roster"] and lane not in plan["keep"] and process.poll() is None:
                    terminate(process)
                    record(f"outcome-{lane}", "cancelled",
                           {"lane": lane, "role": role, "outcome": "audit_cancelled", "start": started,
                            "test_start": work_start, "end": time.time()})
                    return 0
                time.sleep(.05)
            finished = time.time()
            evidence = json.loads(result_file.read_text(encoding="utf-8")) if result_file.exists() else {}
            target = evidence.get("calls", {}).get(case["selector"])
            calls = evidence.get("calls", {})
            errors = evidence.get("errors", [])
            code = process.returncode
            valid = target in ("passed", "failed") and not errors and code in (0, 1)
            outcome = ("failure" if code else "success") if valid else "invalid"
            values = {"lane": lane, "role": role, "outcome": outcome, "start": started,
                      "test_start": work_start, "end": finished, "target": target, "returncode": code,
                      "python": evidence.get("python"),
                      "tested": len(calls), "failures": sorted(evidence.get("failures", {})), "errors": errors}
            record(f"outcome-{lane}", outcome if valid else "neutral", values)
            return int(outcome == "failure")
        except (ValueError, OSError, subprocess.SubprocessError) as error:
            record(f"outcome-{lane}", "neutral",
                   {"lane": lane, "role": role, "outcome": "invalid", "start": started, "end": time.time(),
                    "errors": [str(error)]})
            return 0
        finally:
            terminate(process)


if __name__ == "__main__":
    raise SystemExit(coordinate() if sys.argv[1] == "coordinator" else workload(int(sys.argv[1])))
