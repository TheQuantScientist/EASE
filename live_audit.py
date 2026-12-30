"""Screen upstream regressions and run matched local CI executions on real tests."""

import argparse
import gzip
import json
import os
import random
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from live_inputs import CANDIDATES, ROOT, WORK


RESULTS = ROOT / "results"
SCREEN = RESULTS / "live-screen.json"
BUDGET = .20
REPEATS = 48
ARMS = ("complete-a", "complete-b", "cancel", "independent", "quota")
BOOT = "import runpy,sys; sys.path.insert(0,'.'); runpy.run_path(sys.argv.pop(1),run_name='__main__')"


def worker(case, revision, version, result, selectors, collect=False):
    return [str(WORK / "python" / version / "python.exe"), "-X", "utf8", str(ROOT / "live_worker.py"),
            str(WORK / "cases" / case["id"] / revision), str(WORK / "deps" / version), str(result),
            *(["--collect"] if collect else []), *selectors]


def probe(case, revision, version, directory, selectors, collect=False):
    result = directory / "probe.json"
    result.unlink(missing_ok=True)
    completed = subprocess.run(worker(case, revision, version, result, selectors, collect),
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=45, check=False)
    if result.is_file():
        data = json.loads(result.read_text(encoding="utf-8"))
        assert data["code"] == completed.returncode
        if data["code"] and not (data["errors"] or data["failures"]):
            data["errors"].append(completed.stdout.decode("utf-8", "replace")[-1000:])
        return data
    return {"code": completed.returncode, "errors": [completed.stdout.decode("utf-8", "replace")[-1000:]],
            "selected": [], "calls": {}, "failures": {}}


def outcome(data):
    calls = set(data["calls"].values())
    if data["errors"] or not calls or "skipped" in calls or not set(data["selected"]) == set(data["calls"]):
        return "invalid"
    if data["code"] == 1 and "failed" in calls:
        return "failure"
    if data["code"] == 0 and calls == {"passed"}:
        return "success"
    return "invalid"


def screen_case(case, versions):
    eligible = []
    probes = {}
    with tempfile.TemporaryDirectory(prefix="screen-", dir=WORK) as temp:
        directory = Path(temp)
        for version in versions:
            runs = []
            for revision in ("buggy", "fixed"):
                for _ in range(2):
                    detail = probe(case, revision, version, directory, case["selectors"])
                    runs.append({"revision": revision, "status": outcome(detail), "evidence": detail})
            probes[version] = runs
            if [item["status"] for item in runs] == ["failure", "failure", "success", "success"]:
                eligible.append(version)

        control = None
        control_probes = []
        if len(eligible) >= 3:
            modules = sorted({selector.split("::")[0] for selector in case["selectors"]})
            collections = [probe(case, "buggy", version, directory, modules, collect=True) for version in eligible]
            common = set.intersection(*(set(item["selected"]) for item in collections)) - set(case["selectors"])
            for selector in sorted(common):
                # An upstream control is selected by stable collection order, using statuses only.
                outcomes = [outcome(probe(case, "buggy", version, directory, [selector])) for version in eligible]
                control_probes.append({"selector": selector, "outcomes": outcomes})
                if all(status == "success" for status in outcomes):
                    control = selector
                    break
    print(case["id"], len(eligible), "reproducing interpreters", "control found" if control else "no control", flush=True)
    return dict(case, eligible=eligible, control=control, probes=probes, control_probes=control_probes)


def screen():
    manifest = json.loads((ROOT / "live-inputs.json").read_text(encoding="utf-8"))
    WORK.mkdir(exist_ok=True)
    interpreter_versions = manifest["interpreters"]
    with ThreadPoolExecutor(max_workers=min(8, os.cpu_count() or 1)) as pool:
        reports = list(pool.map(lambda case: screen_case(case, interpreter_versions), manifest["cases"]))
    selected = []
    for project in CANDIDATES:
        seen = set()
        for case in reports:
            if case["project"] == project and case["control"] and case["buggy"] not in seen and len(seen) < 3:
                seen.add(case["buggy"])
                selected.append(case["id"])
    SCREEN.write_text(json.dumps({"cases": reports, "selected": selected}, indent=2) + "\n", encoding="utf-8")
    print("Selected:", selected, flush=True)


def arm_run(case, arm, order, seed, directory):
    directory.mkdir()
    manifest = directory / "jobs.json"
    trace = directory / "events.jsonl"
    specs = []
    for version, kind in order:
        name = f"{version}-{kind}"
        selectors = case["selectors"] if kind == "regression" else [case["control"]]
        specs.append({"id": name, "risk": .5,
                      "argv": worker(case, "buggy", version, directory / f"{name}.json", selectors)})
    manifest.write_text(json.dumps({"jobs": specs}), encoding="utf-8")
    mode = "complete" if arm.startswith("complete-") else ("cancel" if arm == "cancel" else "audit")
    allocation = "quota" if arm == "quota" else "uniform"
    command = [sys.executable, "-c", BOOT, "runner.py", str(manifest), str(trace), "--seed", str(seed),
               "--budget", str(BUDGET), "--mode", mode, "--allocation", allocation]
    started = time.perf_counter()
    with (directory / "stderr.txt").open("w", encoding="utf-8") as stderr:
        process = subprocess.Popen(command, cwd=ROOT, stdout=subprocess.PIPE, stderr=stderr, text=True)
        receipt = []

        def listen():
            for line in process.stdout:
                if line.startswith("RED "):
                    receipt.append({"job": line.strip()[4:], "elapsed": time.perf_counter() - started})

        observer = threading.Thread(target=listen)
        observer.start()
        try:
            code = process.wait(timeout=90)
        except subprocess.TimeoutExpired:
            process.kill()
            code = process.wait()
        observer.join()
        process.stdout.close()
    evidence = {}
    for spec in specs:
        path = directory / f"{spec['id']}.json"
        if path.is_file():
            try:
                evidence[spec["id"]] = json.loads(path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                # A cancellation may interrupt a worker as it writes its diagnostics.
                pass
    events = [json.loads(line) for line in trace.read_text(encoding="utf-8").splitlines()] if trace.is_file() else []
    issues = (directory / "stderr.txt").read_text(encoding="utf-8", errors="replace")
    return {"arm": arm, "exit_code": code, "receipt": receipt, "events": events,
            "evidence": evidence, "stderr": issues[-1000:]}


def block(case, repeat):
    seed = 10007 + repeat + 2017 * sum(map(ord, case["id"]))
    rng = random.Random(seed)
    order = [(version, kind) for version in case["eligible"] for kind in ("regression", "control")]
    rng.shuffle(order)
    arms = list(ARMS)
    rng.shuffle(arms)
    with tempfile.TemporaryDirectory(prefix="block-", dir=WORK) as temp:
        runs = [arm_run(case, arm, order, seed, Path(temp) / arm) for arm in arms]
    return {"case": case["id"], "repeat": repeat, "seed": seed, "runs": runs}


def execute(workers):
    screened = json.loads(SCREEN.read_text(encoding="utf-8"))
    cohort = [case for case in screened["cases"] if case["id"] in screened["selected"]]
    if not cohort:
        raise RuntimeError("No eligible real regressions passed screening")
    # Exclusive creation preserves every existing run. Files of different concurrency are distinguishable.
    output = RESULTS / f"live-trials-{workers}.jsonl.gz"
    jobs = [(case, repeat) for repeat in range(REPEATS) for case in cohort]
    print(f"Starting {len(jobs)} matched blocks ({len(jobs) * len(ARMS)} executions), {workers} concurrent controllers.", flush=True)
    with gzip.open(output, "xt", encoding="utf-8", compresslevel=3) as log, ThreadPoolExecutor(max_workers=workers) as pool:
        pending = [pool.submit(block, case, repeat) for case, repeat in jobs]
        for i, future in enumerate(as_completed(pending), 1):
            log.write(json.dumps(future.result(), separators=(",", ":")) + "\n")
            if i % 12 == 0 or i == len(jobs):
                log.flush()
                print(f"Completed {i}/{len(jobs)} matched blocks.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("screen", "execute"))
    parser.add_argument("--workers", type=int, default=max(1, min(2, (os.cpu_count() or 1) // 9)))
    args = parser.parse_args()
    if args.action == "screen":
        screen()
    else:
        execute(args.workers)
