"""Local runner adapter for first-red notification and randomized continuation."""

import argparse
import json
import random
import subprocess
import time
from pathlib import Path

import numpy as np

from policy import allocate, estimate, quota_parts


def run(jobs, trace, seed, budget, mode, notify=None, allocation="uniform"):
    if mode not in {"complete", "cancel", "audit"}:
        raise ValueError("Unsupported execution mode")
    if not jobs or len({job["id"] for job in jobs}) != len(jobs):
        raise ValueError("Job IDs must be present and unique")
    for job in jobs:
        if not job["argv"] or not all(isinstance(part, str) for part in job["argv"]):
            raise ValueError("Job argv must be a nonempty list of strings")
    if allocation not in {"uniform", "forecast", "quota"}:
        raise ValueError("Unsupported allocation")
    if mode == "audit":
        risks = [job["risk"] for job in jobs]
        if not 0 < budget <= 1 or any(not 0 <= risk <= 1 for risk in risks):
            raise ValueError("The audit needs a positive budget and binary outcome probabilities")
        if allocation == "forecast":
            allocate([job["expected_seconds"] for job in jobs], risks, budget)
    randomizer = random.Random(seed)
    before = time.monotonic()
    processes, started = {}, {}
    red = False
    assignments = {}
    selected_results = {}
    events = []

    def terminate(process):
        if process.poll() is None:
            process.terminate()
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=10)

    with Path(trace).open("x", encoding="utf-8") as log:
        def record(event, **values):
            row = {"event": event, "elapsed": round(time.monotonic() - before, 6), **values}
            log.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
            log.flush()
            events.append(row)

        record("policy", seed=seed, budget=budget, mode=mode, allocation=allocation,
               jobs=[job["id"] for job in jobs])
        try:
            for job in jobs:
                processes[job["id"]] = subprocess.Popen(job["argv"], stdin=subprocess.DEVNULL,
                                                        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                started[job["id"]] = time.monotonic()
            for job_id, stamp in started.items():
                record("started", job=job_id, start_elapsed=round(stamp - before, 6))
            indexed = {job["id"]: job for job in jobs}
            while processes:
                finished = [(job_id, process.poll()) for job_id, process in processes.items()]
                finished = [(job_id, code) for job_id, code in finished if code is not None]
                completed_now = {job_id for job_id, _ in finished}
                new_red = False
                for job_id, code in finished:
                    del processes[job_id]
                    failed = bool(code)
                    record("completed", job=job_id, status="failure" if failed else "success", exit_code=code)
                    if job_id in assignments:
                        selected_results[job_id] = failed
                    if failed and not red:
                        red = new_red = True
                        unfinished = [name for name in processes if name not in completed_now]
                        record("first_red", job=job_id, unfinished=unfinished)
                        if notify is not None:
                            notify(job_id)
                if new_red and mode != "complete":
                    risk = [indexed[job_id].get("risk", 0.0) for job_id in processes]
                    quota_ranks = None
                    if mode == "audit" and allocation == "forecast":
                        elapsed = time.monotonic()
                        costs = [max(0.005, indexed[job_id]["expected_seconds"] - (elapsed - started[job_id]))
                                 for job_id in processes]
                        probs = allocate(costs, risk, budget)
                    else:
                        probs = np.full(len(processes), budget if mode == "audit" else 0.0)
                    if mode == "audit" and allocation == "quota":
                        base, fraction = quota_parts(len(processes), budget)
                        rounding_draw = randomizer.random()
                        quota = int(base) + int(rounding_draw < fraction)
                        quota_ranks = {job: rank for rank, job in enumerate(randomizer.sample(list(processes), len(processes)))}
                        record("quota", unfinished_jobs=len(processes), selected_jobs=quota, rounding_draw=rounding_draw)
                    for job_id, probability, prediction in zip(list(processes), probs.tolist(), risk):
                        if quota_ranks is None:
                            draw = randomizer.random()
                            keep = draw < probability
                            assignment = {"draw": draw}
                        else:
                            rank = quota_ranks[job_id]
                            keep = rank < quota
                            assignment = {"rank": rank}
                        assignments[job_id] = (probability, prediction, keep)
                        record("choice", job=job_id, propensity=probability, prediction=prediction, keep=keep, **assignment)
                    stopped = []
                    for job_id, (_, _, keep) in assignments.items():
                        if not keep:
                            proc = processes[job_id]
                            if proc.poll() is None:
                                proc.terminate()
                            stopped.append(job_id)
                            record("cancelled", job=job_id)
                    for job_id in stopped:
                        terminate(processes[job_id])
                        record("reaped", job=job_id)
                        del processes[job_id]
                if processes:
                    time.sleep(0.005)
        except BaseException:
            record("aborted")
            raise
        finally:
            for process in processes.values():
                terminate(process)
        if mode == "audit" and assignments:
            states = [selected_results.get(job_id, np.nan) for job_id in assignments]
            propensity, prediction, kept = zip(*assignments.values())
            result = estimate(states, kept, propensity, prediction)
            record("audit_estimate", estimate=result, hidden_jobs=len(assignments))
        record("finished", red=red)
    return red, events


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("manifest", type=Path)
    cli.add_argument("trace", type=Path)
    cli.add_argument("--mode", choices=["audit", "cancel", "complete"], default="audit")
    cli.add_argument("--seed", type=int, required=True)
    cli.add_argument("--budget", type=float, default=.2)
    cli.add_argument("--allocation", choices=["uniform", "forecast", "quota"], default="uniform")
    args = cli.parse_args()
    red, _ = run(json.loads(args.manifest.read_text(encoding="utf-8"))["jobs"], args.trace,
                 args.seed, args.budget, args.mode, lambda job_id: print(f"RED {job_id}", flush=True), args.allocation)
    return int(red)


if __name__ == "__main__":
    raise SystemExit(main())
