"""Summarize the hosted paired workload trials and preserve every planned block."""

import argparse
from collections import Counter, defaultdict
from datetime import datetime
import gzip
import json
from pathlib import Path
from statistics import median

from followup.revision.hosted.launch import ARMS, CASES

HERE = Path(__file__).resolve().parent
VALID = {"success", "failure"}
PREFIX = "ease-live-"


def parse_time(value):
    return datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp() if value else None


def fields(trial):
    result = {"outcomes": {}, "jobs": {}, "plan": None, "verdict": None, "coordinator": None}
    if not trial:
        return result
    for check in sorted(trial.get("checks", []), key=lambda c: c["id"]):
        name = check["name"].removeprefix(PREFIX)
        event = check["data"]
        if name.startswith("outcome-"):
            result["outcomes"][event["lane"]] = event
        elif name in ("plan", "verdict"):
            result[name] = {**event, "id": check["id"]}
    result["jobs"] = {int(job["name"].removeprefix("workload-")): job
                      for job in trial.get("jobs", []) if job["name"].startswith("workload-")}
    result["coordinator"] = next((job for job in trial.get("jobs", []) if job["name"] == "quota-coordinator"), None)
    return result


def timing(data):
    failures = [outcome["end"] for outcome in data["outcomes"].values() if outcome["outcome"] == "failure"]
    red = min(failures, default=None)
    whole, post = 0., 0.
    for job in data["jobs"].values():
        start, end = parse_time(job["started_at"]), parse_time(job["completed_at"])
        if start is None or end is None or end < start:
            continue
        whole += end - start
        if red is not None:
            post += max(0., end - max(red, start))
    coordinator_seconds = 0.
    if data["coordinator"]:
        begin = parse_time(data["coordinator"]["started_at"])
        finish = parse_time(data["coordinator"]["completed_at"])
        if begin is not None and finish is not None:
            coordinator_seconds = max(0., finish - begin)
    return {"first_failure": red, "whole_runner_seconds": whole,
            "post_red_runner_seconds": post if red is not None else None,
            "coordinator_runner_seconds": coordinator_seconds, "total_runner_seconds": whole + coordinator_seconds}


def counts(trial, data, failed_controls):
    summary = Counter()
    outcomes = data["outcomes"]
    jobs = data["jobs"]
    summary["jobs"] = len(jobs)
    summary["valid_outcomes"] = sum(row["outcome"] in VALID for row in outcomes.values())
    summary["invalid_outcomes"] = sum(row["outcome"] == "invalid" for row in outcomes.values())
    summary["complete_failed_outcomes"] = sum(row["outcome"] == "failure" for row in outcomes.values())
    summary["platform_cancelled"] = sum(job["conclusion"] == "cancelled" for job in jobs.values())
    summary["audit_cancelled"] = sum(row["outcome"] == "audit_cancelled" for row in outcomes.values())
    summary["platform_cancelled_stable_failed_check"] = sum(
        jobs.get(lane, {}).get("conclusion") == "cancelled" and
        outcomes.get(lane, {}).get("outcome") not in VALID for lane in failed_controls)
    active_native = set()
    for job, record in (trial or {}).get("native_cancellation_logs", {}).items():
        lane = int(job.removeprefix("workload-"))
        if any(event["event"] == "test_start" for event in record["events"]):
            active_native.add(lane)
    valid_log_outcomes = {
        int(job.removeprefix("workload-")): event["outcome"]
        for job, record in (trial or {}).get("verified_native_logs", {}).items()
        for event in record.get("events", [])
        if event["event"].startswith("outcome-") and event["outcome"] in VALID
    }
    missing_terminal = [lane for lane in failed_controls
                        if jobs.get(lane, {}).get("conclusion") == "cancelled"
                        and outcomes.get(lane, {}).get("outcome") not in VALID
                        and lane not in valid_log_outcomes]
    verified = (trial or {}).get("verified_native_logs", {})
    summary["native_cancelled_missing_stable_failure_log_or_check"] = len(missing_terminal)
    summary["native_cancelled_stable_failure_without_terminal_in_available_logs"] = sum(
        verified.get(f"workload-{lane}", {}).get("available", False) for lane in missing_terminal)
    summary["native_cancelled_stable_failure_with_no_terminal_evidence_after_test_start"] = len(
        active_native.intersection(missing_terminal))
    summary["native_cancelled_logs_verified"] = sum(
        entry["available"] for entry in (trial or {}).get("verified_native_logs", {}).values())
    summary["platform_cancelled_after_test_start"] = len(active_native)
    summary["platform_cancelled_after_test_start_stable_failed_check"] = len(active_native.intersection(failed_controls))
    summary["audit_cancelled_stable_failed_check"] = sum(
        outcomes.get(lane, {}).get("outcome") == "audit_cancelled" for lane in failed_controls)
    summary["recorded_stable_failed_check"] = sum(
        outcomes.get(lane, {}).get("outcome") == "failure" for lane in failed_controls)
    summary["stable_failure_discovery"] = int(summary["recorded_stable_failed_check"] >= 2)
    plan, verdict = data["plan"], data["verdict"]
    if plan:
        summary["plans"] = 1
        summary["verdict_before_plan"] = int(verdict is not None and plan["verdict_id"] == verdict["id"]
                                             and verdict["id"] < plan["id"])
        kept = plan["keep"]
        summary["available_for_audit"] = len(plan["roster"])
        summary["selected"] = len(kept)
        summary["selected_valid"] = sum(outcomes.get(lane, {}).get("outcome") in VALID for lane in kept)
        summary["selected_failed"] = sum(outcomes.get(lane, {}).get("outcome") == "failure" for lane in kept)
        summary["selected_stable_failed"] = sum(lane in failed_controls for lane in kept)
        summary["selected_after_plan"] = sum(outcomes.get(lane, {}).get("end", 0.) > plan["published"]
                                             for lane in kept if outcomes.get(lane, {}).get("outcome") in VALID)
        client = next((e for e in trial.get("client_checks", []) if e["id"] == plan["verdict_id"]), None)
        sntp = trial.get("client_sntp_start")
        if client and sntp:
            visible = client["seen_at"] + sntp["offset"]
            summary["selected_after_verdict_client"] = sum(outcomes.get(lane, {}).get("end", 0.) > visible
                 for lane in kept if outcomes.get(lane, {}).get("outcome") in VALID)
            summary["selected_client_clock_available"] = len(kept)
    return dict(summary)


def summarize(records, blocks):
    units = defaultdict(dict)
    for trial in records:
        key = (trial["case"], trial["block"])
        existing = units[key].get(trial["arm"])
        if existing is None or (trial.get("run") and trial["run"]["status"] == "completed"):
            units[key][trial["arm"]] = trial
    total = {arm: Counter() for arm in ARMS}
    occupancy = {arm: defaultdict(list) for arm in ARMS}
    detailed = []
    for case in CASES:
        for block in range(blocks):
            trials = units[(case, block)]
            per_arm = {arm: fields(trials.get(arm)) for arm in ARMS}
            a, b = (per_arm[arm]["outcomes"] for arm in ("complete-a", "complete-b"))
            agreeing = [lane for lane in range(6) if lane in a and lane in b
                        and a[lane]["outcome"] in VALID and a[lane]["outcome"] == b[lane]["outcome"]
                        and a[lane]["target"] == b[lane]["target"]
                        and a[lane].get("python") == b[lane].get("python")]
            failed = [lane for lane in agreeing if a[lane]["outcome"] == "failure" and a[lane]["target"] == "failed"]
            fully_stable = (len(agreeing) == 6 and len(failed) >= 2
                            and all(a[lane]["target"] == "passed" for lane in (4, 5)))
            row = {"case": case, "block": block, "paired_valid_agreement": len(agreeing),
                   "stable_failure_lanes": failed, "fully_stable_incident": fully_stable, "arms": {}}
            arm_timing = {arm: timing(data) for arm, data in per_arm.items()}
            reference = {key: sum(arm_timing[arm][key] or 0 for arm in ("complete-a", "complete-b")) / 2
                         for key in ("whole_runner_seconds", "post_red_runner_seconds", "total_runner_seconds")}
            for arm, data in per_arm.items():
                trial = trials.get(arm)
                run = trial.get("run") if trial else None
                count = counts(trial, data, failed)
                row["arms"][arm] = {"run": run, "counts": count, "timing": arm_timing[arm]}
                if run and run["status"] == "completed":
                    total[arm]["completed_runs"] += 1
                if fully_stable and run and run["status"] == "completed":
                    total[arm]["analyzable_stable_blocks"] += 1
                    total[arm].update(count)
                    for key, value in arm_timing[arm].items():
                        if key in reference and reference[key] > 0 and value is not None:
                            occupancy[arm][key].append(value / reference[key])
            detailed.append(row)

    return {"planned_blocks": len(CASES) * blocks, "planned_workflow_runs": len(CASES) * blocks * len(ARMS),
            "stable_incident_blocks": sum(row["fully_stable_incident"] for row in detailed),
            "observed_control_lane_agreement": sum(row["paired_valid_agreement"] for row in detailed),
            "possible_control_lane_pairs": len(detailed) * 6,
            "totals": {arm: dict(count) for arm, count in total.items()},
            "median_occupancy_ratios": {arm: {key: median(values) for key, values in measures.items() if values}
                                        for arm, measures in occupancy.items()},
            "details": detailed}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--blocks", type=int, default=3)
    parser.add_argument("--reuse-existing", action="store_true")
    parser.add_argument("--attempt", default="")
    args = parser.parse_args()
    mode = "-incumbent" if args.reuse_existing else ""
    with gzip.open(HERE / f"confirmatory{mode}{args.attempt}.jsonl.gz", "rt", encoding="utf-8") as stream:
        records = [json.loads(line) for line in stream]
    archive = HERE / f"native-cancelled-logs{mode}.json"
    if archive.exists():
        logs = json.loads(archive.read_text(encoding="utf-8"))
        for trial in records:
            trial["verified_native_logs"] = logs.get(trial["trial"], {})
    results = summarize(records, args.blocks)
    (HERE / "results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in results.items() if key != "details"}, indent=2))


if __name__ == "__main__":
    main()
