"""Summarize the matched execution trials and bootstrap paired effects."""

import argparse
import gzip
import json
from itertools import chain
from pathlib import Path

import numpy as np

from live_audit import ARMS, REPEATS, ROOT, SCREEN, outcome


def measure(run):
    events = run["events"]
    first_red = next((event for event in events if event["event"] == "first_red"), None)
    stop = {e["job"]: e["elapsed"] for e in events if e["event"] in {"completed", "reaped"}}
    started = {e["job"]: e["start_elapsed"] for e in events if e["event"] == "started"}
    complete = {e["job"]: e["status"] for e in events if e["event"] == "completed"}
    if not first_red or len(run["receipt"]) != 1 or run["exit_code"] != 1:
        raise ValueError("missing or invalid first-red delivery")
    if not events or events[-1]["event"] != "finished" or set(stop) != set(started):
        raise ValueError("incomplete timing trace")
    index = events.index(first_red)
    action = {"choice", "cancelled", "audit_estimate"}
    if any(e["event"] in action for e in events[:index]):
        raise ValueError("assignment or cancellation before first red")
    if run["receipt"][0]["job"] != first_red["job"]:
        raise ValueError("client saw a different verdict")
    for job, status in complete.items():
        if job not in run["evidence"] or outcome(run["evidence"][job]) != status:
            raise ValueError("unexpected worker outcome or collection error")
    hidden = set(first_red["unfinished"])
    if run["arm"] in {"cancel", "independent", "quota"}:
        assignments = {e["job"]: e for e in events if e["event"] == "choice"}
        if set(assignments) != hidden or any(e["keep"] != (job in complete) for job, e in assignments.items()):
            raise ValueError("audit outcomes disagree with the frozen roster or assignments")
    return {"client_red": run["receipt"][0]["elapsed"], "controller_red": first_red["elapsed"],
            "controller_exit": events[-1]["elapsed"],
            "additional": sum(complete.get(job) == "failure" for job in hidden),
            "width_at_red": len(hidden), "seen": complete,
            "post_red": sum(max(0., stop[job] - max(start, first_red["elapsed"])) for job, start in started.items()),
            "total": sum(stop[job] - start for job, start in started.items())}


def compare(block):
    arms = {run["arm"]: measure(run) for run in block["runs"]}
    if set(arms) != set(ARMS):
        raise ValueError("wrong number of arms")
    a, b = (arms[key]["seen"] for key in ("complete-a", "complete-b"))
    if set(a) != set(b):
        raise ValueError("different job rosters in full executions")
    expected = {job: "failure" if job.endswith("-regression") else "success" for job in a}
    full = {metric: (arms["complete-a"][metric] + arms["complete-b"][metric]) / 2
            for metric in ("post_red", "total")}
    return {"case": block["case"], "repeat": block["repeat"], "arms": arms, "full": full,
            "full_agree": sum(a[job] == b[job] for job in a), "full_jobs": len(a),
            "full_expected": sum(seen[job] == expected[job] for seen in (a, b) for job in a),
            "has_reference_followup": min(arms["complete-a"]["additional"], arms["complete-b"]["additional"]) > 0}


def interval(values):
    return [float(item) for item in np.quantile(values, (.025, .975))]


def summarize(blocks):
    strata = {}
    for block in blocks:
        strata.setdefault(block["case"], []).append(block)
    generator = np.random.default_rng(461927)
    draws = 4096
    sizes = [len(rows) for rows in strata.values()]
    indices = np.concatenate([generator.integers(size, size=(draws, size)) + base
                              for base, size in zip(np.cumsum([0, *sizes[:-1]]), sizes)], axis=1)
    rows = list(chain.from_iterable(strata.values()))
    arms = {}
    samples = {}
    full_post_red = np.asarray([block["full"]["post_red"] for block in rows])
    full_total = np.asarray([block["full"]["total"] for block in rows])
    if full_post_red.sum() <= 0:
        raise ValueError("full executions had no remaining runner time at first red")
    for arm in ARMS:
        records = [block["arms"][arm] for block in rows]
        witness = np.asarray([record["additional"] > 0 for record in records])
        client = np.asarray([record["client_red"] for record in records])
        exit_time = np.asarray([record["controller_exit"] for record in records])
        post_red = np.asarray([record["post_red"] for record in records])
        total = np.asarray([record["total"] for record in records])
        samples[arm] = (witness, client, post_red)
        arms[arm] = {"witness_count": int(witness.sum()), "witness_rate": float(witness.mean()),
                     "witness_interval": interval(witness[indices].mean(axis=1)),
                     "mean_additional": float(np.mean([record["additional"] for record in records])),
                     "client_red_median_s": float(np.median(client)),
                     "client_red_p95_s": float(np.quantile(client, .95)),
                     "controller_red_median_s": float(np.median([record["controller_red"] for record in records])),
                     "controller_exit_median_s": float(np.median(exit_time)),
                     "controller_post_red_median_s": float(np.median([record["controller_exit"] - record["controller_red"]
                                                                    for record in records])),
                     "post_red_mean_s": float(post_red.mean()), "total_mean_s": float(total.mean()),
                     "post_red_fraction": float(post_red.sum() / full_post_red.sum()),
                     "total_fraction": float(total.sum() / full_total.sum())}
    q_witness, q_client, q_cost = samples["quota"]
    i_witness, i_client, i_cost = samples["independent"]
    witness_diff = q_witness.astype(float) - i_witness
    spend_diff = q_cost - i_cost
    timing_diff = q_client - i_client
    per_case = []
    for case, case_rows in strata.items():
        count = len(case_rows)
        tally = {arm: sum(row["arms"][arm]["additional"] > 0 for row in case_rows) for arm in ARMS}
        per_case.append({"case": case, "blocks": count, "witness_counts": tally,
                         "paired_witness_diff": (tally["quota"] - tally["independent"]) / count})
    return {"arms": arms, "per_case": per_case, "blocks": len(rows),
            "full_jobs": sum(row["full_jobs"] for row in rows),
            "full_agree": sum(row["full_agree"] for row in rows),
            "full_expected": sum(row["full_expected"] for row in rows),
            "reference_followup_blocks": sum(row["has_reference_followup"] for row in rows),
            "quota_minus_independent": {
                "witness_rate": float(witness_diff.mean()),
                "witness_interval": interval(witness_diff[indices].mean(axis=1)),
                "post_red_fraction": float(spend_diff.sum() / full_post_red.sum()),
                "post_red_interval": interval(spend_diff[indices].sum(axis=1) / full_post_red[indices].sum(axis=1)),
                "paired_median_client_s": float(np.median(timing_diff)),
                "paired_median_client_interval_s": interval(np.median(timing_diff[indices], axis=1))}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trials", type=Path)
    args = parser.parse_args()
    with gzip.open(args.trials, "rt", encoding="utf-8") as log:
        trials = [json.loads(line) for line in log]
    selected = json.loads(SCREEN.read_text(encoding="utf-8"))["selected"]
    expected = {(case, repeat) for case in selected for repeat in range(REPEATS)}
    assert len(trials) == len(expected) and {(row["case"], row["repeat"]) for row in trials} == expected
    blocks = []
    excluded = []
    for trial in trials:
        try:
            blocks.append(compare(trial))
        except ValueError as error:
            excluded.append({"case": trial["case"], "repeat": trial["repeat"], "reason": str(error)})
    valid = summarize(sorted(blocks, key=lambda row: (row["case"], row["repeat"])))
    summary = dict(valid, attempted_blocks=len(trials), invalid_blocks=excluded, trials_file=args.trials.name)
    path = args.trials.with_name(args.trials.name.removesuffix(".jsonl.gz") + "-summary.json")
    path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
