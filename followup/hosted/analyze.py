"""Summarize the hosted pilot against the endpoints in PROTOCOL.md."""

import gzip
import json
import math
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ARMS = ("complete", "failfast", "independent", "quota", "grace", "hybrid")
CONTROLLED = ARMS[2:]


def stamp(text):
    return datetime.fromisoformat(text.replace("Z", "+00:00")).timestamp()


def measure(r):
    spec, events = r["spec"], sorted(r["events"], key=lambda e: e["t"])
    offset = float(np.mean([c["offset"] for c in r["clocks"] if c]))
    client = [dict(e, t=e["t"] + offset) for e in r["client"]]
    finished = {e["job"]: e for e in events if e["event"] == "finished"}
    starts = {e["job"]: e["t"] for e in events if e["event"] == "start"}
    failures = [e["t"] for e in finished.values() if e["failed"]]
    if len(starts) != len(spec["jobs"]) or not failures or len(r["jobs"]) != len(spec["jobs"]):
        raise ValueError("incomplete evidence")
    red = min(failures)
    wrong = [j for j, e in finished.items() if e["failed"] != spec["jobs"][j]["failed"]]
    if wrong:
        raise ValueError(f"outcome differs from the archive: {wrong}")
    failed_checks = [e for e in client if e["kind"] == "check" and e["conclusion"] == "failure"]
    native = [e["t"] for e in failed_checks if e["name"].startswith("test (")]
    concluded = [e["t"] for e in client if e["kind"] == "run" and e["status"] == "completed"]
    seen = min(e["t"] for e in failed_checks)
    # The API truncates to whole seconds; half a second is added back to the end time only.
    span = [(stamp(j["started_at"]), stamp(j["completed_at"]) + .5) for j in r["jobs"]]
    ideal = [max(0., starts[j] + spec["jobs"][j]["seconds"] - red) for j in starts]
    row = {"arm": r["arm"], "incident": r["incident"], "jobs": len(span), "run_id": r["run_id"],
           "red_to_client": seen - red, "red_to_client_native_job": min(native) - red,
           "red_to_run_conclusion": concluded[0] - red if concluded else None,
           "first_visible": min(failed_checks, key=lambda e: e["t"])["name"].split(" ")[0],
           "post_red_s": sum(max(0., b - max(a, red)) for a, b in span), "total_s": sum(b - a for a, b in span),
           "billed_min": sum(max(1, math.ceil((b - .5 - a) / 60)) for a, b in span),
           "remaining_work_s": sum(ideal), "roster": sum(x > 0 for x in ideal),
           "hidden_failures": sum(x > 0 and spec["jobs"][j]["failed"] for j, x in zip(starts, ideal)),
           "extra_failures_seen": sum(t > red for t in failures),
           "red_before_run_end": bool(concluded) and seen < concluded[0],
           "clock_disagreement_s": max((abs(e["clock"]["offset"]) for e in events if e["event"] == "start" and "offset" in e["clock"]), default=None),
           "api_errors": sum(e["event"] == "api_error" for e in events)}
    ends = {int(j["name"].split("(")[1].rstrip(")").split(",")[0]): b for j, (_, b) in zip(r["jobs"], span)}
    if r["arm"] == "failfast":
        signalled = [e for e in events if e["event"] == "platform_cancel"]
        row["stop_signal_delay_s"] = [e["t"] - red for e in signalled]
        row["runner_release_delay_s"] = [ends[e["job"]] - red for e in signalled]
    if r["arm"] in CONTROLLED:
        plans = [e for e in events if e["event"] == "plan"]
        posted = [e["t"] for e in events if e["event"] == "verdict_posted"]
        stopped = [e for e in events if e["event"] == "stopped"]
        if len(plans) != 1:
            raise ValueError(f"{len(plans)} plans")
        plan = plans[0]
        row.update(verdict_before_plan=min(posted) < plan["t"], plan_before_stop=all(e["t"] > plan["t"] for e in stopped),
                   verdict_checks=len(posted), kept=len(plan["keep"]), planned_roster=len(plan["roster"]),
                   kept_recorded=sum(j in finished for j in plan["keep"]),
                   kept_finished_after_client_red=sum(j in finished and finished[j]["t"] > seen for j in plan["keep"]),
                   observed_after_red=sum(e["t"] > red for e in finished.values()),
                   work_after_client_red=any(ends[j] > seen for j in plan["roster"]) and
                       any(e["t"] > seen for j, e in finished.items() if j in plan["roster"]),
                   controller_stop_delay_s=[e["t"] - red - plan["tau"] for e in stopped],
                   controller_release_delay_s=[ends[e["job"]] - red - plan["tau"] for e in stopped])
    return row


def stats(values):
    v = np.asarray([x for x in values if x is not None], float)
    return {"n": len(v), "median": float(np.median(v)), "min": float(v.min()), "max": float(v.max())} if len(v) else {"n": 0}


def main(path):
    rows, excluded = [], []
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            try:
                if "harness_error" in r:
                    raise ValueError(r["harness_error"])
                rows.append(measure(r))
            except (ValueError, KeyError, IndexError) as error:
                excluded.append({"trial": r["trial"], "reason": repr(error)})
    by = {(r["incident"], r["arm"]): r for r in rows}
    full = [i for i in sorted({r["incident"] for r in rows}) if all((i, a) in by for a in ARMS)]
    out = {"runs": len(rows), "excluded": excluded, "complete_blocks": len(full), "arms": {}}
    pick = np.random.default_rng(7).integers(len(full), size=(4096, len(full))) if full else None
    for arm in ARMS:
        own = [r for r in rows if r["arm"] == arm]
        if not own:
            continue
        d = {"runs": len(own), **{k: stats([r[k] for r in own]) for k in ("red_to_client", "red_to_client_native_job", "red_to_run_conclusion")},
             "first_visible": {n: sum(r["first_visible"] == n for r in own) for n in {r["first_visible"] for r in own}},
             "incidents_with_hidden_failure": sum(r["hidden_failures"] > 0 for r in own),
             "incidents_with_extra_failure_seen": sum(r["extra_failures_seen"] > 0 for r in own)}
        if full:
            for key in ("post_red_s", "total_s", "billed_min"):
                a, b = (np.array([by[i, x][key] for i in full], float) for x in (arm, "complete"))
                d[key] = {"sum": float(a.sum()), "vs_complete": float(a.sum() / b.sum()),
                          "incident_bootstrap95": np.quantile(a[pick].sum(1) / b[pick].sum(1), [.025, .975]).tolist()}
        if arm == "failfast":
            for key in ("stop_signal_delay_s", "runner_release_delay_s"):
                d[key] = stats([x for r in own for x in r[key]])
        if arm in CONTROLLED:
            work = [r for r in own if r["work_after_client_red"]]
            d.update(kept_jobs=sum(r["kept"] for r in own), kept_recorded=sum(r["kept_recorded"] for r in own),
                     kept_finished_after_client_red=sum(r["kept_finished_after_client_red"] for r in own),
                     runs_with_work_after_red_visible=len(work),
                     red_seen_before_run_end=sum(r["red_before_run_end"] for r in own),
                     order_ok=sum(r["verdict_before_plan"] and r["plan_before_stop"] for r in own),
                     duplicate_verdicts=sum(r["verdict_checks"] > 1 for r in own),
                     controller_stop_delay_s=stats([x for r in own for x in r["controller_stop_delay_s"]]),
                     controller_release_delay_s=stats([x for r in own for x in r["controller_release_delay_s"]]))
        out["arms"][arm] = d
    if set(ARMS) <= set(out["arms"]):
        a = out["arms"]
        control = [r for r in rows if r["arm"] in CONTROLLED]
        pooled = float(np.median([r["red_to_client"] for r in control]))
        out["criteria"] = {
            "client_sees_red_before_audit_ends": {"share": float(np.mean([r["red_before_run_end"] for r in control])), "need": .95},
            "verdict_delay_vs_native_failfast_s": {"difference": pooled - a["failfast"]["red_to_client"]["median"], "need_at_most": 5},
            "selected_jobs_recorded": {"share": sum(a[x]["kept_recorded"] for x in CONTROLLED) / max(1, sum(a[x]["kept_jobs"] for x in CONTROLLED)), "need": .95},
            "audits_cheaper_than_complete": {x: a[x]["post_red_s"]["vs_complete"] for x in ("independent", "quota", "hybrid")}}
        c = out["criteria"]
        out["positive"] = (c["client_sees_red_before_audit_ends"]["share"] >= .95 and c["verdict_delay_vs_native_failfast_s"]["difference"] <= 5
                           and c["selected_jobs_recorded"]["share"] >= .95 and max(c["audits_cheaper_than_complete"].values()) < 1)
    out["max_runner_clock_offset_s"] = max((r["clock_disagreement_s"] or 0 for r in rows), default=None)
    out["api_errors"] = sum(r["api_errors"] for r in rows)
    out["rows"] = rows
    return out


if __name__ == "__main__":
    source = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "trials.jsonl.gz"
    result = main(source)
    if source.name == "trials.jsonl.gz":
        (HERE / "results.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "rows"}, indent=1))
