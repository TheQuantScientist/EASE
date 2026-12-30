"""Exercise the real local executor with passing, failing, and cancelled processes."""

import json
import random
import statistics
import sys
from datetime import datetime, timezone
from pathlib import Path

from runner import run


def main():
    root = Path(__file__).resolve().parent / "results"
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    folder = root / f"runner-{stamp}"
    folder.mkdir(parents=True)
    cases = [("early-ok", .08, 0), ("first-red", .28, 1), ("late-red-a", .85, 1),
             ("late-ok-a", .91, 0), ("late-red-b", 1.0, 1), ("late-ok-b", 1.05, 0)]
    jobs = [{"id": name, "argv": [sys.executable, "-c", f"import time; time.sleep({duration}); raise SystemExit({code})"],
             "expected_seconds": duration + .1, "risk": .5} for name, duration, code in cases]
    portable_jobs = [{**job, "argv": ["python", *job["argv"][1:]]} for job in jobs]
    (folder / "fixture.json").write_text(json.dumps({"jobs": portable_jobs}, indent=2) + "\n", encoding="utf-8")
    rows = []
    for seed in range(12):
        modes = ["complete", "cancel", "audit", "forecast", "quota"]
        random.Random(seed).shuffle(modes)
        for mode in modes:
            notification = []
            policy = "audit" if mode in {"forecast", "quota"} else mode
            allocation = mode if mode in {"forecast", "quota"} else "uniform"
            red, events = run(jobs, folder / f"{mode}-{seed}.jsonl", seed, .2, policy, notification.append, allocation)
            assert red and notification == ["first-red"]
            red_index = next(i for i, row in enumerate(events) if row["event"] == "first_red")
            assert not any(row["event"] in {"quota", "choice", "cancelled", "audit_estimate"} for row in events[:red_index])
            finished = [row for row in events if row["event"] == "completed"]
            cancelled = [row for row in events if row["event"] == "cancelled"]
            assert len(finished) + len(cancelled) == len(jobs)
            if mode == "complete":
                assert len(finished) == len(jobs) and not cancelled
            if mode == "cancel":
                assert len(cancelled) == 4
            if policy == "audit":
                choices = {row["job"]: row for row in events if row["event"] == "choice"}
                assert len(choices) == 4
                if mode == "quota":
                    quota = next(row["selected_jobs"] for row in events if row["event"] == "quota")
                    assert quota in {0, 1} and sorted(item["rank"] for item in choices.values()) == list(range(4))
                    assert all(item["keep"] == (item["rank"] < quota) for item in choices.values())
                else:
                    assert all(item["keep"] == (item["draw"] < item["propensity"]) for item in choices.values())
                if mode in {"audit", "quota"}:
                    assert all(item["propensity"] == .2 for item in choices.values())
                for row in cancelled:
                    assert not choices[row["job"]]["keep"]
                for row in finished:
                    if row["job"].startswith("late"):
                        assert choices[row["job"]]["keep"]
                assert sum(row["event"] == "audit_estimate" for row in events) == 1
            rows.append({"mode": mode, "seed": seed, "first_red_seconds": events[red_index]["elapsed"],
                         "end_seconds": events[-1]["elapsed"], "cancelled": len(cancelled),
                         "completed": len(finished)})
    audit = [row for row in rows if row["mode"] == "audit"]
    assert any(row["completed"] > 2 for row in audit) and any(row["cancelled"] > 0 for row in audit)
    by_mode = {mode: {"first_red_median": statistics.median(row["first_red_seconds"] for row in rows if row["mode"] == mode),
                      "end_median": statistics.median(row["end_seconds"] for row in rows if row["mode"] == mode)}
               for mode in ("complete", "cancel", "audit", "forecast", "quota")}
    summary = {"traces": folder.name, "run_count": len(rows), "summary": by_mode, "observations": rows}
    (root / "runner-check.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(by_mode), flush=True)


if __name__ == "__main__":
    main()
