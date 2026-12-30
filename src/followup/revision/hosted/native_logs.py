"""Recover test verdicts written to logs before native cancellation interrupted check delivery."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import gzip
import json
import os

from followup.revision.hosted.launch import AuthorizedGitHub, HERE


def archived_native_trials(path):
    trials = {}
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        for line in stream:
            trial = json.loads(line)
            if trial["arm"] == "native" and trial.get("run") and trial["run"]["status"] == "completed":
                trials[trial["trial"]] = trial
    return trials


def recover(gh, job):
    endpoint = f"{gh.repo}/actions/jobs/{job['id']}/logs"
    try:
        text = gh("GET", endpoint, raw=True).decode("utf-8", "replace")
    except (RuntimeError, OSError) as error:
        return {"available": False, "error": str(error)}
    events = []
    for line in text.splitlines():
        if " EASE {" not in line:
            continue
        try:
            event = json.loads(line.split(" EASE ", 1)[1])
        except ValueError:
            continue
        if event["event"] in ("test_start", "native_signal") or event["event"].startswith("outcome-"):
            events.append(event)
    return {"available": True, "events": events}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", required=True, help="Private sandbox repository as owner/name")
    parser.add_argument("--cli", default=os.environ.get("EASE_GH", "gh"))
    parser.add_argument("--reuse-existing", action="store_true")
    args = parser.parse_args()
    mode = "-incumbent" if args.reuse_existing else ""
    gh = AuthorizedGitHub(args.cli, args.repo)
    trials = archived_native_trials(HERE / f"confirmatory{mode}.jsonl.gz")
    work = [(name, job) for name, run in trials.items() for job in run.get("jobs", [])
            if job["name"].startswith("workload-") and job["conclusion"] == "cancelled"]
    recovered = {}
    with ThreadPoolExecutor(max_workers=6) as pool:
        for (name, job), result in zip(work, pool.map(lambda row: recover(gh, row[1]), work)):
            recovered.setdefault(name, {})[job["name"]] = result
    (HERE / f"native-cancelled-logs{mode}.json").write_text(json.dumps(recovered, indent=2) + "\n", encoding="utf-8")
    print(f"Checked logs for {len(work)} cancelled lanes in {len(trials)} native trials.")


if __name__ == "__main__":
    main()
