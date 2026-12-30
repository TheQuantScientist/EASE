"""Extract job metadata and build outcome-blind matrix cohorts."""

import argparse
import hashlib
import json
import re
from pathlib import Path
from zipfile import ZipFile

import pandas as pd


ROOT = Path(__file__).resolve().parent
SOURCES = ROOT / "sources"
DATA = ROOT / "data"
MATRIX = re.compile(r"^\s*(.+?)\s+\([^()]+\)\s*$")


def source_digest(path):
    with path.open("rb") as disk_file:
        return hashlib.file_digest(disk_file, "sha256").hexdigest()


def member_csv(archive, name, columns):
    with archive.open(name) as member:
        return pd.read_csv(member, usecols=columns, low_memory=False)


def icse(path, revision_fields=False):
    with ZipFile(path) as archive:
        repos = member_csv(archive, "all_repositories.csv", ["id", "full_name"])
        fields = ["id", "repo_id", "workflow_file", "run_attempt", "event"]
        if revision_fields:
            fields.extend(["head_commit_id", "branch"])
        runs = member_csv(archive, "all_runs.csv", fields)
        jobs = member_csv(archive, "all_jobs.csv", ["id", "run_id", "run_attempt", "name", "conclusion", "start_ts", "end_ts"])
    repos = repos.drop_duplicates().rename(columns={"id": "repo_id", "full_name": "repo"})
    runs = runs.rename(columns={"id": "run_id", "workflow_file": "workflow", "run_attempt": "attempt"})
    jobs = jobs.rename(columns={"id": "job_id", "run_attempt": "attempt", "start_ts": "start", "end_ts": "end"})
    runs = runs.drop_duplicates().merge(repos, validate="many_to_one", on="repo_id")
    # The runs table often contains the latest attempt's metadata. Repository, event and
    # path identify its workflow and are constant across attempts of the same run.
    return jobs.merge(runs.drop(columns=["attempt", "repo_id"]).drop_duplicates(), validate="many_to_one", on="run_id")


def dedup_jobs(jobs):
    keys = ["repo", "run_id", "attempt", "job_id"]
    jobs = jobs.drop_duplicates()
    contradictory = jobs.duplicated(keys, keep=False)
    if contradictory.any():
        bad = jobs.loc[contradictory, ["repo", "run_id", "attempt"]].drop_duplicates().assign(conflict=True)
        jobs = jobs.merge(bad, how="left", on=["repo", "run_id", "attempt"])
        jobs = jobs[jobs.conflict.isna()].drop(columns="conflict")
    return jobs, int(contradictory.sum())


def make_cohorts(jobs, kind):
    keys = ["repo", "workflow", "run_id", "attempt", "stem"]
    if kind == "matrix":
        jobs = jobs.assign(stem=jobs.name.str.extract(MATRIX, expand=False)).dropna(subset=["stem"])
    else:
        jobs = jobs.assign(stem="__all_parallel_jobs__")
    if jobs.empty:
        return jobs, jobs
    jobs = jobs.assign(failed=jobs.conclusion.eq("failure"), cancelled=jobs.conclusion.eq("cancelled"))
    jobs["labelled"] = jobs.conclusion.isin(["success", "failure"]) & jobs.start.gt(0) & jobs.end.ge(jobs.start)
    jobs["failure_end"] = jobs.end.where(jobs.failed & jobs.labelled)
    jobs["cancel_end"] = jobs.end.where(jobs.cancelled & jobs.end.ge(jobs.start) & jobs.start.gt(0))
    groups = jobs.groupby(keys, sort=False, observed=True).agg(
        size=("job_id", "size"), unique_jobs=("name", "nunique"), complete=("labelled", "all"),
        red=("failure_end", "min"), cancel=("cancel_end", "min"), last_cancel=("cancel_end", "max"),
        last_start=("start", "max"), first_start=("start", "min"), failures=("failed", "sum"),
    ).reset_index()
    # Distinct names prevent conflating labels from multiple configurations with the same display name.
    groups = groups[(groups["size"] >= 2) & groups["size"].eq(groups.unique_jobs)].copy()
    if kind == "parallel":
        groups = groups[(groups.last_start - groups.first_start) <= 30]
    groups["signature"] = groups.red.notna() & groups.last_cancel.ge(groups.red)
    groups["firstred_inflight"] = groups.last_start.le(groups.red)
    complete = groups[groups.complete & groups.red.notna()]
    selected = jobs.merge(complete[keys + ["red", "firstred_inflight"]], on=keys, validate="many_to_one")
    selected = selected[keys + ["job_id", "name", "event", "start", "end", "failed", "red", "firstred_inflight"]].copy()
    selected["failed"] = selected.failed.astype("int8")
    selected["firstred_inflight"] = selected.firstred_inflight.astype("int8")
    selected["red"] = selected.red.astype("int64")
    return selected, groups


def prepare(corpus, archive_path, load, exclude):
    jobs = load(archive_path)
    jobs["repo"] = jobs.repo.str.casefold()
    excluded_count = 0
    if exclude:
        overlap = jobs.repo.isin(exclude)
        excluded_count = jobs.loc[overlap, "repo"].nunique()
        jobs = jobs[~overlap]
    jobs = jobs.dropna(subset=["repo", "workflow", "run_id", "attempt", "job_id", "name"])
    jobs = jobs[jobs.attempt.eq(1)].copy()
    for col in ("start", "end"):
        jobs[col] = jobs[col].fillna(0).astype("int64")
    jobs, conflicts = dedup_jobs(jobs)
    repos = sorted(jobs.repo.unique())
    (DATA / f"{corpus}-repos.txt").write_text("\n".join(repos) + "\n", encoding="utf-8")
    summary = {"source_archive": archive_path.name, "sha256": source_digest(archive_path),
               "first_attempt_jobs": len(jobs), "first_attempt_repositories": len(repos),
               "contradictory_job_rows": conflicts, "excluded_overlapping_repositories": excluded_count}
    for kind in ("matrix", "parallel"):
        rows, groups = make_cohorts(jobs, kind)
        rows.to_csv(DATA / f"{corpus}-{kind}-jobs.csv.gz", index=False,
                    compression={"method": "gzip", "compresslevel": 3, "mtime": 1})
        by_repo = groups.groupby("repo", sort=True).agg(
            groups=("run_id", "size"), failed_groups=("red", "count"),
            cancellation_signature=("signature", "sum"), complete=("complete", "sum"),
        )
        by_repo.to_csv(DATA / f"{corpus}-{kind}-flow.csv")
        primary = groups[groups.complete & groups.firstred_inflight]
        summary[kind] = {"candidate_groups": len(groups), "observed_failed_groups": int(groups.red.notna().sum()),
                         "cancellation_signatures": int(groups.signature.sum()),
                         "complete_failed_groups": int((groups.complete & groups.red.notna()).sum()),
                         "inflight_complete_failed_groups": len(primary), "inflight_repositories": primary.repo.nunique()}
    (DATA / f"{corpus}-source.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(corpus, json.dumps(summary), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", choices=["icse24", "october25"])
    args = parser.parse_args()
    DATA.mkdir(exist_ok=True)
    if args.corpus == "icse24":
        prepare(args.corpus, SOURCES / "icse24-data.zip", icse, set())
    else:
        from snapshot import october
        prior = set((DATA / "icse24-repos.txt").read_text(encoding="utf-8").splitlines())
        prepare(args.corpus, SOURCES / "october25.zip", october, prior)


if __name__ == "__main__":
    main()
