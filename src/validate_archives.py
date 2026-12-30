"""Check historical matrix declarations and observed outcomes on same-run retries."""

import argparse
import json
import re
from bisect import bisect_left
from collections import defaultdict
from zipfile import ZipFile

import pandas as pd

from prepare import DATA, MATRIX, ROOT, SOURCES, icse
from snapshot import identifier, project, read_bson


KEY = ["repo", "workflow", "run_id", "stem"]


def configuration_jobs(parsed):
    jobs = project(parsed, {b"jobs"}).get(b"jobs")
    if not jobs:
        return ()
    declared = []
    for key, body in project(jobs, None).items():
        job = project(body, {b"name", b"strategy", b"continue_on_error"})
        name = job.get(b"name") or key.decode()
        strategy = job.get(b"strategy")
        matrix, fast = False, "none"
        if isinstance(strategy, bytes):
            fields = project(strategy, {b"matrix", b"fail-fast", b"fail_fast"})
            matrix = fields.get(b"matrix") is not None
            value = fields.get(b"fail-fast", fields.get(b"fail_fast"))
            fast = "false" if value is False else "default" if value is None else "true" if value is True else "expression"
        tolerated = job.get(b"continue_on_error")
        # Prefer exact stems. A literal prefix before a matrix expression identifies only
        # the base display name, so expressions elsewhere in the stem remain inconclusive.
        expression = name.find("${{")
        if expression != -1:
            name = name[:expression].rstrip().rstrip("(-:/[").rstrip()
        normalized = re.sub(r"\s+", " ", name).strip()
        declared.append((normalized, matrix, fast, tolerated not in (None, False)))
    return tuple(sorted(declared))


def match(stem, jobs):
    matches = [job for job in jobs if job[0] == stem]
    if not matches:
        return "stem_unmatched", "", False
    if len(matches) != 1:
        return "stem_ambiguous", "", False
    _, matrix, fast, tolerated = matches[0]
    return ("matrix" if matrix else "nonmatrix"), fast, tolerated


def read_declarations(archive, member, wanted_workflows, exact):
    fields = set(b"owner repo workflow_id parsed_workflow commit_sha parsing_success".split())
    files = defaultdict(set)
    with archive.open(member) as stream:
        for doc in read_bson(stream):
            row = project(doc, fields)
            owner = row.get(b"owner")
            repo = row.get(b"repo")
            workflow = row.get(b"workflow_id")
            if not (owner and repo and workflow):
                continue
            key = (f"{owner}/{repo}".casefold(), identifier(workflow))
            if key not in wanted_workflows or not row.get(b"parsed_workflow") or row.get(b"parsing_success") is False:
                continue
            if exact:
                head = row.get(b"commit_sha")
                if not head:
                    continue
                key = (*key, head)
            files[key].add(configuration_jobs(row[b"parsed_workflow"]))
    return files


def declarations():
    frame = pd.read_csv(DATA / "october25-matrix-jobs.csv.gz").query("firstred_inflight == 1").copy()
    frame["hidden_fail"] = frame.failed.eq(1) & frame.end.gt(frame.red)
    groups = frame.groupby(KEY, observed=True).agg(failures=("failed", "sum"), masked=("hidden_fail", "sum")).reset_index()
    wanted_workflows = set(groups[["repo", "workflow"]].itertuples(index=False, name=None))
    wanted_runs = set(groups.run_id)
    run_heads = defaultdict(set)
    root = "github-workflows-october-2025/"
    fields = set(b"owner repo workflow_id run_id head_sha run_attempt".split())
    with ZipFile(SOURCES / "october25.zip") as archive:
        with archive.open(root + "workflow_runs.bson") as stream:
            for doc in read_bson(stream):
                row = project(doc, fields)
                run = identifier(row[b"run_id"])
                if run in wanted_runs and row.get(b"head_sha") and row.get(b"run_attempt") == 1:
                    key = (f"{row[b'owner']}/{row[b'repo']}".casefold(), identifier(row[b"workflow_id"]), run)
                    run_heads[key].add(row[b"head_sha"])
        exact = read_declarations(archive, root + "workflow_files_commits.bson", wanted_workflows, True)
        current = read_declarations(archive, root + "workflow_files.bson", wanted_workflows, False)
    records = []
    summary = {}
    for scope, source in (("exact", exact), ("snapshot", current)):
        for repo, workflow, run, stem, failed, masked in groups.itertuples(index=False, name=None):
            key = (repo, workflow)
            if scope == "exact":
                heads = run_heads.get((*key, run), ())
                key = (*key, next(iter(heads))) if len(heads) == 1 else None
            available = source.get(key, ())
            if len(available) == 1:
                status, fast, tolerated = match(stem, next(iter(available)))
            else:
                status, fast, tolerated = ("declaration_ambiguous" if available else "declaration_missing"), "", False
            records.append((scope, repo, workflow, run, stem, status, fast, tolerated, failed, masked))
    result = pd.DataFrame(records, columns=["scope", *KEY, "status", "fail_fast", "may_tolerate_failure", "failures", "masked"])
    for scope, block in result.groupby("scope", sort=False):
        by_status = {status: int(count) for status, count in block.status.value_counts().items()}
        matched = block[block.status.eq("matrix")]
        strict = matched[~matched.may_tolerate_failure & matched.fail_fast.eq("false")]
        summary[scope] = {"groups": len(block), "status": by_status, "matrix_repos": matched.repo.nunique(),
                          "matrix_failures": int(matched.failures.sum()), "matrix_masked": int(matched.masked.sum()),
                          "matrix_masking": float(matched.masked.sum()/matched.failures.sum()) if len(matched) else None,
                          "matrix_explicit_full_execution_groups": len(strict),
                          "matrix_explicit_full_execution_masking": float(strict.masked.sum()/strict.failures.sum()) if len(strict) else None}
    return summary, result


def retries():
    jobs = icse(SOURCES / "icse24-data.zip")
    has_attempts = jobs.groupby("run_id", observed=True).attempt.nunique()
    repeated = int(has_attempts.gt(1).sum())
    jobs = jobs[jobs.attempt.isin([1, 2])].assign(repo=lambda f: f.repo.str.casefold())
    jobs = jobs.assign(stem=jobs.name.str.extract(MATRIX, expand=False)).dropna(subset=[*KEY, "name"])
    jobs = jobs.drop_duplicates()
    # Reject ambiguous repeat names in a given attempt before evaluating any outcomes.
    identity = [*KEY, "name", "attempt"]
    duplicate_groups = jobs.loc[jobs.duplicated(identity, keep=False), KEY].drop_duplicates()
    jobs = jobs.merge(duplicate_groups.assign(conflict=1), on=KEY, how="left")
    jobs = jobs[jobs.conflict.isna()].copy()
    first = jobs[jobs.attempt.eq(1)].copy()
    has_endpoint = first.start.gt(0) & first.end.ge(first.start)
    first["fail_time"] = first.end.where(first.conclusion.eq("failure") & has_endpoint)
    first["red"] = first.groupby(KEY, observed=True).fail_time.transform("min")
    first["cancel_after_red"] = first.conclusion.eq("cancelled") & first.end.ge(first.red) & first.red.notna()
    any_cancel = first.groupby(KEY, observed=True).cancel_after_red.transform("any")
    first = first[any_cancel].copy()
    later = jobs[jobs.attempt.eq(2)].copy()
    joined = first.merge(later[[*KEY, "name", "job_id", "conclusion", "start", "end"]], on=[*KEY, "name"], how="left",
                         suffixes=("", "_retry"), validate="one_to_one")
    prior_end = joined.groupby(KEY, observed=True).end.transform("max")
    new_execution = joined.start_retry.ge(prior_end) & joined.end_retry.ge(joined.start_retry)
    new_execution &= joined.job_id_retry.notna() & joined.job_id_retry.ne(joined.job_id)
    joined.loc[~new_execution, "conclusion_retry"] = pd.NA
    canceled = joined[joined.cancel_after_red].copy()
    observed = joined[joined.conclusion.eq("failure") & joined.end.eq(joined.red)]
    repeat_red = observed.loc[observed.conclusion_retry.eq("failure"), KEY].drop_duplicates()
    stable = canceled.merge(repeat_red, on=KEY)

    def count(rows):
        definitive = rows[rows.conclusion_retry.isin(["success", "failure"])]
        return {"jobs": len(rows), "groups": len(rows.drop_duplicates(KEY)), "repos": rows.repo.nunique(),
                "binary_retries": len(definitive), "binary_retry_repos": definitive.repo.nunique(),
                "retry_failures": int(definitive.conclusion_retry.eq("failure").sum()),
                "retry_passes": int(definitive.conclusion_retry.eq("success").sum())}

    summary = {"runs_with_multiple_archived_attempts": repeated,
               "originally_cancelled": count(canceled), "original_first_failures": count(observed),
               "cancelled_where_trigger_failed_again": count(stable)}
    return summary, joined[[*KEY, "job_id", "name", "conclusion", "red", "end", "cancel_after_red", "conclusion_retry"]]


def same_commit():
    jobs = icse(SOURCES / "icse24-data.zip", revision_fields=True)
    jobs = jobs[jobs.attempt.eq(1)].copy()
    jobs["repo"] = jobs.repo.str.casefold()
    jobs["stem"] = jobs.name.str.extract(MATRIX, expand=False)
    group_keys = ["repo", "workflow", "head_commit_id", "branch", "event", "stem", "run_id"]
    jobs = jobs.dropna(subset=group_keys).drop_duplicates().sort_values("name", kind="stable")
    valid_time = jobs.start.gt(0) & jobs.end.ge(jobs.start)
    jobs["binary"] = jobs.conclusion.isin(["success", "failure"]) & valid_time
    jobs["failure_time"] = jobs.end.where(jobs.conclusion.eq("failure") & valid_time)
    jobs["cancel_end"] = jobs.end.where(jobs.conclusion.eq("cancelled") & valid_time)
    jobs["red"] = jobs.groupby(group_keys, observed=True).failure_time.transform("min")
    jobs["cancel_after_red"] = jobs.cancel_end.ge(jobs.red) & jobs.red.notna()
    meta = jobs.groupby(group_keys, observed=True).agg(count=("name", "size"), unique=("name", "nunique"),
        names=("name", tuple), complete=("binary", "all"), start=("start", "min"), end=("end", "max"),
        cancelled=("cancel_after_red", "any")).reset_index()
    meta = meta[meta["count"].eq(meta["unique"]) & meta["count"].ge(2)]
    cases, complete = meta[meta.cancelled], meta[meta.complete]
    match_keys = group_keys[:-1] + ["names"]
    same_roster = cases[match_keys].drop_duplicates()
    complete = complete.merge(same_roster, on=match_keys).sort_values(["start", "run_id"], kind="stable")
    candidates = defaultdict(list)
    for row in complete[match_keys + ["start", "run_id"]].itertuples(index=False, name=None):
        candidates[row[:-2]].append(row[-2:])
    paired = []
    for row in cases[match_keys + ["run_id", "end"]].itertuples(index=False, name=None):
        origin, end = row[-2:]
        relevant = candidates.get(row[:-2], ())
        position = bisect_left(relevant, (end, 0))
        if position < len(relevant) and relevant[position][0] <= end + 7 * 86400:
            start, following = relevant[position]
            assert origin != following
            paired.append((*row[:6], origin, following, int(start - end)))
    matches = pd.DataFrame(paired, columns=[*group_keys, "run_later", "lag_seconds"])
    job_keys = group_keys + ["name"]
    joined = jobs[[*job_keys, "conclusion", "cancel_after_red", "failure_time", "red"]].merge(matches, on=group_keys)
    next_jobs = jobs[[*job_keys, "conclusion"]].rename(columns={"run_id": "run_later", "conclusion": "later_status"})
    later_keys = [*group_keys[:-1], "run_later"]
    next_jobs = next_jobs.merge(matches[later_keys].drop_duplicates(), on=later_keys, validate="many_to_one")
    joined = joined.merge(next_jobs, on=[*later_keys, "name"], validate="many_to_one")
    assert joined.later_status.isin(["success", "failure"]).all()

    def counts(rows):
        return {"jobs": len(rows), "groups": len(rows.drop_duplicates(group_keys)), "repos": rows.repo.nunique(),
                "failed_later": int(rows.later_status.eq("failure").sum())}

    first_red = joined[joined.failure_time.eq(joined.red)]
    repeat_trigger = first_red[first_red.later_status.eq("failure")][group_keys].drop_duplicates()
    canceled = joined[joined.cancel_after_red]
    summary = {"eligible_native_groups": len(cases), "matched_groups": len(matches), "matched_repositories": matches.repo.nunique(),
               "median_hours_to_later_start": float(matches.lag_seconds.median() / 3600) if len(matches) else None,
               "cancelled_jobs": counts(canceled), "trigger_jobs": counts(first_red),
               "cancelled_jobs_where_trigger_failed_again": counts(canceled.merge(repeat_trigger, on=group_keys))}
    return summary, joined


def masking():
    blocks, summary = [], {}
    for corpus in ("icse24", "october25"):
        jobs = pd.read_csv(DATA / f"{corpus}-matrix-jobs.csv.gz").query("firstred_inflight == 1").copy()
        hidden = jobs.end.gt(jobs.red)
        jobs["hidden_fail"] = jobs.failed.eq(1) & hidden
        jobs["hidden_pass"] = jobs.failed.eq(0) & hidden
        group = jobs.groupby(KEY, observed=True).agg(jobs=("job_id", "size"), failures=("failed", "sum"),
            masked=("hidden_fail", "sum"), passed_late=("hidden_pass", "sum"), event=("event", "first")).reset_index()
        group["mixed"] = group.failures.lt(group.jobs)
        group["both_masked"] = group.masked.gt(0) & group.passed_late.gt(0)
        group["size"] = pd.cut(group.jobs, [1, 2, 4, 8, float("inf")], labels=["2", "3-4", "5-8", "9+"])
        group["corpus"] = corpus
        by_repo = group.groupby("repo", observed=True).agg(groups=("run_id", "size"),
            failures=("failures", "sum"), masked=("masked", "sum"))
        balanced = by_repo[by_repo.groups.ge(10)]
        without_one = (group.masked.sum()-by_repo.masked)/(group.failures.sum()-by_repo.failures)
        mixed = group[group.mixed]

        def counts(rows):
            return {"groups": len(rows), "masked_rate": float(rows.masked.sum()/rows.failures.sum()) if len(rows) else None,
                    "groups_with_both_masked": int(rows.both_masked.sum())}

        summary[corpus] = {"mixed": counts(mixed), "by_size": {str(size): counts(rows) for size, rows in group.groupby("size", observed=True)},
                           "equal_repo_masked_rate": float((balanced.masked/balanced.failures).mean()),
                           "equal_repo_repositories": len(balanced), "leave_one_repository_out": [float(without_one.min()), float(without_one.max())]}
        if corpus == "october25":
            declared = pd.read_csv(ROOT / "results/declarations.csv.gz").query("scope == 'exact' and status == 'matrix'")
            exact_group = group.merge(declared[KEY], on=KEY, validate="one_to_one")
            summary[corpus]["declaration_matched_mixed"] = counts(exact_group[exact_group.mixed])
            summary[corpus]["declaration_matched_push"] = counts(exact_group[exact_group.event.eq("push")])
        blocks.append(group)
    return summary, pd.concat(blocks, ignore_index=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    analyses = {"declarations": declarations, "retries": retries, "same_commit": same_commit, "masking": masking}
    parser.add_argument("analysis", choices=analyses)
    args = parser.parse_args()
    summary, records = analyses[args.analysis]()
    output = ROOT / "results"
    output.mkdir(exist_ok=True)
    (output / f"{args.analysis}.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    records.to_csv(output / f"{args.analysis}.csv.gz", index=False,
                   compression={"method": "gzip", "compresslevel": 3, "mtime": 1})
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
