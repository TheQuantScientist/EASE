"""Compare the complete-execution replay cohort with native cancellation signatures."""

import argparse
import json
from math import log
from pathlib import Path

import numpy as np

from prepare import DATA, MATRIX, SOURCES, dedup_jobs, icse
from replay import KEY
from snapshot import october


OUTPUT = Path(__file__).resolve().parent
SHARED = ["event", "size", "unresolved", "visible_failures"]
CONTEXT = ["repo", "workflow", "stem", "roster", *SHARED]
AGES = ["first_red_age", "unresolved_age"]
WINDOW = 90 * 86400


def normalized(corpus):
    if corpus == "icse24":
        jobs = icse(SOURCES / "icse24-data.zip")
    else:
        jobs = october(SOURCES / "october25.zip")
    jobs["repo"] = jobs.repo.str.casefold()
    if corpus != "icse24":
        prior = set((DATA / "icse24-repos.txt").read_text(encoding="utf-8").splitlines())
        jobs = jobs.loc[~jobs.repo.isin(prior)]
    jobs = jobs.dropna(subset=["repo", "workflow", "run_id", "attempt", "job_id", "name"])
    jobs = jobs.loc[jobs.attempt.eq(1)].copy()
    for col in ("start", "end"):
        jobs[col] = jobs[col].fillna(0).astype("int64")
    jobs["event"] = jobs.event.fillna("")
    return dedup_jobs(jobs)[0]


def cohorts(jobs):
    jobs = jobs.assign(stem=jobs.name.str.extract(MATRIX, expand=False)).dropna(subset=["stem"])
    valid = jobs.start.gt(0) & jobs.end.ge(jobs.start)
    failed, cancelled = jobs.conclusion.eq("failure"), jobs.conclusion.eq("cancelled")
    jobs = jobs.assign(failure_end=jobs.end.where(failed & valid),
                       cancel_end=jobs.end.where(cancelled & valid),
                       labelled=valid & jobs.conclusion.isin(["success", "failure"]),
                       admissible=valid & jobs.conclusion.isin(["success", "failure", "cancelled"]))
    groups = jobs.groupby(KEY, sort=False, observed=True).agg(
        size=("job_id", "size"), distinct=("name", "nunique"), red=("failure_end", "min"),
        first_start=("start", "min"), last_start=("start", "max"),
        first_cancel=("cancel_end", "min"), last_cancel=("cancel_end", "max"),
        complete=("labelled", "all"), admissible=("admissible", "all"),
    ).reset_index()
    groups = groups.loc[(groups["size"] >= 2) & groups["size"].eq(groups.distinct) & groups.red.notna()].copy()
    groups["signature"] = groups.last_cancel.ge(groups.red)
    signatures = int(groups.signature.sum())
    in_flight = groups.last_start.le(groups.red)
    native = groups.signature & groups.admissible & groups.first_cancel.ge(groups.red)
    groups = groups.loc[in_flight & (groups.complete | native)].copy()
    jobs = jobs.merge(groups[KEY + ["red"]], on=KEY, validate="many_to_one")
    cancelled = jobs.conclusion.eq("cancelled")
    failed = jobs.conclusion.eq("failure")
    unresolved = jobs.end.gt(jobs.red) | (cancelled & jobs.end.eq(jobs.red))
    jobs = jobs.assign(unresolved=unresolved, unresolved_age=(jobs.red - jobs.start).where(unresolved),
                       failures=failed, visible_failures=failed & ~unresolved,
                       late_failures=failed & unresolved, cancelled=cancelled,
                       tied_cancels=cancelled & jobs.end.eq(jobs.red))
    state = jobs.groupby(KEY, sort=False, observed=True).agg(
        event=("event", "first"), roster=("name", lambda labels: tuple(sorted(labels))),
        unresolved=("unresolved", "sum"), unresolved_age=("unresolved_age", "mean"),
        failures=("failures", "sum"), visible_failures=("visible_failures", "sum"),
        late_failures=("late_failures", "sum"), cancelled=("cancelled", "sum"),
        tied_cancels=("tied_cancels", "sum"),
    ).reset_index()
    groups = groups.merge(state, on=KEY, validate="one_to_one")
    groups["first_red_age"] = groups.red - groups.first_start
    groups["unresolved_age"] = groups.unresolved_age.fillna(0)
    groups = groups.sort_values(["red", *KEY], kind="stable").reset_index(drop=True)
    return signatures, groups.loc[groups.complete].copy(), groups.loc[groups.signature].copy()


def paired(native, complete, fields):
    target = native.reset_index(drop=True)
    donor = complete.reset_index(drop=True)
    index = donor.groupby(fields, sort=False, observed=True).indices
    donor_age = np.log1p(donor[AGES].to_numpy())
    target_age = np.log1p(target[AGES].to_numpy())
    donor_time, target_time = donor.red.to_numpy(), target.red.to_numpy()
    target_rows, donor_rows = [], []
    for row, key in enumerate(target[fields].itertuples(index=False, name=None)):
        candidates = index.get(key)
        if candidates is None:
            continue
        ages = np.abs(donor_age[candidates] - target_age[row])
        times = np.abs(donor_time[candidates] - target_time[row])
        within = (ages <= log(2)).all(axis=1) & (times <= WINDOW)
        if within.any():
            score = ages[within].sum(axis=1) / log(2) + times[within] / WINDOW
            target_rows.append(row)
            donor_rows.append(candidates[within][np.argmin(score)])
    return target.iloc[target_rows].reset_index(drop=True), donor.iloc[donor_rows].reset_index(drop=True), donor_rows


def masking(frame):
    failures = int(frame.failures.sum())
    early_failures = int(frame.visible_failures.sum())
    late_failures = int(frame.late_failures.sum())
    roster = int(frame.unresolved.sum())
    return {"groups": len(frame), "repositories": int(frame.repo.nunique()), "failures": failures,
            "failures_seen_at_cutoff": early_failures, "failures_after_cutoff": late_failures,
            "unfinished_jobs": roster, "failure_mask": late_failures / failures,
            "unfinished_failure_rate": late_failures / roster}


def bounds(frame):
    unknown = int(frame.cancelled.sum())
    known = int(frame.failures.sum())
    after = int(frame.late_failures.sum())
    remaining = int(frame.unresolved.sum())
    return {"unknown_cancelled_jobs": unknown, "observed_failed_jobs": known, "unfinished_jobs": remaining,
            "fraction_of_total_failures_in_cancelled_jobs": [0, unknown / (known + unknown)],
            "unfinished_failure_rate": [after / remaining, (after + unknown) / remaining]}


def match_summary(native, donors, indices, all_native, reference, cluster):
    _, first, frequencies = np.unique(indices, return_index=True, return_counts=True)
    donor_result = masking(donors)
    paired_age = native[AGES].assign(log_first=lambda f: np.log1p(f.first_red_age),
                                       log_unresolved=lambda f: np.log1p(f.unresolved_age))
    donor_age = donors[AGES].assign(log_first=lambda f: np.log1p(f.first_red_age),
                                       log_unresolved=lambda f: np.log1p(f.unresolved_age))
    variables = ["log_first", "log_unresolved"]
    smd = (donor_age[variables].mean() - paired_age[variables].mean()) / np.sqrt(
        (donor_age[variables].var(ddof=0) + paired_age[variables].var(ddof=0)) / 2)
    summary = {"native_matched": len(native), "native_coverage": len(native) / len(all_native),
               "native_covered_repositories": int(native.repo.nunique()),
               "unique_donors": len(frequencies), "donor_effective_size": float(len(donors)**2 / (frequencies**2).sum()),
               "largest_donor_share": float(frequencies.max() / len(native)),
               "largest_native_repository_share": float(native.repo.value_counts().iloc[0] / len(native)),
               "median_time_gap_days": float((native.red - donors.red).abs().median() / 86400),
               "paired_age_standardized_differences": smd.to_dict(),
               "same_repository_fraction": float(native.repo.eq(donors.repo).mean()),
               "native_bounds_on_matched_subset": bounds(native),
               "projected_from_donors": donor_result,
               "masking_in_unique_donors": masking(donors.iloc[first])["failure_mask"],
               "masking_change_from_main": donor_result["failure_mask"] - reference["failure_mask"]}
    if cluster:
        by_repo = donors.assign(repo=native.repo).groupby("repo", sort=True)[["late_failures", "failures"]].sum().to_numpy()
        others = by_repo.sum(axis=0) - by_repo
        share = others[:, 0] / others[:, 1]
        summary["leave_one_matched_repository_out_masking"] = [float(share.min()), float(share.max())]
        draws = np.random.default_rng(32527).integers(len(by_repo), size=(4096, len(by_repo)))
        total = by_repo[draws].sum(axis=1)
        summary["projected_mask_cluster95_conditional_on_matches"] = np.quantile(
            total[:, 0] / total[:, 1], [.025, .975]).tolist()
    return summary


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("corpus", choices=("icse24", "october25"))
    args = cli.parse_args()
    corpus = args.corpus
    signatures, complete, native = cohorts(normalized(corpus))
    primary = json.loads((DATA / f"{corpus}-source.json").read_text(encoding="utf-8"))["matrix"]
    assert signatures == primary["cancellation_signatures"]
    assert len(complete) == primary["inflight_complete_failed_groups"]
    reference = masking(complete)
    print(f"{corpus}: {len(native):,} eligible signatures out of {signatures:,}; {len(complete):,} donors.", flush=True)
    result = {"all_native_signatures": signatures, "inflight_admissible_signatures": len(native),
              "eligible_native_repositories": int(native.repo.nunique()),
              "tied_cancellations": int(native.tied_cancels.sum()), "reference": reference,
              "native_bounds": bounds(native)}
    for label, fields in (("same_context", CONTEXT), ("broader", SHARED)):
        cases, donors, indices = paired(native, complete, fields)
        if not len(cases):
            raise RuntimeError(f"No matches for {label}")
        result[label] = match_summary(cases, donors, indices, native, reference, label == "same_context")
    (OUTPUT / f"{corpus}-native-selection.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
