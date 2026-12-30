"""Describe coverage gaps and bound outcomes on the native-signature populations."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from followup.reviewer.native_selection import CONTEXT, bounds, cohorts, normalized, paired

HERE = Path(__file__).resolve().parent


def summarize(frame):
    observed = frame.late_failures.gt(0)
    unknown = frame.cancelled.gt(0)
    by_repo = frame.assign(observed=observed, possible=observed | unknown).groupby("repo", sort=False)
    project_bounds = by_repo[["observed", "possible"]].mean().mean()
    return {
        "groups": len(frame), "repositories": int(frame.repo.nunique()),
        "events": frame.event.value_counts().to_dict(),
        "outcome_counts": bounds(frame),
        "late_failure_count_observed": int(frame.late_failures.sum()),
        "groups_with_observed_late_failure": int(observed.sum()),
        "groups_with_possible_late_failure": int((observed | unknown).sum()),
        "group_late_failure_incidence_bounds": [float(observed.mean()), float((observed | unknown).mean())],
        "repository_equal_weight_incidence_bounds": project_bounds.tolist(),
        "first_red_age_quantiles": frame.first_red_age.quantile([.25, .5, .75]).tolist(),
        "unfinished_age_quantiles": frame.unresolved_age.quantile([.25, .5, .75]).tolist(),
        "matrix_size_quantiles": frame["size"].quantile([.25, .5, .75]).tolist(),
        "unfinished_median": float(frame.unresolved.median()),
        "cancelled_share_of_unfinished_jobs": float(frame.cancelled.sum() / frame.unresolved.sum()),
    }


def measure(corpus):
    signatures, complete, native = cohorts(normalized(corpus))
    matched, donors, donor_indices = paired(native, complete, CONTEXT)
    keys = ["repo", "workflow", "run_id", "attempt", "stem"]
    target = pd.MultiIndex.from_frame(native[keys])
    matched_ids = pd.MultiIndex.from_frame(matched[keys])
    is_match = target.isin(matched_ids)
    has_context = pd.MultiIndex.from_frame(native[CONTEXT]).isin(pd.MultiIndex.from_frame(complete[CONTEXT]))
    assert len(matched) == int(is_match.sum()) and not np.any(is_match & ~has_context)
    all_outcomes = summarize(native)
    cohorts_by_support = {"strict": native.loc[is_match],
                         "same_context_outside_calipers": native.loc[has_context & ~is_match],
                         "no_same_context": native.loc[~has_context], "all_unmatched": native.loc[~is_match]}
    summaries = {name: summarize(frame) for name, frame in cohorts_by_support.items()}
    for cohort in summaries.values():
        cohort["group_fraction"] = cohort["groups"] / all_outcomes["groups"]
        cohort["unfinished_job_fraction"] = cohort["outcome_counts"]["unfinished_jobs"] / all_outcomes["outcome_counts"]["unfinished_jobs"]
    unmatched = cohorts_by_support["all_unmatched"]
    report = {
        "corpus": corpus,
        "signatures_before_eligibility_filters": signatures,
        "eligible": all_outcomes,
        "subsets": summaries,
        "repositories_without_strict_match": int(native.repo.nunique() - matched.repo.nunique()),
        "groups_in_repositories_without_strict_match": int((~native.repo.isin(matched.repo)).sum()),
        "distinct_complete_donors": len(set(donor_indices)),
        "observed_late_failures_in_unmatched": int(unmatched.late_failures.sum()),
        "projected_donor_unfinished_failure_rate": float(donors.late_failures.sum() / donors.unresolved.sum()),
    }
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", choices=("icse24", "october25"))
    args = parser.parse_args()
    report = measure(args.corpus)
    (HERE / f"{args.corpus}-native-coverage.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    for name, subset in {"eligible": report["eligible"], **report["subsets"]}.items():
        lo, hi = subset["outcome_counts"]["unfinished_failure_rate"]
        print(f"{args.corpus} {name}: {subset['groups']:,} groups, {subset['outcome_counts']['unfinished_jobs']:,} "
              f"unfinished jobs, rate interval [{lo:.1%}, {hi:.1%}]", flush=True)


if __name__ == "__main__":
    main()
