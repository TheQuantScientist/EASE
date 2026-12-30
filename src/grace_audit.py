"""Compare a fixed grace period with probability audits on the original holdouts."""

import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from replay import BUDGETS, KEY, RESULTS, load


def grace_for_budget(duration, fraction):
    """Invert the piecewise linear sum of min(duration, grace)."""
    seconds, counts = np.unique(duration, return_counts=True)
    remaining = len(duration) - counts.cumsum()
    spend = (seconds * counts).cumsum() + seconds * remaining
    return float(np.interp(fraction * spend[-1], np.r_[0, spend], np.r_[0, seconds]))


def evaluate(corpus, audit):
    jobs = load(corpus, "primary")
    cut = int(jobs.drop_duplicates(KEY).red.quantile(.7))
    last_finish = jobs.groupby(KEY, sort=False).end.transform("max")
    training = jobs.loc[jobs.hidden & last_finish.lt(cut - 86400), "at_risk_cost"].to_numpy()
    holdout = jobs.loc[jobs.red.ge(cut)]
    hidden = holdout.loc[holdout.hidden]
    duration = hidden.at_risk_cost.to_numpy()
    group = hidden.groupby(KEY, sort=False).ngroup().to_numpy()
    failed = hidden.failed.eq(1).to_numpy()
    failed_duration = duration[failed]
    failed_group = group[failed]
    first_extra = np.full(group.max() + 1, np.inf)
    np.minimum.at(first_extra, failed_group, failed_duration)
    eligible = np.isfinite(first_extra)
    first_observable = first_extra[eligible]
    assert len(first_observable) == audit["groups_with_hidden_failures"]
    total = float((holdout.end - holdout.start).sum())
    remaining = float(duration.sum())
    assert 0 < remaining <= total
    draws = np.random.default_rng([502930, int(corpus == "october25")]).random((256, len(failed_duration)))

    def score(grace):
        return {
            "grace_s": grace,
            "runner_time_fraction": float(np.minimum(duration, grace).sum() / remaining),
            "witness_60s": float((first_observable <= min(grace, 60)).mean()),
            "witness_eventually": float((first_observable <= grace).mean()),
        }

    def hybrid(grace, probability):
        later = failed_duration > grace

        def discovery(deadline):
            already_found = first_observable <= min(deadline, grace)
            late_groups = failed_group[later & (failed_duration <= deadline)]
            late_failures = np.bincount(late_groups, minlength=len(first_extra))[eligible]
            return float(np.where(already_found, 1., -np.expm1(late_failures * np.log1p(-probability))).mean())

        early_cost = np.minimum(duration, grace).sum()
        residual = (draws[:, later] < probability).sum(axis=1) / probability - later.sum()
        return {
            "grace_s": grace,
            "late_probability": probability,
            "runner_time_fraction": float((early_cost + probability * (remaining - early_cost)) / remaining),
            "witness_60s": discovery(60),
            "witness_eventually": discovery(np.inf),
            "unassisted_rate_sd": float(np.sqrt((1 - probability) / probability * later.sum()) / len(duration)),
            "unassisted_rate_mae": float(np.abs(residual).mean() / len(duration)),
        }

    budgets = {}
    minute_index = audit["deadlines_s"].index(60)
    for budget in BUDGETS:
        matched = score(grace_for_budget(duration, budget))
        assert np.isclose(matched["runner_time_fraction"], budget, rtol=0, atol=1e-12)
        historical = score(grace_for_budget(training, budget))
        quota = audit["analytic"][str(budget)]["quota"]
        late_probability = (budget / 2) / (1 - budget / 2)
        hybrid_matched = hybrid(grace_for_budget(duration, budget / 2), late_probability)
        hybrid_historical = hybrid(grace_for_budget(training, budget / 2), late_probability)
        assert np.isclose(hybrid_matched["runner_time_fraction"], budget, rtol=0, atol=1e-12)
        independent = audit["analytic"][str(budget)]["independent"]
        errors = (draws < budget).sum(axis=1) / budget - len(failed_duration)
        budgets[str(budget)] = {
            "grace_matched": matched,
            "grace_historical": historical,
            "hybrid_matched": hybrid_matched,
            "hybrid_historical": hybrid_historical,
            "independent_rate_sd": float(np.sqrt(independent["unassisted_variance"]) / len(duration)),
            "independent_rate_mae": float(np.abs(errors).mean() / len(duration)),
            "quota_advantage_eventually": quota["witness_eventually"] - matched["witness_eventually"],
            "quota_advantage_60s": quota["by_deadline"][minute_index] - matched["witness_60s"],
            "total_runner_time_saved_by_quota": (1 - budget) * remaining / total,
        }
    return {"eligible_incidents": len(first_observable), "complete_runner_seconds": total,
            "post_red_runner_seconds": remaining, "budgets": budgets}


def main():
    incident = json.loads((RESULTS / "incident-discovery.json").read_text(encoding="utf-8"))
    corpora = ("icse24", "october25")
    with ThreadPoolExecutor(max_workers=len(corpora)) as workers:
        futures = {
            corpus: workers.submit(evaluate, corpus, dict(incident[corpus], deadlines_s=incident["deadlines_s"]))
            for corpus in corpora
        }
        results = {corpus: future.result() for corpus, future in futures.items()}
    (RESULTS / "grace-audit.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
