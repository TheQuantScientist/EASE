"""Fit historical job models and evaluate randomized continuation on frozen traces."""

import argparse
import csv
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from policy import allocate_groups, exact_check


ROOT = Path(__file__).resolve().parent
DATA, RESULTS = ROOT / "data", ROOT / "results"
KEY = ["repo", "workflow", "run_id", "attempt", "stem"]
BUDGETS = (0.1, 0.2, 0.3, 0.5)


def grouped_sum(x, index, n):
    return np.bincount(index, weights=x, minlength=n)


def load(corpus, sensitivity):
    matrix = "parallel" if sensitivity == "parallel" else "matrix"
    jobs = pd.read_csv(DATA / f"{corpus}-{matrix}-jobs.csv.gz", low_memory=False, keep_default_na=False)
    if sensitivity != "queued":
        jobs = jobs[jobs.firstred_inflight.eq(1)].copy()
    jobs["cut"] = jobs.red
    if sensitivity == "grace_five":
        jobs["cut"] = jobs.red + 5
    jobs["hidden"] = jobs.end.gt(jobs.cut)
    jobs["at_risk_cost"] = jobs.end - np.maximum(jobs.start, jobs.cut)
    jobs["elapsed"] = (jobs.cut - jobs.start).clip(lower=0)
    jobs["elapsed_band"] = np.searchsorted([15, 60, 180, 600, 1800, 7200], jobs.elapsed.to_numpy())
    return jobs


def prevalence(jobs, rng):
    jobs = jobs.assign(hidden_fail=jobs.hidden & jobs.failed.eq(1))
    groups = jobs.groupby(KEY, sort=False, observed=True).agg(
        failures=("failed", "sum"), masked=("hidden_fail", "sum"), hidden_jobs=("hidden", "sum"),
        jobs=("job_id", "size"),
    ).reset_index()
    groups["mask_group"] = groups.masked.gt(0)
    groups["groups"] = 1
    columns = ["failures", "masked", "mask_group", "groups", "jobs", "hidden_jobs"]
    repo_frame = groups.groupby("repo", observed=True)[columns].sum()
    block = repo_frame.to_numpy(dtype=np.int64)
    draw = rng.integers(0, len(block), (4096, len(block)))
    sums = block[draw].sum(axis=1)
    data = {col: int(value) for col, value in zip(columns, block.sum(axis=0))}
    for name, num, den in [("failure_mask", 1, 0), ("group_mask", 2, 3), ("job_mask", 5, 4)]:
        data[name] = float(block.sum(axis=0)[num] / block.sum(axis=0)[den])
        data[name + "_repo_bootstrap95"] = np.quantile(sums[:, num] / sums[:, den], [.025, .975]).tolist()
    data["repositories"] = len(repo_frame)
    return data


def smooth(training, target, keys, outcome, prior, strength):
    samples = training.assign(weighted=training.weight * training[outcome])
    by_key = samples.groupby(keys, sort=False, observed=True).agg(
        w=("weight", "sum"), w_outcome=("weighted", "sum"),
    )
    indices = pd.MultiIndex.from_frame(target[keys]) if len(keys) > 1 else pd.Index(target[keys[0]])
    aligned = by_key.reindex(indices).fillna(0)
    total = aligned.w.to_numpy()
    return (aligned.w_outcome.to_numpy() + strength * prior) / (total + strength)


def prediction_model(train, hidden, rng):
    selected = ~train.hidden | (rng.random(len(train)) < 0.2)
    observed = train[selected].copy()
    observed["weight"] = np.where(observed.hidden, 5.0, 1.0)
    audits = observed[observed.hidden].copy()
    if audits.empty:
        raise ValueError("Training requires audited unfinished jobs")
    audits["residual"] = audits.at_risk_cost.clip(lower=1, upper=audits.at_risk_cost.quantile(.99))
    visible = observed[~observed.hidden]
    visible_prior = (visible.failed.sum() + 1) / (len(visible) + 2)
    pooled_risk = (np.dot(audits.weight, audits.failed) + 10 * visible_prior) / (audits.weight.sum() + 10)
    pooled_time = np.average(audits.residual, weights=audits.weight)
    history_risk = smooth(audits, hidden, ["elapsed_band"], "failed", pooled_risk, 200)
    history_risk = smooth(audits, hidden, ["repo", "workflow", "stem"], "failed", history_risk, 50)
    history_risk = smooth(audits, hidden, ["repo", "workflow", "name"], "failed", history_risk, 25)
    history_time = smooth(audits, hidden, ["elapsed_band"], "residual", pooled_time, 200)
    history_time = smooth(audits, hidden, ["repo", "workflow", "name", "elapsed_band"], "residual", history_time, 50)
    return np.clip(history_risk, .005, .995), np.maximum(history_time, 1), float(pooled_risk), len(audits)


def design_variance(y, m, p, groups, cluster):
    residual = y - m
    if not cluster:
        return float(np.sum((1 - p) / p * residual**2))
    starts = np.flatnonzero(np.r_[True, groups[1:] != groups[:-1]])
    return float(np.sum((1 - p[starts]) / p[starts] * np.add.reduceat(residual, starts)**2))


def tables(jobs, seed, repeats, sensitivity):
    rng = np.random.default_rng(seed)
    all_stats = prevalence(jobs, rng)
    cut = int(jobs.drop_duplicates(KEY).red.quantile(.7))
    train = jobs[jobs.end.lt(cut - 86400)].copy()
    holdout = jobs[jobs.red.ge(cut)].copy()
    held_stats = prevalence(holdout, rng)
    hidden = holdout[holdout.hidden].sort_values(KEY, kind="stable").copy()
    if hidden.empty:
        raise ValueError("The held-out data contain no unfinished jobs")
    group = hidden.groupby(KEY, sort=False, observed=True).ngroup().to_numpy()
    starts = np.flatnonzero(np.r_[True, group[1:] != group[:-1]])
    repo, repo_names = pd.factorize(hidden.repo, sort=True)
    repo_counts = np.bincount(repo)
    n_repos = len(repo_counts)
    y = hidden.failed.to_numpy(dtype=float)
    cost = hidden.at_risk_cost.to_numpy(dtype=float)
    count = len(y)
    y_total = y.sum()
    repo_truth = grouped_sum(y, repo, n_repos) / repo_counts
    risk, predicted_time, pooled, training_audits = prediction_model(train, hidden, rng)
    reference = {**all_stats, "holdout": held_stats, "holdout_cut_unix": cut,
                 "training_audits": training_audits, "hidden_jobs_holdout": count,
                 "holdout_repositories_with_hidden_jobs": n_repos, "holdout_post_red_seconds": int(cost.sum()),
                 "holdout_hidden_failures": int(y_total), "pooled_risk": pooled,
                 "risk_brier": float(np.mean((y - risk)**2)), "pooled_brier": float(np.mean((y - pooled)**2)),
                 "risk_duration_absolute_error_seconds": float(np.mean(np.abs(cost - predicted_time)))}
    primary = sensitivity == "primary"
    budgets = BUDGETS if primary else (.2,)
    configurations = []
    for budget in budgets:
        flat = np.full(count, budget)
        adapt = allocate_groups(predicted_time, risk, budget, starts)
        zero, pool = np.zeros(count), np.full(count, pooled)
        specs = [("sentinel_ht", flat, zero, True), ("uniform_ht", flat, zero, False),
                 ("uniform_model", flat, risk, False), ("allocated_model", adapt, risk, False)]
        if primary:
            equal_time = allocate_groups(np.ones(count), risk, budget, starts)
            pooled_risk = allocate_groups(predicted_time, pool, budget, starts)
            # Diagnostic price matching uses retrospective runner seconds only to choose
            # the comparator's scalar budget. It is deliberately excluded from deployment.
            matched = np.full(count, np.dot(adapt, cost) / cost.sum())
            specs.extend([
                ("sentinel_model", flat, risk, True), ("uniform_pooled_model", flat, pool, False),
                ("allocated_no_time", equal_time, risk, False),
                ("allocated_pooled_risk", pooled_risk, risk, False),
                ("uniform_cost_matched", matched, risk, False),
            ])
        for method, p, m, cluster in specs:
            configurations.append((budget, method, p, m, cluster))
    reference["analytic"] = [{"budget": budget, "method": method,
                               "expected_cost": float(np.dot(p, cost) / cost.sum()),
                               "model_expected_cost": float(np.dot(p, predicted_time) / predicted_time.sum()),
                               "pooled_rate_sd": np.sqrt(design_variance(y, m, p, group, cluster)) / count}
                              for budget, method, p, m, cluster in configurations]
    reference["naive_zero_mae_pooled"] = float(y_total / count)
    reference["naive_zero_mae_repo"] = float(repo_truth.mean())
    completed = holdout[~holdout.hidden]
    completed_rate = completed.failed.mean()
    completed_by_repo = completed.groupby("repo", observed=True).failed.mean().reindex(repo_names)
    reference["complete_case_mae_pooled"] = float(abs(completed_rate - y_total/count))
    reference["complete_case_mae_repo"] = float(np.mean(np.abs(completed_by_repo.fillna(completed_rate).to_numpy()-repo_truth)))
    reference["prediction_only_mae_pooled"] = float(abs(risk.sum()-y_total)/count)
    reference["prediction_only_mae_repo"] = float(np.mean(np.abs(grouped_sum(risk, repo, n_repos)/repo_counts - repo_truth)))

    def one_replay(index):
        sample_rng = np.random.default_rng([seed, 8743, index])
        unit_draw = sample_rng.random(count)
        cluster_draw = sample_rng.random(len(starts))[group]
        output = []
        for budget, method, p, m, cluster in configurations:
            selected = (cluster_draw if cluster else unit_draw) < p
            estimated = m.copy()
            estimated[selected] += (y[selected] - m[selected]) / p[selected]
            repo_estimate = grouped_sum(estimated, repo, n_repos) / repo_counts
            audited_rate = float(y[selected].mean()) if selected.any() else float("nan")
            output.append([sensitivity, index, budget, method, float(estimated.sum() - y_total) / count,
                           float(np.mean(np.abs(repo_estimate - repo_truth))),
                           float(np.sum(cost[selected]) / cost.sum()), audited_rate,
                           int(selected.sum()), int(y[selected].sum())])
        return output

    workers = min(os.cpu_count() or 1, repeats)
    with ThreadPoolExecutor(max_workers=workers) as executor:
        rows = list(executor.map(one_replay, range(repeats)))
    reference["workers"] = workers
    reference["repetitions"] = repeats
    return reference, [row for block in rows for row in block]


def run(corpus, repeats, sensitivities):
    RESULTS.mkdir(exist_ok=True)
    rows = []
    summary = {}
    for name in sensitivities:
        jobs = load(corpus, name)
        actual = repeats if name == "primary" else min(repeats, 64)
        summary[name], data = tables(jobs, 250612 if corpus == "icse24" else 251016, actual, name)
        rows.extend(data)
        print(f"{corpus} {name}: {summary[name]['groups']} full-label groups, "
              f"{summary[name]['holdout']['groups']} held out, "
              f"{summary[name]['failure_mask']:.1%} of failed jobs hidden", flush=True)
    (RESULTS / f"{corpus}-summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    with (RESULTS / f"{corpus}-replays.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["sensitivity", "rep", "budget", "method", "pooled_error", "repo_mae", "cost_fraction",
                         "audited_rate", "observed", "observed_failures"])
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", choices=["icse24", "october25", "verify"])
    parser.add_argument("--repeats", type=int, default=128)
    parser.add_argument("--primary-only", action="store_true")
    args = parser.parse_args()
    if args.repeats <= 0:
        parser.error("--repeats must be positive")
    if args.corpus == "verify":
        RESULTS.mkdir(exist_ok=True)
        count = exact_check()
        (RESULTS / "exact-check.json").write_text(json.dumps({"audit_assignments": count}) + "\n", encoding="utf-8")
        print(f"Checked {count} exact assignments")
    else:
        run(args.corpus, args.repeats, ["primary"] if args.primary_only else ["primary", "grace_five", "queued", "parallel"])


if __name__ == "__main__":
    main()
