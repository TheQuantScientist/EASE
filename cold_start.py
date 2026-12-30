"""Evaluate probability audits for repositories with no training history."""

import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from replay import KEY, RESULTS, grouped_sum, load, prediction_model


BUDGET = .2
DRAWS = 512
FOLDS = 5
EMBARGO_SECONDS = 86400
CORPORA = ("icse24", "october25")


def repository_forecasts(jobs, hidden, cut):
    """Fit the original model separately for each repository holdout fold."""
    names = np.sort(jobs.repo.unique())
    permutation = np.random.default_rng(82173).permutation(names)
    membership = {name: rank % FOLDS for rank, name in enumerate(permutation)}
    prior = jobs[jobs.end.lt(cut - EMBARGO_SECONDS)]
    train_folds = prior.repo.map(membership).to_numpy()
    test_folds = hidden.repo.map(membership).to_numpy()
    forecast = np.empty(len(hidden))
    pooled_forecast = np.empty(len(hidden))
    folds = []
    for fold in range(FOLDS):
        training = prior.loc[train_folds != fold]
        test = test_folds == fold
        target = hidden.loc[test]
        if not set(training.repo).isdisjoint(target.repo):
            raise ValueError("Target repository in cold-start training data")
        rng = np.random.default_rng([16213, fold])
        forecast[test], _, pooled_forecast[test], audits = prediction_model(training, target, rng)
        folds.append({"training_repositories": int(training.repo.nunique()),
                      "test_repositories": int(target.repo.nunique()),
                      "training_audits": audits, "unfinished_jobs": len(target)})
    return forecast, pooled_forecast, folds


def replay(hidden, forecasts, seed):
    labels = hidden.failed.to_numpy(dtype=float)
    cost = hidden.at_risk_cost.to_numpy(dtype=float)
    repo, names = pd.factorize(hidden.repo, sort=True)
    n = np.bincount(repo)
    residuals = {key: labels - prediction for key, prediction in forecasts.items()}
    squared = {key: residual**2 for key, residual in residuals.items()}
    original = np.random.default_rng(seed)
    results = {key: np.empty((DRAWS, 2)) for key in forecasts}
    spend = np.empty(DRAWS)
    for draw in range(DRAWS):
        audited = original.random(len(labels)) < BUDGET
        factor = audited / BUDGET - 1
        spend[draw] = cost[audited].sum() / cost.sum()
        for key, residual in residuals.items():
            error = factor * residual
            results[key][draw] = (abs(error.mean()),
                                  np.mean(np.abs(grouped_sum(error, repo, len(n)) / n)))

    scores = {}
    for key, square in squared.items():
        absolute_errors = results[key]
        benchmark = results["half"]
        per_repository = grouped_sum(square, repo, len(n))
        half_per_repository = grouped_sum(squared["half"], repo, len(n))
        scores[key] = {
            "brier": float(square.mean()),
            "rate_sd_exact": float(np.sqrt((1 - BUDGET) / BUDGET * square.sum()) / len(labels)),
            "pooled_mae": float(absolute_errors[:, 0].mean()),
            "repository_mae": float(absolute_errors[:, 1].mean()),
            "repos_better_than_half": int((per_repository < half_per_repository).sum()),
            "repos_worse_than_half": int((per_repository > half_per_repository).sum()),
            "paired_gain_over_half_pooled_mae": float((benchmark[:, 0] - absolute_errors[:, 0]).mean()),
            "paired_gain_over_half_repository_mae": float((benchmark[:, 1] - absolute_errors[:, 1]).mean()),
        }
    return {"unfinished_jobs": len(labels), "test_repositories": len(names),
            "mean_audit_spend": float(spend.mean()),
            "central_spend_interval": np.quantile(spend, [.025, .975]).tolist(),
            "prediction_only_pooled_mae": float(abs(residuals["elapsed"].mean())),
            "prediction_only_repository_mae": float(np.mean(np.abs(grouped_sum(residuals["elapsed"], repo, len(n)) / n))),
            "estimators": scores}


def evaluate(corpus, cohorts):
    jobs = cohorts[corpus]
    cut = int(jobs.drop_duplicates(KEY).red.quantile(.7))
    target = jobs.loc[jobs.red.ge(cut) & jobs.hidden].sort_values(KEY, kind="stable")
    elapsed, pooled, folds = repository_forecasts(jobs, target, cut)
    forecasts = {"unassisted": np.zeros(len(target)), "half": np.full(len(target), .5),
                 "pooled": pooled, "elapsed": elapsed}
    transfer = {}
    if corpus == "october25":
        earlier = cohorts["icse24"]
        train = earlier.loc[earlier.end.lt(cut - EMBARGO_SECONDS)]
        if not set(train.repo).isdisjoint(jobs.repo):
            raise ValueError("The transfer archives share a repository")
        rng = np.random.default_rng(847303)
        forecasts["from_icse24"], _, pool, audits = prediction_model(train, target, rng)
        transfer = {"source": "icse24", "training_repositories": int(train.repo.nunique()),
                    "training_audits": audits, "last_training_outcome_unix": int(train.end.max()),
                    "source_pooled_forecast": pool}
    report = replay(target, forecasts, seed=568100 + CORPORA.index(corpus))
    return {"cut_unix": cut, "folds": folds, "forward_transfer": transfer, **report}


def main():
    with ThreadPoolExecutor(max_workers=len(CORPORA)) as workers:
        jobs = {corpus: workers.submit(load, corpus, "primary") for corpus in CORPORA}
        cohorts = {corpus: job.result() for corpus, job in jobs.items()}
        assessments = {corpus: workers.submit(evaluate, corpus, cohorts) for corpus in CORPORA}
        scores = {corpus: future.result() for corpus, future in assessments.items()}
    report = {"budget": BUDGET, "draws": DRAWS, "repository_folds": FOLDS, **scores}
    (RESULTS / "cold-start.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
