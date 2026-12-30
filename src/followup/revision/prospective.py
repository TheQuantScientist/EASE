"""Estimate repository precision of online sampling with exactly 20% expected cost."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from replay import KEY, load, prediction_model

DRAWS = 2048
BLOCK = 5
P = 1 / BLOCK
HERE = Path(__file__).resolve().parent


def allocations(hidden):
    repo, names = pd.factorize(hidden.repo, sort=True)
    positions = hidden.groupby("repo", sort=False).cumcount().to_numpy()
    repo_batch = pd.MultiIndex.from_arrays([repo, positions // BLOCK])
    batches = pd.factorize(repo_batch, sort=False)[0]
    incident = pd.factorize(pd.MultiIndex.from_frame(hidden[KEY]), sort=False)[0]
    return repo, names, batches, positions % BLOCK, incident


def rounded(rng, incident, sizes, segment_start):
    # Stable sorting first by incident and then by fresh uniform priority.
    order = np.lexsort((rng.random(len(incident)), incident))
    lengths = sizes // BLOCK + (rng.integers(BLOCK, size=len(sizes)) < sizes % BLOCK)
    chosen = np.empty(len(incident), dtype=bool)
    chosen[order] = np.arange(len(incident)) - segment_start[incident] < lengths[incident]
    return chosen


def bootstrap(gains, rng):
    sample = rng.integers(len(gains), size=(4096, len(gains)))
    return np.quantile(gains[sample].mean(axis=1), [.025, .975]).tolist()


def policy_summary(result, duration, sizes, names, month, months, estimates, p):
    bands = {"all": sizes > 0, "1-10": sizes <= 10, "11-30": (sizes > 10) & (sizes <= 30),
             "31+": sizes > 30}
    return {
        "expected_spend": float(np.dot(duration, np.full(len(duration), p)) / duration.sum()),
        "draw_spend_mean": float(result["spend"].mean()),
        "draw_spend_central95": np.quantile(result["spend"], [.025, .975]).tolist(),
        "monthly_mean_spend_range": [float(result["monthly"].mean(axis=0).min()),
                                     float(result["monthly"].mean(axis=0).max())],
        "monthly_spend": [{"month": period, "jobs": int((month == i).sum()),
                           "post_red_hours": float(duration[month == i].sum() / 3600),
                           "draw_mean": float(result["monthly"][:, i].mean()),
                           "draw_central95": np.quantile(result["monthly"][:, i], [.025, .975]).tolist()}
                          for i, period in enumerate(months)],
        "minimum_audit_probability": p,
        "mean_no_audit_fraction": float(result["empty"].mean()),
        "mean_repository_audit_count": float(result["counts"].mean()),
        "by_forecast": {
            key: {
                "pooled_mae": float(result[key]["pooled"].mean()),
                "pooled_bias": float(result[key]["bias"].mean()),
                "logically_projected_repository_mae": {
                    band: float(result[key]["projected"][:, select].mean())
                    for band, select in bands.items() if select.any()
                },
                "logically_projected_pooled_mae": float(result[key]["projected_pooled"].mean()),
                "repository_mae": {band: float(result[key]["repo"][:, select].mean())
                                   for band, select in bands.items() if select.any()},
                "repositories_in_band": {band: int(select.sum()) for band, select in bands.items()},
                "repository_mae_average_by_repo": dict(zip(names, result[key]["repo"].mean(axis=0).tolist())),
            } for key in estimates
        },
    }


def measure(corpus):
    population = load(corpus, "primary")
    cut = int(population.drop_duplicates(KEY).red.quantile(.7))
    last_end = population.groupby(KEY, sort=False).end.transform("max")
    train = population.loc[last_end.lt(cut - 86400)]
    hidden = population.loc[population.red.ge(cut) & population.hidden].sort_values(
        ["red", *KEY, "job_id"], kind="stable")
    training_rng, draws_rng, boot_rng = map(np.random.default_rng,
        np.random.SeedSequence([89251, int(corpus == "october25")]).spawn(3))
    prediction, _, _, _ = prediction_model(train, hidden, training_rng)
    prediction = np.asarray(prediction)
    repo, names, batches, slots, incident = allocations(hidden)
    repo_sizes = np.bincount(repo)
    incident_sizes = np.bincount(incident)
    offsets = np.cumsum(incident_sizes) - incident_sizes
    duration = hidden.at_risk_cost.to_numpy(dtype=float)
    failure = hidden.failed.to_numpy(dtype=float)
    true_repo_rate = np.bincount(repo, weights=failure) / repo_sizes
    month, months = pd.factorize(pd.to_datetime(hidden.red, unit="s").dt.strftime("%Y-%m"), sort=True)
    month_cost = np.bincount(month, weights=duration)
    forecasts = {"historical": prediction, "fixed_half": np.full(len(hidden), .5)}
    estimates = {name: (failure - model) / P for name, model in forecasts.items()}
    model_totals = {name: np.bincount(repo, weights=model) for name, model in forecasts.items()}
    policies = ("independent", "incident_quota", "repository_blocks")
    data = {
        policy: {
            "spend": np.empty(DRAWS), "monthly": np.empty((DRAWS, len(months))),
            "counts": np.empty(DRAWS), "empty": np.empty(DRAWS),
            **{key: {"repo": np.empty((DRAWS, len(names))), "pooled": np.empty(DRAWS),
                     "bias": np.empty(DRAWS), "projected": np.empty((DRAWS, len(names))),
                     "projected_pooled": np.empty(DRAWS)} for key in estimates}
        } for policy in policies
    }

    for i in range(DRAWS):
        selections = {
            "independent": draws_rng.random(len(hidden)) < P,
            "incident_quota": rounded(draws_rng, incident, incident_sizes, offsets),
            "repository_blocks": draws_rng.integers(BLOCK, size=int(batches.max()) + 1)[batches] == slots,
        }
        for label, selected in selections.items():
            state = data[label]
            monthly_cost = np.bincount(month[selected], weights=duration[selected], minlength=len(months))
            state["monthly"][i] = monthly_cost / month_cost
            state["spend"][i] = monthly_cost.sum() / duration.sum()
            counts = np.bincount(repo[selected], minlength=len(names))
            state["counts"][i] = counts.mean()
            state["empty"][i] = (counts == 0).mean()
            observed_failures = np.bincount(repo[selected], weights=failure[selected], minlength=len(names))
            lower = observed_failures / repo_sizes
            upper = (observed_failures + repo_sizes - counts) / repo_sizes
            for forecast, residual in estimates.items():
                correction = np.bincount(repo[selected], weights=residual[selected], minlength=len(names))
                estimate = (model_totals[forecast] + correction) / repo_sizes
                error = estimate - true_repo_rate
                pooled = float(np.average(error, weights=repo_sizes))
                state[forecast]["repo"][i] = np.abs(error)
                state[forecast]["pooled"][i] = abs(pooled)
                state[forecast]["bias"][i] = pooled
                projected_error = np.clip(estimate, lower, upper) - true_repo_rate
                state[forecast]["projected"][i] = np.abs(projected_error)
                state[forecast]["projected_pooled"][i] = abs(float(np.average(projected_error, weights=repo_sizes)))

    report = {"corpus": corpus, "cut": cut, "draws": DRAWS, "training_rows": len(train),
              "unfinished_jobs": len(hidden), "repositories": len(names), "incidents": len(incident_sizes),
              "results": {label: policy_summary(state, duration, repo_sizes, names, month, months,
                                                estimates, P) for label, state in data.items()},
              "comparisons": {}}
    batch_repo = np.empty(int(batches.max()) + 1, dtype=int)
    batch_repo[batches] = repo
    for forecast, residual in estimates.items():
        independent_var = P * (1 - P) * np.bincount(repo, weights=residual**2)
        block_total = np.bincount(batches, weights=residual)
        block_squares = np.bincount(batches, weights=residual**2)
        block_var = P * block_squares - P**2 * block_total**2
        blocked_repo_var = np.bincount(batch_repo, weights=block_var, minlength=len(names))
        gains = {}
        for reference in ("independent", "incident_quota"):
            differences = data[reference][forecast]["repo"] - data["repository_blocks"][forecast]["repo"]
            mean_by_repo = differences.mean(axis=0)
            gains[reference] = {"repo_mae_gain": float(mean_by_repo.mean()),
                                "repository_bootstrap95": bootstrap(mean_by_repo, boot_rng),
                                "mcse": float(differences.mean(axis=1).std(ddof=1) / np.sqrt(DRAWS))}
            projected = (data[reference][forecast]["projected"]
                         - data["repository_blocks"][forecast]["projected"]).mean(axis=0)
            gains[reference]["projected_repo_mae_gain"] = float(projected.mean())
            gains[reference]["projected_repository_bootstrap95"] = bootstrap(projected, boot_rng)
        report["comparisons"][forecast] = {
            "repo_mae_gain_vs": gains,
            "exact_mean_repository_sd": {
                "independent": float((np.sqrt(independent_var) / repo_sizes).mean()),
                "repository_blocks": float((np.sqrt(np.maximum(blocked_repo_var, 0)) / repo_sizes).mean()),
            },
            "exact_pooled_sd": {"independent": float(np.sqrt(independent_var.sum()) / len(hidden)),
                                "repository_blocks": float(np.sqrt(max(0, block_var.sum())) / len(hidden))},
        }
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", choices=("icse24", "october25"))
    args = parser.parse_args()
    report = measure(args.corpus)
    (HERE / f"{args.corpus}-prospective.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    for name, result in report["results"].items():
        estimate = result["by_forecast"]["historical"]
        print(f"{args.corpus} {name}: repo MAE {estimate['repository_mae']['all']:.2%}, "
              f"pooled MAE {estimate['pooled_mae']:.2%}, spend {result['draw_spend_mean']:.2%}", flush=True)
    print(json.dumps(report["comparisons"], indent=2), flush=True)


if __name__ == "__main__":
    main()
