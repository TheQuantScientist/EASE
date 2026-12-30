"""Evaluate how often a post-failure audit witnesses another failure in the same run."""

import itertools
import json
import math
import os
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache

import numpy as np
import pandas as pd

from policy import quota_parts
from replay import BUDGETS, KEY, RESULTS, load, prediction_model, prevalence


DEADLINES = (0, 15, 30, 60, 120, 300, 600, 1800)
METHODS = ("sentinel", "independent", "quota")
COLUMNS = ["corpus", "draw", "budget", "policy", "runner_time_fraction", "witness_60s", "witness_eventually",
           "no_audit", "unassisted_error", "assisted_error"]


@lru_cache(maxsize=None)
def quota_miss(n, h, p):
    base, fraction = quota_parts(n, p)
    denominator = math.comb(n, h)
    miss_base = math.comb(n - base, h) / denominator
    miss_next = math.comb(n - base - 1, h) / denominator if base < n else 0.
    return (1 - fraction) * miss_base + fraction * miss_next


def witness(n, h, p):
    quota = np.fromiter((1 - quota_miss(int(size), int(count), p) for size, count in zip(n, h)),
                        dtype=float, count=len(n))
    return p * (h > 0), -np.expm1(h * np.log1p(-p)), quota


def pair_probability(n, p):
    base, fraction = quota_parts(n, p)
    denominator = n * (n - 1)
    numerator = base * (base - 1) + 2 * base * fraction
    return np.divide(numerator, denominator, out=np.full(n.shape, p**2), where=denominator != 0)


def assignment_variance(values, starts, n, p):
    square = np.add.reduceat(values**2, starts)
    cross = np.add.reduceat(values, starts)**2 - square
    independent = (1 - p) / p * square.sum()
    quota = independent + np.dot((pair_probability(n, p) - p**2) / p**2, cross)
    sentinel = (1 - p) / p * np.sum(square + cross)
    return dict(zip(METHODS, (float(sentinel), float(independent), float(quota))))


def check_math():
    cases = 0
    for n in range(1, 10):
        for p in BUDGETS:
            base, fraction = quota_parts(n, p)
            for h in range(n + 1):
                labels = np.arange(n) < h
                expected_witness = witness(np.array([n]), np.array([h]), p)
                expected_variance = assignment_variance(labels.astype(float), np.array([0]), np.array([n]), p)
                inclusion = np.zeros((3, n))
                detections, variances = np.zeros(3), np.zeros(3)
                for selected_jobs in itertools.product((False, True), repeat=n):
                    selected = np.asarray(selected_jobs)
                    k = int(selected.sum())
                    quota_mass = ((1 - fraction) if k == base else fraction if k == base + 1 else 0.) / math.comb(n, k)
                    sentinel_mass = (1 - p) if not k else p if k == n else 0.
                    mass = np.array((sentinel_mass, p**k * (1 - p)**(n - k), quota_mass))
                    observed = int((labels & selected).sum())
                    inclusion[:, selected] += mass[:, None]
                    detections += mass * (observed > 0)
                    variances += mass * (observed / p - h)**2
                    cases += 1
                assert np.allclose(inclusion, p, atol=1e-12, rtol=0)
                assert np.allclose(detections, np.ravel(expected_witness), atol=1e-12, rtol=0)
                assert np.allclose(variances, list(expected_variance.values()), atol=1e-10, rtol=0)
                assert detections[2] >= detections[1] - 1e-12 >= detections[0] - 2e-12
    return cases


def evaluate(corpus, draws):
    cohort = load(corpus, "primary")
    cut = int(cohort.drop_duplicates(KEY).red.quantile(.7))
    holdout = cohort[cohort.red.ge(cut)]
    mixed_flags = holdout.groupby(KEY, observed=True).failed.min().eq(0).rename("mixed")
    hidden = holdout[holdout.hidden].sort_values(KEY, kind="stable").merge(mixed_flags, on=KEY, validate="many_to_one")
    group = hidden.groupby(KEY, sort=False, observed=True).ngroup().to_numpy()
    starts = np.flatnonzero(np.r_[True, group[1:] != group[:-1]])
    n = np.bincount(group)
    labels = hidden.failed.to_numpy(dtype=float)
    cost = hidden.at_risk_cost.to_numpy(dtype=float)
    is_mixed = hidden.mixed.to_numpy()[starts]
    late_finish = np.where(labels, cost, np.inf)
    h = np.add.reduceat(labels, starts)
    eligible = h > 0
    mixed = eligible & is_mixed
    h_at = [np.add.reduceat(late_finish <= t, starts) for t in DEADLINES]
    # Use the original risk model and training-row selection sequence, including
    # the bootstrap draws consumed before the predictor is fitted in replay.py.
    rng = np.random.default_rng(250612 if corpus == "icse24" else 251016)
    prevalence(cohort, rng)
    prevalence(holdout, rng)
    forecasts, _, _, _ = prediction_model(cohort[cohort.end.lt(cut - 86400)], hidden, rng)
    theoretical = {}
    for p in BUDGETS:
        base, fraction = quota_parts(n, p)
        empty = (np.full(len(n), 1 - p), (1 - p)**n, np.where(base == 0, 1 - fraction, 0.))
        eventual = witness(n, h, p)
        horizons = [witness(n, remaining, p) for remaining in h_at]
        raw_variance = assignment_variance(labels, starts, n, p)
        adjusted_variance = assignment_variance(labels - forecasts, starts, n, p)
        theoretical[str(p)] = {method: {
            "runner_time_fraction": p,
            "witness_eventually": float(eventual[j][eligible].mean()),
            "mixed_witness_eventually": float(eventual[j][mixed].mean()),
            "no_audit": float(empty[j].mean()),
            "by_deadline": [float(value[j][eligible].mean()) for value in horizons],
            "unassisted_variance": raw_variance[method],
            "assisted_variance": adjusted_variance[method],
        } for j, method in enumerate(METHODS)}

    def replay(draw):
        rng = np.random.default_rng([923526, draw, int(corpus == "october25")])
        ranks = rng.random(len(hidden))
        group_draw = rng.random(len(n))
        order = np.lexsort((ranks, group))
        position = np.empty_like(order)
        position[order] = np.arange(len(order)) - np.repeat(starts, n)
        rows = []
        for p in BUDGETS:
            base, fraction = quota_parts(n, p)
            size = base + (group_draw < fraction)
            designs = (group_draw[group] < p, ranks < p, position < size[group])
            for method, selected in zip(METHODS, designs):
                first = np.minimum.reduceat(np.where(selected, late_finish, np.inf), starts)[eligible]
                rows.append((corpus, draw, p, method, cost[selected].sum() / cost.sum(),
                             np.mean(first <= 60), np.isfinite(first).mean(),
                             (np.add.reduceat(selected, starts) == 0).mean(),
                             (labels[selected].sum() / p - labels.sum()) / len(labels),
                             ((labels - forecasts)[selected].sum() / p - (labels - forecasts).sum()) / len(labels)))
        return rows

    with ThreadPoolExecutor(max_workers=os.cpu_count() or 1) as executor:
        rows = [row for result in executor.map(replay, range(draws)) for row in result]
    data = pd.DataFrame(rows, columns=COLUMNS)
    sampled = {}
    for (budget, method), block in data.groupby(["budget", "policy"]):
        sampled.setdefault(str(budget), {})[method] = {
            field: float(block[field].mean()) for field in ("runner_time_fraction", "witness_60s", "witness_eventually", "no_audit")}
        sampled[str(budget)][method].update({field + "_mae": float(block[field].abs().mean())
            for field in ("unassisted_error", "assisted_error")})
    return {"held_out_groups": len(holdout.drop_duplicates(KEY)), "unfinished_groups": len(n),
            "groups_with_hidden_failures": int(eligible.sum()), "mixed_groups_with_hidden_failures": int(mixed.sum()),
            "median_first_hidden_failure_seconds": float(np.median(np.minimum.reduceat(late_finish, starts)[eligible])),
            "analytic": theoretical, "replay": sampled}, data


def main():
    RESULTS.mkdir(exist_ok=True)
    draws = 256
    result = {"deadlines_s": DEADLINES, "draws": draws, "exhaustive_assignments": check_math()}
    for corpus in ("icse24", "october25"):
        result[corpus], data = evaluate(corpus, draws)
        data.to_csv(RESULTS / f"{corpus}-incident-replays.csv.gz", index=False,
                    compression={"method": "gzip", "compresslevel": 3, "mtime": 1})
        print(corpus, result[corpus]["groups_with_hidden_failures"], "incidents with an additional failure", flush=True)
    (RESULTS / "incident-discovery.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
