"""Exact finite-population intervals for uniform post-failure continuation."""

import math
import os
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache

import numpy as np
import pandas as pd

from replay import KEY, RESULTS, load


def log_choose(n, k):
    return math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)


def cdf(population, total, drawn, observed):
    """Hypergeometric P[X <= observed], summing away from the mode."""
    failed = total
    passed = population - failed
    lower, upper = max(0, drawn - passed), min(drawn, failed)
    if observed < lower:
        return 0.0
    if observed >= upper:
        return 1.0
    mode = (drawn + 1) * (failed + 1) // (population + 2)
    below_mode = observed < mode
    value = observed if below_mode else observed + 1
    probability = math.exp(log_choose(failed, value) + log_choose(passed, drawn - value)
                           - log_choose(population, drawn))
    tail = probability
    step = -1 if below_mode else 1
    boundary = lower if below_mode else upper
    while value != boundary:
        if below_mode:
            probability *= (value * (passed - drawn + value)) / ((failed - value + 1) * (drawn - value + 1))
        else:
            probability *= ((failed - value) * (drawn - value)) / ((value + 1) * (passed - drawn + value + 1))
        updated = tail + probability
        if updated == tail:
            break
        tail = updated
        value += step
    return min(1.0, tail) if below_mode else max(0.0, 1 - tail)


@lru_cache(maxsize=131_072)
def confidence_set(population, drawn, observed):
    """Invert both exact .025 tails to bound the unknown population failure count."""
    if not 0 <= observed <= drawn <= population or population <= 0:
        raise ValueError("Invalid report counts")
    lower, upper = observed, population - drawn + observed
    if drawn == 0 or lower == upper:
        return lower, upper
    # Tolerance keeps decisions near the numeric threshold conservative.
    threshold = .025 - 1e-10
    left, right = lower, upper
    while left < right:
        middle = (left + right) // 2
        if cdf(population, population - middle, drawn, drawn - observed) >= threshold:
            right = middle
        else:
            left = middle + 1
    bottom = left
    left, right = lower, upper
    while left < right:
        middle = (left + right + 1) // 2
        if cdf(population, middle, drawn, observed) >= threshold:
            left = middle
        else:
            right = middle - 1
    return bottom, left


def exact_verify():
    checks = 0
    worst = 1.0
    for population in range(1, 22):
        for drawn in range(population + 1):
            for truth in range(population + 1):
                cases = [(x, math.comb(truth, x) * math.comb(population - truth, drawn - x))
                         for x in range(max(0, drawn - population + truth), min(drawn, truth) + 1)]
                denominator = sum(mass for _, mass in cases)
                running = 0
                covered = 0
                for x, mass in cases:
                    running += mass
                    assert math.isclose(cdf(population, truth, drawn, x), running/denominator, abs_tol=1e-11)
                    low, high = confidence_set(population, drawn, x)
                    assert x <= low <= high <= population - drawn + x
                    if low <= truth <= high:
                        covered += mass
                    checks += 1
                rate = covered / denominator
                assert rate >= .95 - 1e-12
                worst = min(worst, rate)
    return {"conditional_draws": checks, "minimum_exact_coverage": worst}


def resolution(low, high, population):
    if low * 2 > population:
        return "above"
    if high * 2 <= population:
        return "at_or_below"
    return "defer"


def evaluate(corpus, repeats=128):
    jobs = load(corpus, "primary")
    cut = int(jobs.drop_duplicates(KEY).red.quantile(.7))
    hidden = jobs[jobs.red.ge(cut) & jobs.hidden].sort_values(KEY, kind="stable")
    failures = hidden.failed.to_numpy(dtype=np.int8)
    weeks = pd.to_datetime(hidden.red, unit="s", utc=True).dt.strftime("%G-W%V")
    domains = {"archive": np.full(len(hidden), "all"), "week": weeks,
               "repository": hidden.repo}
    grouped = {}
    for scope, keys in domains.items():
        index, names = pd.factorize(keys, sort=True)
        n = np.bincount(index)
        total = np.bincount(index, weights=failures).astype(int)
        grouped[scope] = (index, names, n, total)

    def evaluate_draw(rep):
        selected = np.random.default_rng([72943, rep, int(corpus == "october25")]).random(len(hidden)) < .2
        rows = []
        for scope, (index, names, n, total) in grouped.items():
            sampled = np.bincount(index[selected], minlength=len(n))
            observed = np.bincount(index[selected], weights=failures[selected], minlength=len(n)).astype(int)
            for i, name in enumerate(names):
                population, truth, count, fails = map(int, (n[i], total[i], sampled[i], observed[i]))
                for method, (low, high) in [("design", confidence_set(population, count, fails)),
                                            ("logical", (fails, population - count + fails))]:
                    result = resolution(low, high, population)
                    rows.append((corpus, scope, name, rep, method, population, truth, count, fails, low, high,
                                 (high - low) / population, low <= truth <= high, result,
                                 result == "defer" or result == resolution(truth, truth, population)))
        return rows

    with ThreadPoolExecutor(max_workers=os.cpu_count() or 1) as executor:
        rows = [row for block in executor.map(evaluate_draw, range(repeats)) for row in block]
    columns = ["corpus", "scope", "report", "rep", "method", "population", "truth", "audited", "audited_failures",
               "low", "high", "width", "coverage", "decision", "decision_correct"]
    table = pd.DataFrame(rows, columns=columns)
    by_scope = {}
    for (scope, method), block in table.groupby(["scope", "method"]):
        resolved = block.decision.ne("defer")
        by_scope.setdefault(scope, {})[method] = {
            "reports": block.report.nunique(), "draw_reports": len(block), "width": block.width.mean(),
            "coverage": block.coverage.mean(), "resolution": resolved.mean(),
            "wrong_decisions": int((~block.decision_correct).sum()),
            "resolved_decisions": int(resolved.sum()), "median_population": float(block.drop_duplicates("report").population.median()),
        }
    return by_scope, table


def main():
    import json

    report = {"verification": exact_verify()}
    for corpus in ("icse24", "october25"):
        report[corpus], rows = evaluate(corpus)
        rows.to_csv(RESULTS / f"{corpus}-report-intervals.csv.gz", index=False,
                    compression={"method": "gzip", "compresslevel": 3, "mtime": 1})
    (RESULTS / "intervals.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
