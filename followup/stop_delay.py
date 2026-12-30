"""Does a real stopping delay change the replay conclusions?

The replay stops jobs at the instant of the first failure. On hosted runners a job keeps running for
`delay` seconds before it is stopped. Every job unfinished at first red then runs at least that long,
so fast outcomes are recorded under every policy and every policy costs more. Exact values, 20% budget.
"""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from grace_audit import grace_for_budget  # noqa: E402
from incident_audit import quota_miss  # noqa: E402
from replay import KEY, load  # noqa: E402

BUDGET = .2


def evaluate(corpus, delays):
    jobs = load(corpus, "primary")
    failures = jobs.failed.sum()
    masking = {str(d): float((jobs.hidden & jobs.failed.eq(1) & jobs.at_risk_cost.gt(d)).sum() / failures) for d in delays}
    cut = int(jobs.drop_duplicates(KEY).red.quantile(.7))
    hidden = jobs[jobs.red.ge(cut) & jobs.hidden].sort_values(KEY, kind="stable")
    group = hidden.groupby(KEY, sort=False).ngroup().to_numpy()
    size = group.max() + 1
    y, cost = hidden.failed.to_numpy(bool), hidden.at_risk_cost.to_numpy(float)
    n, eligible = np.bincount(group), np.bincount(group, y, size) > 0

    def policy(run_all, p, design):
        early = np.bincount(group, y & (cost <= run_all), size) > 0
        late = np.bincount(group, y & (cost > run_all), size).astype(int)
        if design == "quota":      # The quota is drawn on the roster at first red, before the delay passes.
            chance = np.array([1 - quota_miss(int(a), int(b), p) if b else 0. for a, b in zip(n, late)])
        else:
            chance = 1 - (1 - p) ** late
        return {"discovery": float(np.where(early, 1, chance)[eligible].mean()),
                "post_red_spend": float((np.minimum(cost, run_all) + p * np.maximum(cost - run_all, 0)).sum() / cost.sum())}

    table = {}
    for d in delays:
        table[str(d)] = {
            "failfast": policy(d, 0., "independent"),
            "independent": policy(d, BUDGET, "independent"),
            "quota": policy(d, BUDGET, "quota"),
            "grace": policy(max(d, grace_for_budget(cost, BUDGET)), 0., "independent"),
            "hybrid": policy(max(d, grace_for_budget(cost, BUDGET / 2)), (BUDGET / 2) / (1 - BUDGET / 2), "independent")}
    return {"failed_jobs_masked_by_delay": masking, "policies_by_delay": table}


if __name__ == "__main__":
    delays = sorted({0., 5., 10., *(round(float(x), 1) for x in sys.argv[1:])})
    names = ("icse24", "october25")
    with ThreadPoolExecutor(2) as pool:
        result = dict(zip(names, pool.map(lambda c: evaluate(c, delays), names)))
    (HERE / "stop-delay.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    for c in names:
        print(c, "failed jobs masked:", {k: round(100 * v, 1) for k, v in result[c]["failed_jobs_masked_by_delay"].items()})
        for d, block in result[c]["policies_by_delay"].items():
            print(f"  delay {d:>5}s  " + "  ".join(f"{k} {100*v['discovery']:.1f}%@{100*v['post_red_spend']:.1f}" for k, v in block.items()))
