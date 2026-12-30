"""Policy comparison behind the deployment guide (follow-up; reads existing data only).

Every policy spends the same expected share of post-failure runner time on the original
chronological holdouts. Discovery and design standard deviations are exact. Grace periods are
spend-matched retrospectively, as in grace_audit.py, and are also calibrated on training groups.
The grace-then-quota policy and the split sweep are exploratory: they were added after the
original results were known and are evaluated on the same holdouts.
"""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from grace_audit import grace_for_budget  # noqa: E402
from incident_audit import pair_probability, quota_miss  # noqa: E402
from replay import BUDGETS, KEY, RESULTS, load, prediction_model, prevalence  # noqa: E402

SPLITS = (0., .25, .5, .75, 1.)
BOOT = 4096


def evaluate(corpus):
    jobs = load(corpus, "primary")
    cut = int(jobs.drop_duplicates(KEY).red.quantile(.7))
    last = jobs.groupby(KEY, sort=False).end.transform("max")
    train_time = jobs.loc[jobs.hidden & last.lt(cut - 86400), "at_risk_cost"].to_numpy(float)
    holdout = jobs[jobs.red.ge(cut)]
    hidden = holdout[holdout.hidden].sort_values(KEY, kind="stable")
    # Same random stream as replay.py, so the historical forecasts are the published ones.
    rng = np.random.default_rng(250612 if corpus == "icse24" else 251016)
    prevalence(jobs, rng)
    prevalence(holdout, rng)
    model = prediction_model(jobs[jobs.end.lt(cut - 86400)], hidden, rng)[0]

    group = hidden.groupby(KEY, sort=False).ngroup().to_numpy()
    size = group.max() + 1
    y = hidden.failed.to_numpy(float)
    cost = hidden.at_risk_cost.to_numpy(float)
    first = np.full(size, np.inf)
    np.minimum.at(first, group[y > 0], cost[y > 0])
    eligible = np.isfinite(first)
    repo = hidden.groupby(group).repo.first().to_numpy()[eligible]
    repo_id = np.unique(repo, return_inverse=True)[1]
    remaining, total = cost.sum(), float((holdout.end - holdout.start).sum())
    truth = y.mean()

    def count(mask):
        return np.bincount(group[mask], minlength=size)

    def policy(grace, p, second):
        """Observe everything for `grace` seconds, then sample survivors with probability p."""
        late = cost > grace
        n = count(late)

        def seen(deadline):
            early = first <= min(grace, deadline)
            h = count(late & (y > 0) & (cost <= deadline))
            if p == 0:
                chance = np.zeros(size)
            elif second == "independent":
                chance = 1 - (1 - p) ** h
            else:
                chance = np.array([1 - quota_miss(int(a), int(b), p) if b else 0. for a, b in zip(n, h)])
            return np.where(early, 1., chance)[eligible]

        def sd(forecast):
            r = np.where(late, y - forecast, 0.)
            square = np.bincount(group, r**2, size)
            variance = (1 - p) / p * square.sum()
            if second == "quota":
                cross = np.bincount(group, r, size)**2 - square
                variance += np.dot((pair_probability(np.maximum(n, 1), p) - p**2) / p**2, cross)
            return float(100 * np.sqrt(max(variance, 0)) / len(y))

        eventually = seen(np.inf)
        spend = (np.minimum(cost, grace).sum() + p * np.maximum(cost - grace, 0).sum()) / remaining
        row = {"grace_s": float(grace), "late_probability": float(p), "post_red_spend": float(spend),
               "whole_run_saving": float((1 - spend) * remaining / total),
               "whole_run_cost_over_cancel": float(spend * remaining / total),
               "discovery_60s": float(seen(60).mean()), "discovery": float(eventually.mean()),
               "discovery_equal_repo": float((np.bincount(repo_id, eventually) / np.bincount(repo_id)).mean()),
               "jobs_with_zero_chance": float(late.mean()) if p == 0 else 0.}
        if p > 0:
            row.update(sd_raw=sd(0.), sd_half=sd(.5), sd_model=sd(model))
        else:
            finished = ~late
            row.update(rate_if_early_jobs_extrapolated_error=float(100 * abs(y[finished].mean() - truth)),
                       rate_bounds_width=float(100 * late.mean()))
        return row, eventually

    draw = np.random.default_rng(20261227).integers(repo_id.max() + 1, size=(BOOT, repo_id.max() + 1))
    weight = np.bincount(repo_id)[draw].sum(1)

    def contrast(a, b):
        by_repo = np.bincount(repo_id, a - b)
        return {"points": float(100 * (a - b).mean()),
                "repo_bootstrap95": (100 * np.quantile(by_repo[draw].sum(1) / weight, [.025, .975])).tolist()}

    budgets = {}
    for b in BUDGETS:
        rows, vectors = {}, {}

        def add(name, grace, p, second="independent"):
            rows[name], vectors[name] = policy(grace, p, second)

        for label, source in (("matched", cost), ("historical", train_time)):
            add(f"grace_only_{label}", grace_for_budget(source, b), 0)
            for second in ("independent", "quota"):
                add(f"grace_then_{second}_{label}", grace_for_budget(source, b / 2), (b / 2) / (1 - b / 2), second)
        add("independent", 0, b)
        add("quota", 0, b, "quota")
        sweep = []
        for share in SPLITS:
            grace, p = grace_for_budget(cost, share * b), (1 - share) * b / (1 - share * b)
            for second in ("independent", "quota"):
                sweep.append({"grace_share": share, "second_stage": second, **policy(grace, p, second)[0]})
        for name, row in rows.items():
            if not name.endswith("historical"):
                assert np.isclose(row["post_red_spend"], b, atol=1e-9), name
        budgets[str(b)] = {"policies": rows, "split_sweep": sweep, "contrasts": {
            "grace_only_minus_grace_then_independent": contrast(vectors["grace_only_matched"], vectors["grace_then_independent_matched"]),
            "grace_then_independent_minus_quota": contrast(vectors["grace_then_independent_matched"], vectors["quota"]),
            "grace_then_quota_minus_grace_then_independent": contrast(vectors["grace_then_quota_matched"], vectors["grace_then_independent_matched"]),
            "quota_minus_independent": contrast(vectors["quota"], vectors["independent"])}}
    return {"eligible_incidents": int(eligible.sum()), "repositories": int(repo_id.max() + 1),
            "unfinished_jobs": len(y), "hidden_failure_rate": truth,
            "post_red_share_of_whole_run": remaining / total,
            "whole_run_saving_if_cancel_everything": remaining / total, "budgets": budgets}


def cross_check(result):
    """The new code must reproduce the numbers already in the study."""
    grace = json.loads((RESULTS / "grace-audit.json").read_text(encoding="utf-8"))
    incident = json.loads((RESULTS / "incident-discovery.json").read_text(encoding="utf-8"))
    compared = 0
    for corpus, data in result.items():
        for b, block in data["budgets"].items():
            p, old, exact = block["policies"], grace[corpus]["budgets"][b], incident[corpus]["analytic"][b]
            pairs = [(p["grace_only_matched"]["discovery"], old["grace_matched"]["witness_eventually"]),
                     (p["grace_only_historical"]["post_red_spend"], old["grace_historical"]["runner_time_fraction"]),
                     (p["quota"]["whole_run_saving"], old["total_runner_time_saved_by_quota"])]
            for kind in ("matched", "historical"):
                new, saved = p[f"grace_then_independent_{kind}"], old[f"hybrid_{kind}"]
                pairs += [(new["discovery"], saved["witness_eventually"]), (new["discovery_60s"], saved["witness_60s"]),
                          (new["sd_raw"] / 100, saved["unassisted_rate_sd"]), (new["post_red_spend"], saved["runner_time_fraction"])]
            for name in ("independent", "quota"):
                n = data["unfinished_jobs"]
                pairs += [(p[name]["discovery"], exact[name]["witness_eventually"]),
                          (p[name]["sd_raw"] * n / 100, exact[name]["unassisted_variance"]**.5),
                          (p[name]["sd_model"] * n / 100, exact[name]["assisted_variance"]**.5)]
            for a, c in pairs:
                assert np.isclose(a, c, rtol=1e-9, atol=1e-9), (corpus, b, a, c)
                compared += 1
    return compared


if __name__ == "__main__":
    corpora = ("icse24", "october25")
    with ThreadPoolExecutor(2) as pool:
        result = dict(zip(corpora, pool.map(evaluate, corpora)))
    checks = cross_check(result)
    (HERE / "deployment-guide.json").write_text(json.dumps({"matched_published_values": checks, **result}, indent=2) + "\n", encoding="utf-8")
    print(f"{checks} values match the published results")
    for corpus in corpora:
        data = result[corpus]
        print(f"\n{corpus}: post-red work is {data['post_red_share_of_whole_run']:.1%} of the whole run; hidden rate {data['hidden_failure_rate']:.1%}")
        for b in ("0.1", "0.2", "0.3", "0.5"):
            print(f" budget {b}: policy, tau, spend, whole-run saving | disc60 disc eqrepo | sd raw half model")
            for name, r in data["budgets"][b]["policies"].items():
                tail = f"{r['sd_raw']:.2f} {r['sd_half']:.2f} {r['sd_model']:.2f}" if "sd_raw" in r else f"no estimator; extrapolation error {r['rate_if_early_jobs_extrapolated_error']:.1f}, bounds {r['rate_bounds_width']:.0f} wide"
                print(f"  {name:32s} {r['grace_s']:6.1f} {r['post_red_spend']:.3f} {r['whole_run_saving']:.3f} | {r['discovery_60s']:.3f} {r['discovery']:.3f} {r['discovery_equal_repo']:.3f} | {tail}")
        for name, c in data["budgets"]["0.2"]["contrasts"].items():
            print(f"  20%: {name}: {c['points']:+.1f} [{c['repo_bootstrap95'][0]:+.1f}, {c['repo_bootstrap95'][1]:+.1f}]")
        for r in data["budgets"]["0.2"]["split_sweep"]:
            print(f"  split {r['grace_share']:.2f} {r['second_stage']:11s} disc {r['discovery']:.3f} sd_raw {r.get('sd_raw', float('nan')):.2f} sd_half {r.get('sd_half', float('nan')):.2f}")
