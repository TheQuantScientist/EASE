# Hosted GitHub Actions pilot: protocol

Written before any hosted run. Results are in `results.json`; raw evidence is in `trials.jsonl.gz`.

## Questions
1. When does a client outside GitHub see the failed check?
2. Do the selected jobs keep running, and is their outcome recorded, after that check is visible?
3. How much runner time does each policy use after the first failure, over the whole run, and in billed minutes?

## Design
- Twelve incidents, six per archive, drawn with a fixed seed from the chronological holdouts, at most one per repository.
  Eligible: 4 to 8 jobs with both passes and failures, at least 2 unfinished and 1 hidden failure at first red, first red at 20 to 90 s,
  last finish at most 240 s and at least 45 s after first red. (The last rule and the mixed-outcome rule were added before any run, after a
  first draw gave incidents whose jobs all finished within a few seconds of each other. The sample is therefore not representative.)
- Each matrix job is a real job on `ubuntu-24.04`. Its workload runs until the finish time recorded in the archive and exits with the recorded outcome.
  Outcomes and durations are therefore known. Platform behaviour (start, status delivery, cancellation, billing) is real.
- Six policies per incident, in random order: `complete` (fail-fast off), `failfast` (GitHub's own), `independent` and `quota` at 20%,
  `grace` (fixed period, then stop) and `hybrid` (half the budget on grace, then independent audit). Grace periods come from the training data.
- In the four controller policies the first failing job publishes a failed check named `ci-verdict`, freezes the roster, draws, and publishes
  the plan with inclusion probabilities. Siblings poll every 2 s and stop themselves if not selected. GitHub has no API to cancel one job of a run.
- A client on a separate machine and network polls the public REST API once a second. Clocks are aligned by SNTP.

## Endpoints
- Delay from workload failure to the client seeing (a) the first failed check of any kind and (b) the workflow run's own final conclusion.
- Share of selected jobs that finish with a recorded outcome after the client saw the failure.
- Job occupancy after first red and in total, relative to the `complete` run of the same incident, and minutes billed per job (rounded up).
- Discovery of another failure is descriptive only. Twelve incidents cannot rank the policies.

## Counted as positive if all hold
- In at least 95% of controller runs the client sees the failed check before the audit ends (runs with selected or grace-period work).
- Median verdict delay of the controller policies is at most 5 s longer than under GitHub's own fail-fast.
- At least 95% of selected jobs finish with a recorded outcome that matches the archive.
- Each 20% audit (`independent`, `quota`, `hybrid`) uses less post-red runner time than `complete`, overheads included.

## Notes on changes
- Added while the main run was in progress, without looking at its results: the job limit in the eligibility rule was raised from 6 to 8
  before any hosted run, because fewer than six repositories in one archive met the rule with 4 to 6 jobs.
- After a three-run smoke test (`smoke.jsonl.gz`, not analyzed as evidence) and before the main run, only the client changed: it collects logs
  from real jobs only, frees runner slots when a run ends, and starts the first queued trial that fits a limit of 20 concurrent jobs.
