<div align="center">

# What Does Fail-Fast Hide?

**Measure the failure evidence hidden when CI jobs stop at first red.**

Archive replay, probability-based continuation, and upstream regression experiments for GitHub Actions.

[Explore the study](#the-study) &nbsp; | &nbsp; [Get started](#get-started) &nbsp; | &nbsp; [Run the experiments](#run-the-experiments) &nbsp; | &nbsp; [Explore the code](#explore-the-code)

</div>

---

## The study

When one matrix job fails, fail-fast can cancel its siblings before they report their outcomes. Selective continuation reports the failure immediately and samples unfinished jobs to recover additional evidence.

| Evidence | What the code evaluates |
| :--- | :--- |
| **Archive replay** | Failure masking and audit accuracy in two GitHub Actions archives |
| **Sampling designs** | Independent audits, incident quotas, repository blocks, and grace periods |
| **Real execution** | Local and hosted tests using pinned upstream regression workloads |

The [study protocol](src/protocol.md) and [follow-up protocol](src/followup/revision/PROTOCOL.md) describe the cohorts, methods, and evaluation procedures.

## Get started

Use Python 3.12 and run these commands from the repository root.

```sh
python -m pip install -r requirements.txt
```

Set the BLAS thread count to one when running several analyses in parallel.

```sh
export OPENBLAS_NUM_THREADS=1
```

In PowerShell, use `$env:OPENBLAS_NUM_THREADS = "1"`.

> [!NOTE]
> Downloaded archives, generated datasets, and experiment outputs are kept under `src/`. The steps below run from that directory.

## Run the experiments

Choose a workflow to expand its prerequisites and commands.

<details>
<summary><strong>Archive replay and statistical analyses</strong> &nbsp; - &nbsp; reproduce the two-archive evaluation</summary>

Create `src/sources/` and place both archives there. Verify each download against its SHA-256 before extraction.

| Archive | Download | SHA-256 |
| --- | --- | --- |
| `icse24-data.zip` | [ICSE24 dataset release](https://github.com/sola-st/github-workflow-resource-optimization/releases/download/v1.0.0/data_set.zip) | `edba3cfacd6489c193f06b0c69068ccbb92354ee5513ff37309681aeaebb8eeb` |
| `october25.zip` | [October 2025 GitHub Workflows snapshot](https://zenodo.org/api/records/17599758/files/github-workflows-october-2025.zip/content) | `9fb992d296238072daf73627b1f69c2c0b9c04a73d176baf8941e36eafcd9ceb` |

Prepare ICSE24 first. Its repository manifest is used to keep the two archive cohorts disjoint.

```sh
cd src
python prepare.py icse24
python prepare.py october25
python replay.py icse24
python replay.py october25
python replay.py verify
python intervals.py
python incident_audit.py
python grace_audit.py
python cold_start.py
python -m followup.revision.native_coverage icse24
python -m followup.revision.native_coverage october25
python -m followup.revision.prospective icse24
python -m followup.revision.prospective october25
```

Normalized data are written to `src/data/`, and replay outputs go to `src/results/`. Follow-up analyses write their JSON results alongside their scripts.

</details>

<details>
<summary><strong>Local upstream regression tests</strong> &nbsp; - &nbsp; run the Windows execution harness</summary>

The local harness uses 64-bit Windows and pinned upstream revisions, interpreters, and dependencies listed in [the input manifest](src/live-inputs.json). From `src/`, create the output directory and run:

```sh
python -c "from pathlib import Path; Path('results').mkdir(exist_ok=True)"
python live_inputs.py acquire
python live_inputs.py prepare
python live_audit.py screen
python live_audit.py execute --workers 2
python live_summary.py results/live-trials-2.jsonl.gz
```

The acquisition step downloads public upstream inputs. The preparation step checks their recorded SHA-256 digests.

</details>

<details>
<summary><strong>GitHub Actions experiments</strong> &nbsp; - &nbsp; run real workloads in a private sandbox</summary>

Use a writable private GitHub repository as a sandbox and authenticate the GitHub CLI with permission to add workflow files. The launcher creates isolated trial branches in that sandbox. Replace `OWNER/PRIVATE-PILOT` with its repository name and run from `src/`.

```sh
python -m followup.revision.hosted.launch preflight --repo OWNER/PRIVATE-PILOT
python -m followup.revision.hosted.launch confirmatory --repo OWNER/PRIVATE-PILOT
python -m followup.revision.hosted.native_logs --repo OWNER/PRIVATE-PILOT
python -m followup.revision.hosted.analyze
```

Hosted runs consume GitHub Actions runner time. The preflight validates the environment before the full experiment.

</details>

## Explore the code

| Component | Purpose |
| :--- | :--- |
| [`src/prepare.py`](src/prepare.py) and [`src/snapshot.py`](src/snapshot.py) | Prepare archive cohorts |
| [`src/replay.py`](src/replay.py) | Evaluate continuation on archived traces |
| [`src/policy.py`](src/policy.py) and [`src/runner.py`](src/runner.py) | Sampling designs and local controller |
| [`src/live_inputs.py`](src/live_inputs.py) and [`src/live_audit.py`](src/live_audit.py) | Prepare and run upstream regressions |
| [`src/followup/reviewer/`](src/followup/reviewer/) | Match native cancellation signatures |
| [`src/followup/revision/`](src/followup/revision/) | Repository-level sampling and hosted evaluation |

## Data and outputs

Source archives and recorded experiment runs are acquired or generated separately. The normalized traces and results contain the measurements used by the analyses. Consult the original archive releases when reusing their data.

---

<div align="center">

[Study protocol](src/protocol.md) &nbsp; | &nbsp; [Follow-up protocol](src/followup/revision/PROTOCOL.md) &nbsp; | &nbsp; [Source code](src/)

</div>
