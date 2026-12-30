# What Does Fail-Fast Hide?

**Replication code for evaluating failure evidence lost when CI matrix jobs are cancelled.**

The study examines complete and cancelled GitHub Actions executions, evaluates probability-based continuation policies, and tests failure recovery on upstream regression workloads.

> **At a glance**  
> Two GitHub Actions archives ? Repository and incident-level audits ? Local and hosted regression tests

## Repository layout

```text
.
??? src/
?   ??? prepare.py              # Normalize the source archives
?   ??? replay.py               # Run the archive replay
?   ??? policy.py               # Sampling policies and design checks
?   ??? runner.py               # Local selective-continuation controller
?   ??? live_*.py               # Upstream regression harness
?   ??? followup/reviewer/      # Native-signature matching
?   ??? followup/revision/      # Repository sampling and hosted tests
??? requirements.txt
??? README.md
```

The study procedures are recorded in [the original protocol](src/protocol.md) and [the follow-up protocol](src/followup/revision/PROTOCOL.md).

## Setup

Use Python 3.12 and run these commands from the repository root.

```sh
python -m pip install -r requirements.txt
```

Set the BLAS thread count to one when running several analyses in parallel.

```sh
export OPENBLAS_NUM_THREADS=1
```

In PowerShell, use `$env:OPENBLAS_NUM_THREADS = "1"`.

## Reproduce the archive analyses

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

## Run upstream regression tests locally

The local harness uses 64-bit Windows and pinned upstream revisions, interpreters, and dependencies listed in [the input manifest](src/live-inputs.json). From `src/`, create the output directory and run:

```sh
mkdir results
python live_inputs.py acquire
python live_inputs.py prepare
python live_audit.py screen
python live_audit.py execute --workers 2
python live_summary.py results/live-trials-2.jsonl.gz
```

The acquisition step downloads public upstream inputs. The preparation step checks their recorded SHA-256 digests.

## Run tests on GitHub Actions

Use a writable private GitHub repository as a sandbox and authenticate the GitHub CLI with permission to add workflow files. The launcher creates isolated trial branches in that sandbox. Replace `OWNER/PRIVATE-PILOT` with its repository name and run from `src/`.

```sh
python -m followup.revision.hosted.launch preflight --repo OWNER/PRIVATE-PILOT
python -m followup.revision.hosted.launch confirmatory --repo OWNER/PRIVATE-PILOT
python -m followup.revision.hosted.native_logs --repo OWNER/PRIVATE-PILOT
python -m followup.revision.hosted.analyze
```

Hosted runs consume GitHub Actions runner time. The preflight validates the environment before the full experiment.

## Data and outputs

Source archives and recorded experiment runs are acquired or generated separately. The normalized traces and results contain the measurements used by the analyses. Consult the original archive releases when reusing their data.
