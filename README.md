# EASE

Replication code for *What Does Fail-Fast Hide? Measuring and Recovering Lost Failure Evidence in Continuous Integration*.

## Archive replay

Use Python 3.12 and install the packages in `requirements.txt`. Download the upstream archives into `sources/` and verify the SHA-256 hashes.

| Local file | Upstream source | SHA-256 |
| --- | --- | --- |
| `icse24-data.zip` | [ICSE24 dataset-only release v1.0.0](https://github.com/sola-st/github-workflow-resource-optimization/releases/download/v1.0.0/data_set.zip) | `edba3cfacd6489c193f06b0c69068ccbb92354ee5513ff37309681aeaebb8eeb` |
| `october25.zip` | [October 2025 GitHub Workflows snapshot](https://zenodo.org/api/records/17599758/files/github-workflows-october-2025.zip/content) | `9fb992d296238072daf73627b1f69c2c0b9c04a73d176baf8941e36eafcd9ceb` |

Run from the repository root.

```sh
python -m pip install -r requirements.txt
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

## Local regression tests

The Windows harness pins upstream revisions, interpreters and dependencies in `live-inputs.json`. Create a `results/` directory first.

```sh
python live_inputs.py acquire
python live_inputs.py prepare
python live_audit.py screen
python live_audit.py execute --workers 2
python live_summary.py results/live-trials-2.jsonl.gz
```

## Hosted regression tests

Use your own writable private GitHub Actions sandbox. The launcher adds the workflow to isolated trial branches and requires a GitHub CLI login authorized to write workflow files. Replace `OWNER/PRIVATE-PILOT` with your sandbox.

```sh
python -m followup.revision.hosted.launch preflight --repo OWNER/PRIVATE-PILOT
python -m followup.revision.hosted.launch confirmatory --repo OWNER/PRIVATE-PILOT
python -m followup.revision.hosted.native_logs --repo OWNER/PRIVATE-PILOT
python -m followup.revision.hosted.analyze
```

The study procedures are in [protocol.md](protocol.md) and [followup/revision/PROTOCOL.md](followup/revision/PROTOCOL.md). The upstream archives, recorded runs, and generated outputs are obtained or produced separately.
