"""Read the job and run fields required from the October 2025 BSON snapshot."""

from datetime import datetime
from hashlib import file_digest
from struct import unpack_from
from zipfile import ZipFile

import pandas as pd


def read_bson(stream):
    while True:
        prefix = stream.read(4)
        if not prefix:
            return
        if len(prefix) != 4:
            raise ValueError("Truncated BSON length")
        size = unpack_from("<i", prefix)[0]
        if not 5 <= size <= 64 * 1024**2:
            raise ValueError(f"Invalid BSON size {size}")
        doc = stream.read(size - 4)
        if len(doc) != size - 4 or doc[-1] != 0:
            raise ValueError("Truncated BSON document")
        yield doc


def project(document, wanted):
    """Project top-level fields while skipping irrelevant embedded content."""
    values = {}
    cursor = 0
    while cursor < len(document) - 1:
        kind = document[cursor]
        name_end = document.index(0, cursor + 1)
        key = document[cursor+1:name_end]
        cursor = name_end + 1
        keep = wanted is None or key in wanted
        if kind in (1, 9, 17, 18):
            if keep:
                values[key] = unpack_from("<d" if kind == 1 else "<q", document, cursor)[0]
            cursor += 8
        elif kind in (2, 13, 14):
            length = unpack_from("<i", document, cursor)[0]
            if keep:
                values[key] = document[cursor+4:cursor+3+length].decode("utf-8")
            cursor += 4 + length
        elif kind in (3, 4, 15):
            length = unpack_from("<i", document, cursor)[0]
            if keep and kind in (3, 4):
                values[key] = document[cursor+4:cursor+length]
            cursor += length
        elif kind == 5:
            cursor += 5 + unpack_from("<i", document, cursor)[0]
        elif kind in (6, 10, 127, 255):
            if keep:
                values[key] = None
        elif kind == 7:
            cursor += 12
        elif kind == 8:
            if keep:
                values[key] = bool(document[cursor])
            cursor += 1
        elif kind == 11:
            cursor = document.index(0, document.index(0, cursor) + 1) + 1
        elif kind == 12:
            cursor += unpack_from("<i", document, cursor)[0] + 16
        elif kind == 16:
            if keep:
                values[key] = unpack_from("<i", document, cursor)[0]
            cursor += 4
        elif kind == 19:
            cursor += 16
        else:
            raise ValueError(f"Unknown BSON type {kind}")
    if cursor != len(document) - 1:
        raise ValueError("Inconsistent BSON element length")
    return values


def endpoint(value):
    if isinstance(value, int):
        return value // 1000
    if isinstance(value, str):
        converted = datetime.fromisoformat(value)
        if converted.tzinfo is None:
            raise ValueError("Missing timestamp time zone")
        return int(converted.timestamp())
    return 0


def identifier(value):
    if isinstance(value, int) or isinstance(value, float) and value.is_integer() and abs(value) < 2**53:
        return int(value)
    raise ValueError(f"Invalid integral snapshot ID {value!r}")


def october(path):
    import json

    listed = json.loads((path.parent / "workflows.json").read_bytes())
    expected = next(record["checksum"] for record in listed["files"] if "october" in record["key"])
    with path.open("rb") as handle:
        if "md5:" + file_digest(handle, "md5").hexdigest() != expected:
            raise ValueError("Public archive checksum mismatch")

    fields = {}
    ambiguous = set()
    runs_wanted = set(b"run_id owner repo workflow_id event run_attempt".split())
    jobs_wanted = set(b"job_id run_id workflow_id name conclusion started_at completed_at owner repo".split())
    base = "github-workflows-october-2025/"
    with ZipFile(path) as archive:
        with archive.open(base + "workflow_runs.bson") as stream:
            for doc in read_bson(stream):
                row = project(doc, runs_wanted)
                runid = identifier(row[b"run_id"])
                candidate = (row[b"owner"].casefold() + "/" + row[b"repo"].casefold(),
                             identifier(row[b"workflow_id"]), row.get(b"event", ""), row.get(b"run_attempt"))
                existing = fields.setdefault(runid, candidate)
                if existing != candidate:
                    ambiguous.add(runid)
        print(f"October snapshot indexed {len(fields)} run IDs", flush=True)
        records = []
        with archive.open(base + "jobs_of_runs.bson") as stream:
            for doc in read_bson(stream):
                row = project(doc, jobs_wanted)
                runid = identifier(row[b"run_id"])
                meta = fields.get(runid)
                if meta is None or meta[3] != 1 or runid in ambiguous:
                    continue
                repo, workflow, event, attempt = meta
                if repo != row[b"owner"].casefold() + "/" + row[b"repo"].casefold() or workflow != identifier(row[b"workflow_id"]):
                    continue
                records.append((repo, str(workflow), runid, attempt, identifier(row[b"job_id"]), row[b"name"],
                                row.get(b"conclusion"), endpoint(row.get(b"started_at")),
                                endpoint(row.get(b"completed_at")), event))
    return pd.DataFrame(records, columns=["repo", "workflow", "run_id", "attempt", "job_id", "name",
                                          "conclusion", "start", "end", "event"])
