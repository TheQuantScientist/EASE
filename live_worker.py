"""Run upstream pytest selectors in an isolated interpreter and record their outcomes."""

import argparse
import json
import os
import sys
from pathlib import Path


class Evidence:
    def __init__(self):
        self.selected = []
        self.calls = {}
        self.errors = []
        self.failures = {}

    def pytest_collection_finish(self, session):
        self.selected = [item.nodeid for item in session.items]

    def pytest_collectreport(self, report):
        if report.failed:
            self.errors.append(str(report.longrepr)[-800:])

    def pytest_runtest_logreport(self, report):
        if report.when == "call":
            self.calls[report.nodeid] = report.outcome
            if report.failed:
                self.failures[report.nodeid] = str(report.longrepr)[-1200:]
        elif report.failed:
            self.errors.append(str(report.longrepr)[-800:])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("worktree", type=Path)
    parser.add_argument("dependencies", type=Path)
    parser.add_argument("result", type=Path)
    parser.add_argument("--collect", action="store_true")
    parser.add_argument("selectors", nargs="+")
    args = parser.parse_args()
    os.chdir(args.worktree)
    os.environ["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] = "1"
    sys.dont_write_bytecode = True
    sys.path[:0] = [str(args.worktree), str(args.dependencies)]
    import pytest

    evidence = Evidence()
    flags = ["-q", "-p", "no:cacheprovider", "--disable-warnings", "--tb=short",
             "--basetemp", str(args.result.with_suffix(".tmp"))]
    if args.collect:
        flags.append("--collect-only")
    code = int(pytest.main(flags + args.selectors, plugins=[evidence]))
    data = dict(vars(evidence), code=code, python=sys.version.split()[0])
    args.result.write_text(json.dumps(data) + "\n", encoding="utf-8")
    return code


if __name__ == "__main__":
    raise SystemExit(main())
