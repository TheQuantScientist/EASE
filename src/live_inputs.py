"""Fetch and prepare pinned public inputs for the local execution experiment."""

import argparse
import hashlib
import json
import re
import shlex
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath
from zipfile import ZipFile


ROOT = Path(__file__).resolve().parent
INPUTS = ROOT / "sources" / "live-inputs"
WORK = ROOT / "live-work"
BENCHMARK = "11c5f1eea954a42132cfd06bf257766a7963e0fd"
PYTHONS = ("3.8.10", "3.9.13", "3.10.11", "3.11.9")
CANDIDATES = {"black": (2, 3, 4, 5), "tqdm": (1, 2, 3, 4, 5),
              "PySnooper": (1, 2, 3), "cookiecutter": (1, 3)}
PACKAGES = {
    "pytest": "8.3.5", "iniconfig": "2.1.0", "packaging": "24.2", "pluggy": "1.5.0",
    "exceptiongroup": "1.2.2", "tomli": "2.2.1", "typing-extensions": "4.12.2", "colorama": "0.4.6",
    "click": "7.1.2", "appdirs": "1.4.4", "attrs": "23.2.0", "pathspec": "0.8.1", "toml": "0.10.2",
    "regex": "2024.11.6", "typed-ast": "1.5.5", "more-itertools": "8.14.0", "nose": "1.3.7",
    "decorator": "5.1.1", "six": "1.16.0", "coverage": "7.6.1", "setuptools": "68.2.2",
    "binaryornot": "0.4.4", "chardet": "5.2.0", "Jinja2": "3.0.3", "MarkupSafe": "2.1.5",
    "arrow": "1.3.0", "python-dateutil": "2.9.0.post0", "PyYAML": "6.0.2", "requests": "2.32.3",
    "urllib3": "2.2.3", "idna": "3.10", "certifi": "2024.8.30", "charset-normalizer": "3.4.0",
    "poyo": "0.5.0", "whichcraft": "0.6.1", "jinja2-time": "0.2.0", "pytest-mock": "3.14.0",
    "mypy-extensions": "1.0.0", "future": "1.0.0", "python-toolbox": "1.3.2",
}


def read_url(url):
    request = urllib.request.Request(url, headers={"User-Agent": "EASE-study-artifact/1.0"})
    with urllib.request.urlopen(request, timeout=60) as response:
        return response.read()


def download(relative, url, digest=None):
    path = INPUTS / relative
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        data = read_url(url)
        if digest and hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f"Unexpected digest for {relative}")
        path.write_bytes(data)
    checksum = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest and checksum != digest:
        raise ValueError(f"Unexpected digest for {relative}")
    return {"path": relative, "url": url, "sha256": checksum}


def versions(archive):
    prefix = archive.namelist()[0].split("/")[0]
    cases = []
    for project, ids in CANDIDATES.items():
        path = f"{prefix}/projects/{project}"
        upstream = re.search(r'github_url="https://github\.com/([\w-]+/[\w-]+)"',
                             archive.read(f"{path}/project.info").decode())[1]
        for bug in ids:
            folder = f"{path}/bugs/{bug}"
            info = dict(re.findall(r'(\w+)="([^"]*)"', archive.read(f"{folder}/bug.info").decode()))
            script = archive.read(f"{folder}/run_test.sh").decode("utf-8-sig").splitlines()
            selectors = []
            for line in script:
                for arg in shlex.split(line):
                    if ".py::" in arg:
                        selectors.append(arg)
                    elif arg.startswith("tests.test_black.BlackTestCase."):
                        selectors.append("tests/test_black.py::BlackTestCase::" + arg.rsplit(".", 1)[1])
            assert selectors, (project, bug)
            cases.append({"id": f"{project.lower()}-{bug:02}", "project": project, "upstream": upstream,
                          "buggy": info["buggy_commit_id"], "fixed": info["fixed_commit_id"],
                          "selectors": selectors})
    return cases


def wheel_links(package):
    version = PACKAGES[package]
    release = json.loads(read_url(f"https://pypi.org/pypi/{package}/{version}/json"))
    wheels = [item for item in release["urls"] if item["filename"].endswith(".whl")]
    portable = [item for item in wheels if item["filename"].endswith(("-py3-none-any.whl", "-py2.py3-none-any.whl"))]
    for interpreter in PYTHONS:
        tag = "cp" + "".join(interpreter.split(".")[:2])
        platform = [item for item in wheels if f"-{tag}-" in item["filename"] and
                    item["filename"].endswith("-win_amd64.whl")]
        compatible = portable or platform
        if not compatible:
            raise ValueError(f"No compatible wheel: {package} {version} for {interpreter}")
        wheel = compatible[0]
        yield interpreter, f"wheels/{wheel['filename']}", wheel["url"], wheel["digests"]["sha256"]


def acquire():
    benchmark = download("benchmark.zip", f"https://codeload.github.com/soarsmu/BugsInPy/zip/{BENCHMARK}")
    with ZipFile(INPUTS / benchmark["path"]) as archive:
        cases = versions(archive)
    tasks = {}
    for interpreter in PYTHONS:
        tasks[f"python-{interpreter}.zip"] = (f"https://www.python.org/ftp/python/{interpreter}/"
                                           f"python-{interpreter}-embed-amd64.zip", None)
    for case in cases:
        for commit in (case["buggy"], case["fixed"]):
            tasks[f"projects/{case['project']}-{commit}.zip"] = (
                f"https://codeload.github.com/{case['upstream']}/zip/{commit}", None)
    dependencies = {version: [] for version in PYTHONS}
    with ThreadPoolExecutor(max_workers=8) as pool:
        for links in pool.map(lambda package: list(wheel_links(package)), PACKAGES):
            for version, path, url, digest in links:
                tasks[path] = (url, digest)
                dependencies[version].append(path)
        inventory = list(pool.map(lambda item: download(item[0], *item[1]), tasks.items()))
    manifest = {"benchmark": BENCHMARK, "interpreters": PYTHONS, "cases": cases,
                "dependencies": dependencies, "inventory": [benchmark, *inventory]}
    (ROOT / "live-inputs.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Pinned {len(cases)} cases and {len(inventory) + 1} input archives.")


def extract(archive, destination, strip_root=False, choose=lambda parts: True):
    with ZipFile(archive) as bundle:
        for entry in bundle.infolist():
            if entry.is_dir():
                continue
            parts = PurePosixPath(entry.filename).parts[1 if strip_root else 0:]
            if not choose(parts):
                continue
            if not parts or any(".." == part or ":" in part or "\\" in part for part in parts):
                raise ValueError(f"Unexpected archive member: {entry.filename}")
            target = destination.joinpath(*parts)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(bundle.read(entry))


def prepare():
    manifest = json.loads((ROOT / "live-inputs.json").read_text(encoding="utf-8"))
    for item in manifest["inventory"]:
        path = INPUTS / item["path"]
        if hashlib.sha256(path.read_bytes()).hexdigest() != item["sha256"]:
            raise ValueError(f"Unexpected digest for {path}")
    for version in manifest["interpreters"]:
        extract(INPUTS / f"python-{version}.zip", WORK / "python" / version)
        for wheel in manifest["dependencies"][version]:
            extract(INPUTS / wheel, WORK / "deps" / version)
    for case in manifest["cases"]:
        tests = PurePosixPath(case["selectors"][0].split("::")[0]).parts[:-1]
        def in_tests(parts):
            return parts[:len(tests)] == tests
        for label in ("buggy", "fixed"):
            base = INPUTS / f"projects/{case['project']}-{case[label]}.zip"
            worktree = WORK / "cases" / case["id"] / label
            extract(base, worktree, strip_root=True, choose=lambda parts: not in_tests(parts))
            fixed = INPUTS / f"projects/{case['project']}-{case['fixed']}.zip"
            extract(fixed, worktree, strip_root=True, choose=in_tests)
    print(f"Prepared {len(manifest['cases'])} case pairs on {len(manifest['interpreters'])} interpreters.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("acquire", "prepare"))
    {"acquire": acquire, "prepare": prepare}[parser.parse_args().action]()
