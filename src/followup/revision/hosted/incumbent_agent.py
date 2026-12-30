"""Reuse the existing pilot workflow with checksum-pinned Actions Python archives."""

import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import urllib.request

ROOT = Path(__file__).resolve().parent
RUNTIMES = (
    ("3.10.11", "11114431484", "3d10b78a944ee1cf236bf09f3913d0db359d3e80954dbda6d55f447b34099bae"),
    ("3.11.9", "9947079978", "44f36d62c012443917754afe08df04a7f3c6088da3b7388b5f2991392f73131c"),
)


def interpreter(lane):
    version, release, digest = RUNTIMES[lane % 2]
    base = Path(os.environ["RUNNER_TOOL_CACHE"]) / "Python" / version / "x64"
    python = base / "bin" / f"python{version.rsplit('.', 1)[0]}"
    if not python.is_file():
        url = (f"https://github.com/actions/python-versions/releases/download/{version}-{release}/"
               f"python-{version}-linux-24.04-x64.tar.gz")
        with tempfile.TemporaryDirectory(prefix="ease-python-") as temp:
            archive = Path(temp) / "runtime.tgz"
            request = urllib.request.Request(url, headers={"User-Agent": "ease-real-workloads"})
            with urllib.request.urlopen(request, timeout=120) as source, archive.open("wb") as target:
                shutil.copyfileobj(source, target)
            with archive.open("rb") as source:
                actual = hashlib.file_digest(source, "sha256").hexdigest()
            if actual != digest:
                raise ValueError(f"Wrong runtime SHA-256 for Python {version}")
            base.mkdir(parents=True, exist_ok=True)
            subprocess.run(["tar", "-xzf", str(archive), "-C", str(base)], check=True)
    os.environ["LD_LIBRARY_PATH"] = str(base / "lib")
    probe = subprocess.run([str(python), "-m", "pip", "--version"], capture_output=True, check=False)
    if probe.returncode:
        subprocess.run([str(python), "-m", "ensurepip", "--upgrade"], check=True, timeout=60)
    return python


def main():
    lane = int(sys.argv[1])
    os.environ["PILOT_TOKEN"] = os.environ["TOKEN"]
    removed = subprocess.run(
        ["git", "config", "--local", "--unset-all", "http.https://github.com/.extraheader"],
        cwd=ROOT, capture_output=True, check=False,
    )
    if removed.returncode not in (0, 5):
        raise RuntimeError("Could not remove pilot checkout credentials before running upstream tests")
    worker = ROOT / "ease-live" / "worker.py"
    if lane == 6:
        os.execv(sys.executable, [sys.executable, str(worker), "coordinator"])
    python = interpreter(lane)
    os.execv(python, [str(python), str(worker), str(lane)])


if __name__ == "__main__":
    main()
