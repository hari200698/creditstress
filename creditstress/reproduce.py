"""Create a clean, isolated reproduction without overwriting the reviewed artifacts."""

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
import numpy as np


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("archive", type=Path)
    cli.add_argument("destination", type=Path)
    cli.add_argument("--track", action="store_true")
    args = cli.parse_args()
    raw = args.archive.resolve(strict=True)
    src = Path(__file__).resolve().parent
    dest = args.destination.resolve()
    dest.mkdir(parents=True, exist_ok=False)
    for name in [*src.glob("*.py"), src / "unemployment.csv"]:
        shutil.copy2(name, dest / name.name)

    def call(*cmd):
        print("Running", cmd[0], flush=True)
        subprocess.run([sys.executable, *cmd], cwd=dest, check=True)

    call("risk.py", raw, "runs/real")
    call("audit.py", raw)
    call("compare.py", raw)
    call("study.py", raw)
    call("replay.py", raw)
    call("seal.py")
    call("-m", "unittest", "-v")
    call("parity.py")
    call("decision.py")
    call("review.py")

    def compare(a, b):
        if isinstance(a, dict):
            assert a.keys() == b.keys()
            for k in a:
                compare(a[k], b[k])
        elif isinstance(a, list):
            assert len(a) == len(b)
            for v, w in zip(a, b):
                compare(v, w)
        elif isinstance(a, float):
            np.testing.assert_allclose(a, b, rtol=1e-5, atol=1e-7)
        else:
            assert a == b, (a, b)

    for f in ["study/results.json", "audit.json", "comparison.json"]:
        for_check = lambda p: json.loads((p / f).read_text())
        a, b = for_check(src), for_check(dest)
        if f == "audit.json":
            # Hashes can differ between numerical environments.
            a["original"].pop("version")
            b["original"].pop("version")
        compare(a, b)
    if args.track:
        call("tracking.py")
    print("Reproduction passed in", dest)


if __name__ == "__main__":
    main()
