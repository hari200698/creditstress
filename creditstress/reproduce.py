"""Create a clean, isolated reproduction without overwriting the reviewed artifacts."""

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
import numpy as np


HASH_KEYS = {"version", "model"}  # 12-character IDs hashed from fitted coefficients
OUTPUTS = ["study/results.json", "audit.json", "comparison.json", "study/reassessment.json",
           "runs/real/model.json", "runs/real/report.json", "runs/real/bounds.json", "replay.json"]


def is_model_id(value):
    return isinstance(value, str) and len(value) == 12 and all(c in "0123456789abcdef" for c in value)


def compare(a, b, rtol=1e-5, atol=1e-7, ids=None, key=None):
    """Recursive comparison. A model ID may differ between machines, because it hashes
    coefficients that can differ in the last floating-point digits; the coefficients
    themselves are compared numerically instead."""
    if isinstance(a, dict):
        assert a.keys() == b.keys(), (sorted(a), sorted(b))
        for k in a:
            compare(a[k], b[k], rtol, atol, ids, k)
    elif isinstance(a, list):
        assert len(a) == len(b)
        for v, w in zip(a, b):
            compare(v, w, rtol, atol, ids, key)
    elif isinstance(a, float):
        np.testing.assert_allclose(a, b, rtol=rtol, atol=atol)
    elif key in HASH_KEYS and is_model_id(a) and is_model_id(b):
        if a != b and ids is not None:
            ids.add((a, b))
    else:
        assert a == b, (a, b)


def check_outputs(src, dest):
    """Compare saved results in src with a rebuild in dest. Returns differing model IDs."""
    ids = set()
    for f in OUTPUTS:
        a, b = (json.loads((p / f).read_text()) for p in (src, dest))
        if f == "replay.json":
            for key in ("p50_score_ms", "p95_score_ms"):
                a.pop(key)
                b.pop(key)
        tight = f == "runs/real/model.json"
        compare(a, b, rtol=1e-12 if tight else 1e-5, atol=1e-15 if tight else 1e-7, ids=ids)
    return sorted(ids)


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
    for name in [*src.glob("*.py"), src / "unemployment.csv", src / "features.sql"]:
        shutil.copy2(name, dest / name.name)

    (dest/"evidence").mkdir()
    for name in ("python.json","spark.json"):
        shutil.copy2(src/"evidence"/name,dest/"evidence"/name)

    def call(*cmd):
        print("Running", cmd[0], flush=True)
        subprocess.run([sys.executable, *cmd], cwd=dest, check=True)

    call("risk.py", raw, "runs/real")
    call("bounds.py", raw, "runs/real")
    call("-c", "import sys,audit,compare,reassessment,study,replay; "
               "d=audit.read(sys.argv[1],extra=audit.EXTRA); "
               "audit.run(d); compare.evaluate(d); reassessment.run(d); "
               "study.run(d); replay.replay(d)",raw)
    call("seal.py")
    call("-m", "unittest", "-v")
    call("parity.py")
    call("decision.py")
    call("review.py")

    ids = check_outputs(src, dest)
    if ids:
        print("Model IDs differ only because the coefficients differ in the last digits:", ids)
    if args.track:
        call("tracking.py")
    print("Reproduction passed in", dest)


if __name__ == "__main__":
    main()
