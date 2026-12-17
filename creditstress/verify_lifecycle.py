"""Verify a local rebuild and restore the benchmark. Requires an initialized registry."""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import lifecycle as lc


def verify(archive, root):
    c = lc.client()

    def active():
        return str(c.get_model_version_by_alias(lc.NAME, "active").version)

    start = active()
    benchmark = str(c.get_model_version_by_alias(lc.NAME, "benchmark").version)
    _, original, ref = lc.bundle(c, benchmark)
    if start != benchmark:
        raise RuntimeError("Start with the benchmark active")
    result = {"benchmark": start, "model": original["version"]}
    try:
        lc.rebuild(c, archive)
        revision = active()
        candidate = c.get_model_version_by_alias(lc.NAME, "candidate")
        run = c.get_run(candidate.run_id)
        _, model, report = lc.bundle(c, revision)
        if (revision == start or str(candidate.version) != revision
                or run.info.status != "FINISHED" or not lc.gate(report, ref)):
            raise RuntimeError("Release gate or registration failed")
        result.update(candidate=revision, candidate_model=model["version"],
                      test=report["test"], run_status=run.info.status)
        scored = lc.batch(c, root)
        counts = {}
        for year, path in lc.files(root):
            if year < 2015:
                continue
            frame = pd.read_parquet(path)
            if year == 2015:
                frame = frame[frame.resolved]
            folder = Path("tracking/batches") / model["version"] / f"{year}-{path.stem}"
            saved = pd.read_parquet(folder / "scores.parquet")
            np.testing.assert_array_equal(saved.id, frame.id)
            np.testing.assert_allclose(saved.pd, lc.score(model, frame), atol=1e-12, rtol=0)
            counts[year] = len(saved)
        if set(counts) != set(range(2015, 2019)) or sum(counts.values()) != scored["rows"]:
            raise RuntimeError("Unexpected batch coverage")
        result["verified_rows"] = counts
    finally:
        if active() != start:
            lc.select(c, start, rollback=True)
        if active() != start:
            raise RuntimeError("Failed to restore original alias")
        print("Restored", active())
    restored = lc.batch(c, root)
    if restored["version"] != original["version"] or restored["rows"] != scored["rows"]:
        raise RuntimeError("Restored batch mismatch")
    result["restored"] = active()
    if model["version"] == original["version"]:
        if restored != scored:
            raise RuntimeError("Same-model replay mismatch")
        result["same_model_replay"] = True
    print(json.dumps(result, indent=2))
    Path("evidence/lifecycle.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    verify(Path(sys.argv[1]), Path(sys.argv[2]))
