"""Exercise a different-weight release and a failed gate in a separate local registry."""
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4
import numpy as np
import lifecycle as lc
from compare import prepare, train_revision
from risk import read, score


def verify(raw):
    d = prepare(raw)
    sample = d[d.year == 2015]
    # This command runs in its own process. Never change the serving registry.
    lc.NAME = "CreditStress-Review-" + uuid4().hex
    c = lc.client()
    c.create_registered_model(lc.NAME)
    experiment = c.create_experiment(lc.NAME, artifact_location=Path("tracking/artifacts").resolve().as_uri())
    records = {}

    def register(label, end, price=False):
        m, r = train_revision(d, end, price)
        run = c.create_run(experiment, run_name=label)
        rid = run.info.run_id
        try:
            with TemporaryDirectory() as tmp:
                for name, obj in [("model",m),("report",r)]:
                    Path(tmp,name+".json").write_text(json.dumps(obj,allow_nan=False))
                c.log_artifacts(rid, tmp, "bundle")
            for k,v in r["test"].items():
                c.log_metric(rid,k,float(v))
            source = run.info.artifact_uri.rstrip("/") + "/bundle"
            version = str(c.create_model_version(lc.NAME,source,run_id=rid).version)
            c.set_terminated(rid)
        except Exception:
            c.set_terminated(rid,status="FAILED")
            raise
        records[label] = dict(revision=version, **r)
        return version

    def scores(expected):
        v = str(c.get_model_version_by_alias(lc.NAME,"active").version)
        if v != expected:
            raise RuntimeError("Unexpected active revision")
        return score(lc.bundle(c,v)[1],sample)

    base = register("price",2009,True)
    c.set_registered_model_alias(lc.NAME,"benchmark",base)
    lc.select(c,base)
    before = scores(base)
    candidate = register("six_inputs",2009)
    lc.select(c,candidate)
    try:
        after = scores(candidate)
        if np.allclose(before,after):
            raise RuntimeError("Identical predictions")
        newer = register("extended_training",2010)
        try:
            lc.select(c,newer)
        except ValueError as exc:
            if str(exc) != "Regression check failed":
                raise
            records["rejection"] = str(exc)
        else:
            raise RuntimeError("Expected extended-training regression")
        np.testing.assert_array_equal(after,scores(candidate))
    finally:
        lc.select(c,base,rollback=True)
    np.testing.assert_array_equal(before,scores(base))
    records["rollback_rows"] = len(before)
    records["changed_scores"] = int((before!=after).sum())
    Path("evidence/registry-check.json").write_text(json.dumps(records,indent=2)+"\n")
    print("Rollback verified",len(before))


if __name__ == "__main__":
    verify(read(sys.argv[1],extra=["last_pymnt_d"]))
