"""Single-writer local registry and restart-safe scheduled batch job."""

import argparse, json, os, tempfile
from pathlib import Path
from urllib.parse import urlparse
from urllib.request import url2pathname
import pandas as pd
import numpy as np
import time
from serve import service
from risk import score, monitor, train, read
from ingest import digest
from bench import files

NAME = "CreditStress-Benchmark"


def client():
    from tracking import MlflowClient

    uri = Path("tracking/metadata").resolve().as_uri()
    return MlflowClient(tracking_uri=uri, registry_uri=uri)


def bundle(c, version):
    v = c.get_model_version(NAME, str(version))
    uri = urlparse(v.source)
    if uri.scheme != "file" or uri.netloc:
        raise ValueError("Local registry only")
    path = Path(url2pathname(uri.path)).resolve()
    if not path.is_relative_to(Path("tracking/artifacts").resolve()):
        raise ValueError("Unknown artifact store")
    server = service(path, 0)
    server.server_close()
    model = json.loads((path / "model.json").read_text())
    if model["source"] != "USER CSV":
        raise ValueError("Fixture cannot be released")
    return path, model, json.loads((path / "report.json").read_text())


def gate(candidate, base):
    a, b = candidate["test"], base["test"]
    return (
        candidate["passed"] is True
        and candidate.get("evaluation") is not None
        and candidate.get("evaluation") == base.get("evaluation")
        and a["rows"] == b["rows"]
        and a["brier"] <= b["brier"] + 1e-10
        and a["auc"] >= b["auc"] - 1e-10
        and abs(a["observed"] - b["observed"]) < 1e-10
        and abs(a["predicted"] - a["observed"])
        <= abs(b["predicted"] - b["observed"]) + 1e-10
    )


def select(c, version, rollback=False):
    path, m, report = bundle(c, version)
    current = {k: str(v) for k, v in c.get_registered_model(NAME).aliases.items()}
    if rollback and str(version) != current.get("previous"):
        raise ValueError("Invalid rollback")
    if not rollback:
        _, old, ref = bundle(c, current.get("active", current["benchmark"]))
        if not gate(report, ref):
            raise ValueError("Regression check failed")
        if (
            m["version"] != old["version"]
            and report["test"]["brier"] >= ref["test"]["brier"]
        ):
            raise ValueError("No Brier improvement")
    if current.get("active") and str(version) != current["active"]:
        c.set_registered_model_alias(NAME, "previous", current["active"])
    c.set_registered_model_alias(NAME, "active", str(version))
    if str(c.get_model_version_by_alias(NAME, "active").version) != str(version):
        raise RuntimeError("Alias mismatch")
    return m["version"]


def rebuild(c, archive, end=None):
    """Without end: rebuild the original artifact from the original archive.
    With end: fit the six-input model on loans through that year and evaluate it
    on the same 2015 cohort, so a model with different weights can be released."""
    if end is None and (
        digest(archive)
        != json.loads(Path("evidence/source.json").read_text())["sha256"]
    ):
        raise ValueError("Expected the original evaluation archive")
    eid = c.get_experiment_by_name("CreditStress-36m").experiment_id
    rid = c.create_run(eid, run_name="retrain-36m" if end is None else f"retrain-through-{end}").info.run_id
    try:
        with tempfile.TemporaryDirectory() as tmp:
            if end is None:
                report = train(archive, tmp)
            else:
                from compare import prepare, train_revision

                model, report = train_revision(prepare(read(archive, extra=["last_pymnt_d"])), end)
                for name, obj in [("model", model), ("report", report)]:
                    Path(tmp, name + ".json").write_text(json.dumps(obj, indent=2, allow_nan=False))
            for k, v in report["test"].items():
                c.log_metric(rid, k, float(v))
            c.log_artifacts(rid, tmp, "bundle")
            src = c.get_run(rid).info.artifact_uri.rstrip("/") + "/bundle"
            version = c.create_model_version(NAME, src, run_id=rid).version
            c.set_registered_model_alias(NAME, "candidate", version)
            select(c, version)
        c.set_terminated(rid)
        print("Approved registry revision", version)
    except Exception:
        c.set_terminated(rid, status="FAILED")
        raise


def batch(c, root):
    v = c.get_model_version_by_alias(NAME, "active")
    _, model, _ = bundle(c, v.version)
    out = Path("tracking/batches") / model["version"]
    out.mkdir(exist_ok=True, parents=True)
    reports = {}
    for yr, p in files(root):
        if yr < 2015:
            continue
        key = f"{yr}-{p.stem}"
        dest = out / key
        if not dest.exists():
            frame = pd.read_parquet(p)
            if yr == 2015:
                frame = frame[frame.resolved]
            with tempfile.TemporaryDirectory(dir=out) as tmp:
                stage = Path(tmp) / "batch"
                stage.mkdir()
                frame[["id"]].assign(pd=score(model, frame)).to_parquet(
                    stage / "scores.parquet", index=False
                )
                stats = monitor(model, frame)
                stats["scores_hash"] = digest(stage / "scores.parquet")
                (stage / "stats.json").write_text(json.dumps(stats, allow_nan=False))
                stage.rename(dest)
        stats = json.loads((dest / "stats.json").read_text())
        if digest(dest / "scores.parquet") != stats["scores_hash"]:
            raise ValueError("Score file corrupted")
        reports[yr] = stats
    result = dict(
        version=model["version"],
        rows=sum(r["rows"] for r in reports.values()),
        years=reports,
    )
    if not reports:
        raise ValueError("No scoring partitions")
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        path = Path(tmp) / "current.json"
        path.write_text(json.dumps(result, indent=2))
        path.replace(out / "current.json")
    print(
        result["version"], result["rows"], {k: v["review"] for k, v in reports.items()}
    )
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "action",
        choices=["initialize", "retrain", "rollback", "batch", "serve", "schedule"],
    )
    p.add_argument("input", nargs="?", type=Path)
    p.add_argument("--end", type=int, help="retrain only: last training issuance year (2009 or 2010)")
    args = p.parse_args()
    c = client()
    aliases = c.get_registered_model(NAME).aliases
    if args.action == "initialize":
        if "active" not in aliases:
            select(c, aliases["benchmark"])
    elif args.action == "retrain":
        rebuild(c, args.input, args.end)
    elif args.action == "rollback":
        print(select(c, aliases["previous"], True))
    elif args.action == "batch":
        batch(c, args.input)
    elif args.action == "schedule":
        while True:
            batch(c, args.input)
            time.sleep(86400)
    else:
        service(bundle(c, aliases["active"])[0]).serve_forever()
