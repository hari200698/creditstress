"""Ingest completed experiments into a local MLflow file store. No network service."""

import hashlib
import json
import os
from pathlib import Path

os.environ["MLFLOW_DISABLE_TELEMETRY"] = "true"
os.environ["DO_NOT_TRACK"] = "true"
os.environ["MLFLOW_ALLOW_FILE_STORE"] = "true"
import mlflow
from mlflow import MlflowClient


def record():
    root = Path("tracking").resolve()
    root.mkdir(exist_ok=True)
    uri = (root / "metadata").as_uri()
    mlflow.set_tracking_uri(uri)
    mlflow.set_registry_uri(uri)
    client = MlflowClient(tracking_uri=uri, registry_uri=uri)
    experiment = "CreditStress-36m"
    current = client.get_experiment_by_name(experiment)
    eid = (
        current.experiment_id
        if current
        else client.create_experiment(
            experiment, artifact_location=(root / "artifacts").as_uri()
        )
    )
    results = json.loads(Path("study/results.json").read_text())
    model = json.loads(Path("runs/real/model.json").read_text())
    manifest = json.loads(Path("manifest.json").read_text())
    from seal import mismatches

    changed = mismatches(manifest)
    if changed:
        raise ValueError(
            "Files differ from manifest.json (run from the creditstress folder of the full repository): "
            + ", ".join(changed[:10])
        )
    fingerprint = hashlib.sha256(Path("manifest.json").read_bytes()).hexdigest()

    def log(name, params, metrics, files=()):
        run = client.create_run(
            eid,
            run_name=name,
            tags={
                "study_hash": fingerprint,
                "scope": "retrospective",
                "serving_version": model["version"],
            },
        )
        rid = run.info.run_id
        try:
            for k, v in params.items():
                client.log_param(rid, k, str(v))
            for k, v in metrics.items():
                if type(v) in [float, int]:
                    client.log_metric(rid, k, float(v))
            for f in files:
                client.log_artifact(rid, f, "bundle")
            client.set_terminated(rid)
        except Exception:
            client.set_terminated(rid, status="FAILED")
            raise
        return rid

    runs = []
    for yr, f in results["folds"].items():
        params = dict(
            year=yr,
            train=f["train"],
            test=f["test"],
            seasoning_months=48,
            train_chargeoffs=f["training_chargeoffs"],
        )
        for k in ("core", "tree"):
            runs.append(
                log(yr + "-pd-" + k, dict(params, task="chargeoff", model=k), f[k])
            )
        for name, stats in f["severity"].items():
            runs.append(
                log(
                    yr + "-severity-" + name,
                    dict(params, task="severity", model=name, pd_model="core"),
                    stats,
                )
            )
    for name, stats in results["frozen"]["severity"].items():
        runs.append(
            log(
                "fixed-2015-" + name,
                dict(
                    year=2015,
                    task="retrospective",
                    model=name,
                    pd_model=model["version"],
                ),
                stats,
            )
        )
    # Native bundles preserve the exact scoring scripts. Registry entries are not pyfunc models.
    versions = {}
    for name, files, alias in [
        (
            "CreditStress-Benchmark",
            [
                "runs/real/model.json",
                "runs/real/report.json",
                "risk.py",
                "serve.py",
                "manifest.json",
                "audit.json",
                "replay.json",
            ]
            + [f for f in ["runs/real/bounds.json"] if Path(f).exists()],
            "benchmark",
        ),
        (
            "CreditStress-TreeStudy",
            [
                "study/pd.ubj",
                "study/severity.ubj",
                "study/results.json",
                "study.py",
                "audit.py",
                "risk.py",
                "manifest.json",
            ],
            "research",
        ),
    ]:
        runid = log(
            name,
            dict(alias=alias, format="native", xgboost=results["version"]),
            {},
            files,
        )
        runs.append(runid)
        if not any(m.name == name for m in client.search_registered_models()):
            client.create_registered_model(name)
        source = client.get_run(runid).info.artifact_uri.rstrip("/") + "/bundle"
        ver = client.create_model_version(
            name, source, run_id=runid, tags={"study_hash": fingerprint}
        )
        client.set_registered_model_alias(name, alias, ver.version)
        stored = client.get_model_version_by_alias(name, alias)
        assert stored.run_id == runid
        versions[name] = dict(version=str(stored.version), alias=alias)
    assert all(client.get_run(r).info.status == "FINISHED" for r in runs)
    receipt = dict(
        mlflow=mlflow.__version__,
        experiment=experiment,
        completed=len(runs),
        study_hash=fingerprint,
        models=versions,
        gates=results["gates"],
    )
    (root / "receipt.json").write_text(json.dumps(receipt, indent=2))
    print(receipt)


if __name__ == "__main__":
    record()
