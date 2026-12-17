"""One bounded sandbox job with mandatory teardown. Run only from creditstress/."""

import argparse, os, sys, json, shutil, subprocess, time, tempfile, uuid
from pathlib import Path
from cloud_input import reconcile
from row_input import build

REGION = "us-east-1"
PROFILE = "creditstress"


def command(args, **kw):
    return subprocess.run(args, text=True, check=True, **kw)


def aws(*args):
    r = command(
        [
            "aws",
            *args,
            "--region",
            REGION,
            "--profile",
            PROFILE,
            "--output",
            "json",
            "--no-cli-pager",
        ],
        stdout=subprocess.PIPE,
        timeout=120,
    )
    return json.loads(r.stdout) if r.stdout.strip() else {}


def check_identity(arn):
    if not arn.startswith("arn:aws:iam::") or not arn.endswith(
        ":user/creditstress-runner"
    ):
        raise ValueError("Use the dedicated creditstress-runner IAM profile only")


def execute(job, folder):
    bucket = "s3://" + job["bucket"]
    src = bucket + "/input"
    script = bucket + "/code/row_job.py"
    uploads = [(folder / "row_job.py", script)]
    for year in range(2015, 2019):
        uploads.append((folder / f"{year}.parquet", f"{src}/vintage={year}/features.parquet"))
    for filename, target in uploads:
        aws("s3", "cp", str(filename), target, "--only-show-errors", "--sse", "AES256")
    opts = " ".join(
        "--conf " + k + "=" + v
        for k, v in {
            "spark.dynamicAllocation.enabled": "false",
            "spark.executor.instances": "2",
            "spark.executor.cores": "1",
            "spark.driver.cores": "1",
            "spark.driver.memory": "2g",
            "spark.executor.memory": "2g",
            "spark.sql.shuffle.partitions": "4",
        }.items()
    )
    launch = dict(
        applicationId=job["app"],
        executionRoleArn=job["role"],
        clientToken=uuid.uuid4().hex,
        executionTimeoutMinutes=10,
        tags={"Project": "CreditStress"},
        name="vintage-check",
        jobDriver=dict(
            sparkSubmit=dict(
                entryPoint=script,
                entryPointArguments=[src, bucket + "/output/"],
                sparkSubmitParameters=opts,
            )
        ),
        configurationOverrides=dict(
            monitoringConfiguration=dict(
                s3MonitoringConfiguration=dict(logUri=bucket + "/logs/")
            )
        ),
    )
    payload = folder / "launch.json"
    payload.write_text(json.dumps(launch))
    run = aws(
        "emr-serverless", "start-job-run", "--cli-input-json", "file://" + str(payload)
    )["jobRunId"]
    flags = ["--application-id", job["app"], "--job-run-id", run]
    terminal = False
    try:
        deadline = time.monotonic() + 780
        while time.monotonic() < deadline:
            data = aws("emr-serverless", "get-job-run", *flags)["jobRun"]
            state = data["state"]
            print(state, flush=True)
            if state in ["SUCCESS", "FAILED", "CANCELLED"]:
                terminal = True
                if state != "SUCCESS":
                    raise RuntimeError(data.get("stateDetails", state))
                break
            time.sleep(10)
        else:
            raise TimeoutError("Job timed out")
    finally:
        if not terminal:
            aws("emr-serverless", "cancel-job-run", *flags)
    query = aws(
        "athena",
        "start-query-execution",
        "--work-group",
        job["bucket"],
        "--query-string",
        'SELECT vintage,loans,mean_pd,loss_proxy FROM "'
        + job["database"]
        + '".vintage_scores ORDER BY vintage',
    )
    q = ["--query-execution-id", query["QueryExecutionId"]]
    for _ in range(30):
        info = aws("athena", "get-query-execution", *q)["QueryExecution"]
        status = info["Status"]["State"]
        if status == "SUCCEEDED":
            break
        if status in ("FAILED", "CANCELLED"):
            raise RuntimeError(info["Status"])
        time.sleep(2)
    else:
        aws("athena", "stop-query-execution", *q)
        raise TimeoutError("Athena timeout")
    rows = aws("athena", "get-query-results", *q)["ResultSet"]["Rows"][1:]
    values = [[x["VarCharValue"] for x in row["Data"]] for row in rows]
    reconcile(json.loads((folder / "expected.json").read_text()), values)
    return dict(
        scoring="six-feature row-level Spark SQL",
        vintages=values,
        emr_usage=data.get("totalResourceUtilization"),
        athena_bytes=info["Statistics"]["DataScannedInBytes"],
    )


def main(root):
    if any(
        os.getenv(k)
        for k in (
            "AWS_ACCESS_KEY_ID",
            "AWS_SECRET_ACCESS_KEY",
            "AWS_SESSION_TOKEN",
            "AWS_ROLE_ARN",
        )
    ):
        raise RuntimeError("Use a profile-only shell")
    os.environ.update(AWS_PROFILE=PROFILE, AWS_REGION=REGION, CHECKPOINT_DISABLE="1")
    check_identity(aws("sts", "get-caller-identity")["Arn"])
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        build(root, folder)
        tfdir = Path("tracking") / ("aws-" + uuid.uuid4().hex[:10])
        tfdir.mkdir(parents=True)
        for file in list(Path("../infra").glob("*.tf")) + [
            Path("../infra/.terraform.lock.hcl")
        ]:
            shutil.copy2(file, tfdir / file.name)

        def tf(*args, capture=False):
            return command(
                ["terraform", "-chdir=" + str(tfdir), *args],
                stdout=subprocess.PIPE if capture else None,
            ).stdout

        print("Run-specific Terraform state:", tfdir, flush=True)
        tf("init", "-input=false", "-lockfile=readonly")
        tf("validate")
        tf("plan", "-out=approved.tfplan", "-input=false")
        plan = json.loads(tf("show", "-json", "approved.tfplan", capture=True))
        if any(
            r["change"]["actions"] != ["create"]
            for r in plan["resource_changes"]
            if r["mode"] == "managed"
        ):
            raise RuntimeError("Unexpected plan")
        try:
            tf("apply", "-input=false", "approved.tfplan")
            job = json.loads(tf("output", "-json", "job", capture=True))
            receipt = execute(job, folder)
        finally:
            for attempt in range(3):
                try:
                    tf("destroy", "-auto-approve", "-input=false")
                    if tf("state", "list", capture=True).strip():
                        raise RuntimeError("Nonempty state")
                    break
                except (subprocess.CalledProcessError, RuntimeError):
                    if attempt == 2:
                        print("CLEANUP INCOMPLETE:", tfdir, file=sys.stderr)
                        raise
                    time.sleep(15)
        receipt["terraform_state_empty"] = True
        Path("evidence/aws-rows.json").write_text(json.dumps(receipt, indent=2))
        print("Reconciled. Terraform state empty. Remove the access stack separately.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("features", type=Path)
    parser.add_argument("--live", required=True, action="store_true")
    main(parser.parse_args().features)
