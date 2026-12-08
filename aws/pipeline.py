"""The AWS run: raw file to S3, sample rebuilt by PySpark in a SageMaker Processing job, counted in Athena where the
account allows it, B+G and B+G+J fitted in a SageMaker training job, then compared with the local run.

    python aws/pipeline.py setup      # private bucket and one SageMaker role (S3 access limited to the bucket)
    python aws/pipeline.py upload     # raw loan file
    python aws/pipeline.py spark      # SageMaker Processing, Spark 3.5: s3://<bucket>/sample/
    python aws/pipeline.py athena     # table on the sample; row counts by split (skipped if Athena is not available)
    python aws/pipeline.py train      # SageMaker training job, scikit-learn 1.4-2 container
    python aws/pipeline.py parity     # reports/aws/parity.json
    python aws/pipeline.py teardown   # empties and deletes the bucket and the role

Region us-east-1, credentials from the default profile (`aws login`). Ids and timings go to reports/aws/state.json.
Needs boto3 and the SageMaker Python SDK v2 (`pip install boto3 "sagemaker<3"`).
"""
import io
import json
import shutil
import sys
import tarfile
import tempfile
import time
from pathlib import Path

import boto3

ROOT = Path(__file__).resolve().parents[1]
REGION = "us-east-1"
INSTANCE = "ml.m5.xlarge"
RAW = ROOT / "data_raw" / "accepted_2007_to_2018Q4.csv.gz"
STATE = ROOT / "reports" / "aws" / "state.json"
ROLE = "btcr-sagemaker"
TAGS = [{"Key": "project", "Value": "borrower-text-and-credit-risk"}]


def state():
    return json.loads(STATE.read_text()) if STATE.exists() else {}


def save(**kw):
    s = state()
    s.update(kw)
    STATE.parent.mkdir(parents=True, exist_ok=True)
    STATE.write_text(json.dumps(s, indent=2, default=str))
    return s


def session():
    import sagemaker
    return sagemaker.Session(boto3.Session(region_name=REGION), default_bucket=state()["bucket"])


def setup():
    account = boto3.client("sts").get_caller_identity()["Account"]
    b = f"btcr-{account}-{REGION}"
    s3 = boto3.client("s3", region_name=REGION)
    if b not in [x["Name"] for x in s3.list_buckets()["Buckets"]]:
        s3.create_bucket(Bucket=b)
    s3.put_public_access_block(Bucket=b, PublicAccessBlockConfiguration={
        "BlockPublicAcls": True, "IgnorePublicAcls": True, "BlockPublicPolicy": True, "RestrictPublicBuckets": True})
    s3.put_bucket_tagging(Bucket=b, Tagging={"TagSet": TAGS})
    iam = boto3.client("iam")
    trust = {"Version": "2012-10-17", "Statement": [{"Effect": "Allow", "Principal": {"Service": "sagemaker.amazonaws.com"},
                                                      "Action": "sts:AssumeRole"}]}
    policy = {"Version": "2012-10-17", "Statement": [
        {"Effect": "Allow", "Action": ["s3:GetObject", "s3:PutObject", "s3:DeleteObject"], "Resource": f"arn:aws:s3:::{b}/*"},
        {"Effect": "Allow", "Action": ["s3:ListBucket", "s3:GetBucketLocation"], "Resource": f"arn:aws:s3:::{b}"},
        {"Effect": "Allow", "Action": ["logs:CreateLogGroup", "logs:CreateLogStream", "logs:PutLogEvents",
                                       "logs:DescribeLogStreams", "cloudwatch:PutMetricData", "ecr:GetAuthorizationToken",
                                       "ecr:BatchGetImage", "ecr:GetDownloadUrlForLayer",
                                       "ecr:BatchCheckLayerAvailability"], "Resource": "*"}]}
    try:
        arn = iam.create_role(RoleName=ROLE, AssumeRolePolicyDocument=json.dumps(trust), Tags=TAGS)["Role"]["Arn"]
        time.sleep(10)                                     # a new role takes a few seconds to become usable
    except iam.exceptions.EntityAlreadyExistsException:
        arn = iam.get_role(RoleName=ROLE)["Role"]["Arn"]
    iam.put_role_policy(RoleName=ROLE, PolicyName="btcr-access", PolicyDocument=json.dumps(policy))
    print(json.dumps(save(bucket=b, sagemaker_role=arn), indent=1))


def upload():
    b = state()["bucket"]
    boto3.client("s3", region_name=REGION).upload_file(str(RAW), b, f"raw/{RAW.name}")
    print("uploaded", RAW.name, "to", b)


def spark():
    from sagemaker.spark.processing import PySparkProcessor
    s = state()
    b = s["bucket"]
    proc = PySparkProcessor(base_job_name="btcr-build-sample", framework_version="3.5", role=s["sagemaker_role"],
                            instance_count=1, instance_type=INSTANCE, max_runtime_in_seconds=3600,
                            sagemaker_session=session(), tags=TAGS)
    start = time.time()
    proc.run(submit_app=str(ROOT / "aws" / "spark_build_sample.py"),
             arguments=[f"s3://{b}/raw/{RAW.name}", f"s3://{b}/sample/"], wait=True, logs=False)
    job = proc.latest_job.describe()
    save(processing_job=job["ProcessingJobName"], processing_status=job["ProcessingJobStatus"],
         processing_failure=job.get("FailureReason"), processing_seconds=round(time.time() - start))
    print(job["ProcessingJobStatus"], job.get("FailureReason", ""))


def athena():
    b = state()["bucket"]
    ath = boto3.client("athena", region_name=REGION)
    out = {"OutputLocation": f"s3://{b}/athena/"}

    def q(sql):
        qid = ath.start_query_execution(QueryString=sql, ResultConfiguration=out)["QueryExecutionId"]
        while True:
            st = ath.get_query_execution(QueryExecutionId=qid)["QueryExecution"]["Status"]
            if st["State"] in ("SUCCEEDED", "FAILED", "CANCELLED"):
                break
            time.sleep(2)
        if st["State"] != "SUCCEEDED":
            raise RuntimeError(st.get("StateChangeReason", st["State"]))
        rows = ath.get_query_results(QueryExecutionId=qid)["ResultSet"]["Rows"]
        return [[c.get("VarCharValue") for c in r["Data"]] for r in rows]

    try:
        q("CREATE DATABASE IF NOT EXISTS btcr")
        q((ROOT / "aws" / "athena_table.sql").read_text().replace("{bucket}", b))
        q("MSCK REPAIR TABLE btcr.sample")
        main = q("SELECT split_main, count(*) FROM btcr.sample GROUP BY split_main ORDER BY 1")
        desc = q("SELECT split_desc, count(*) FROM btcr.sample GROUP BY split_desc ORDER BY 1")
        save(athena_counts={"split_main": dict(main[1:]), "split_desc": dict(desc[1:])}, athena_error=None)
    except Exception as e:                                # e.g. Athena not available on the account's plan
        save(athena_counts=None, athena_error=f"{type(e).__name__}: {e}")
    print(json.dumps({k: state().get(k) for k in ["athena_counts", "athena_error"]}, indent=1))


def train():
    from sagemaker.sklearn.estimator import SKLearn
    s = state()
    b = s["bucket"]
    src = Path(tempfile.mkdtemp())
    shutil.copy(ROOT / "aws" / "train_entry.py", src)
    shutil.copy(ROOT / "aws" / "requirements.txt", src)
    shutil.copytree(ROOT / "src" / "btcr", src / "btcr", ignore=shutil.ignore_patterns("__pycache__"))
    plan = (ROOT / "logs" / "plan_hash.txt").read_text().split()[0]
    est = SKLearn(entry_point="train_entry.py", source_dir=str(src), framework_version="1.4-2", py_version="py3",
                  role=s["sagemaker_role"], instance_type=INSTANCE, instance_count=1, max_run=3 * 3600,
                  hyperparameters={"plan-sha256": plan, "seeds": 5}, sagemaker_session=session(),
                  base_job_name="btcr-main-window", output_path=f"s3://{b}/sagemaker/", code_location=f"s3://{b}/code",
                  tags=TAGS)
    start = time.time()
    est.fit({"sample": f"s3://{b}/sample/"}, wait=True, logs=False)
    job = est.latest_training_job.describe()
    save(training_job=job["TrainingJobName"], training_status=job["TrainingJobStatus"],
         training_failure=job.get("FailureReason"), training_billable_seconds=job.get("BillableTimeInSeconds"),
         training_wall_seconds=round(time.time() - start))
    if job["TrainingJobStatus"] == "Completed":
        bucket, key = job["ModelArtifacts"]["S3ModelArtifacts"].replace("s3://", "").split("/", 1)
        obj = boto3.client("s3", region_name=REGION).get_object(Bucket=bucket, Key=key)["Body"].read()
        with tarfile.open(fileobj=io.BytesIO(obj)) as t:
            metrics = json.load(t.extractfile("metrics.json"))
        save(training_metrics=metrics)
        print(json.dumps(metrics, indent=1))
    else:
        print(job["TrainingJobStatus"], job.get("FailureReason"))


def parity():
    import pandas as pd
    s = state()
    local = pd.read_parquet(ROOT / "data" / "sample.parquet", columns=["split_main", "split_desc"])
    res = json.loads((ROOT / "reports" / "main" / "results.json").read_text())
    m = s["training_metrics"]
    ath = s.get("athena_counts") or {}
    rows = {}
    for col in ["split_main", "split_desc"]:
        lc = {k: int(v) for k, v in local[col].value_counts().items()}
        for k in sorted(set(lc) | set(m["counts"][col])):
            rows[f"{col}={k}"] = {"local": lc.get(k), "sagemaker": m["counts"][col].get(k),
                                  "athena": int(ath[col][k]) if col in ath and k in ath[col] else None}
    agree = all(v["local"] == v["sagemaker"] and v["athena"] in (None, v["local"]) for v in rows.values())
    auc = {k: {"local": res["auc_test"][k]["estimate"], "aws": m["auc_test_mean_of_seeds"][k]} for k in ["B+G", "B+G+J"]}
    out = {"row_counts": rows, "row_counts_agree": agree, "athena": "used" if ath else s.get("athena_error"),
           "auc_test": auc,
           "auc_agree_to_3_decimals": all(round(v["local"], 3) == round(v["aws"], 3) for v in auc.values()),
           "largest_auc_difference": max(abs(v["local"] - v["aws"]) for v in auc.values()),
           "processing_seconds": s.get("processing_seconds"),
           "training_billable_seconds": s.get("training_billable_seconds"), "instance_type": INSTANCE}
    (ROOT / "reports" / "aws" / "parity.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=1))


def teardown():
    s = state()
    b = s.get("bucket")
    if b:
        boto3.resource("s3", region_name=REGION).Bucket(b).objects.all().delete()
        boto3.client("s3", region_name=REGION).delete_bucket(Bucket=b)
    iam = boto3.client("iam")
    try:
        iam.delete_role_policy(RoleName=ROLE, PolicyName="btcr-access")
        iam.delete_role(RoleName=ROLE)
    except iam.exceptions.NoSuchEntityException:
        pass
    save(bucket=None, sagemaker_role=None, torn_down=time.strftime("%Y-%m-%d"))
    print("bucket and role deleted")


if __name__ == "__main__":
    {"setup": setup, "upload": upload, "spark": spark, "athena": athena, "train": train, "parity": parity,
     "teardown": teardown}[sys.argv[1]]()
