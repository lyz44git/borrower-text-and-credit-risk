"""The AWS run: raw file to S3, sample rebuilt by PySpark on EMR Serverless, counted in Athena, B+G and B+G+J fitted
in a SageMaker training job, then compared with the local run.

    python aws/pipeline.py setup      # bucket and the two service roles (S3 access limited to the bucket)
    python aws/pipeline.py upload     # raw loan file and code
    python aws/pipeline.py spark      # EMR Serverless job: s3://<bucket>/sample/
    python aws/pipeline.py athena     # table on the sample; row counts by split
    python aws/pipeline.py train      # SageMaker training job on ml.m5.2xlarge
    python aws/pipeline.py parity     # reports/aws/parity.json
    python aws/pipeline.py teardown   # deletes the EMR Serverless application (the bucket is kept)

Region us-east-1. Credentials come from the default AWS profile. Every id is written to reports/aws/state.json.
"""
import io
import json
import sys
import tarfile
import time
from pathlib import Path

import boto3

ROOT = Path(__file__).resolve().parents[1]
REGION = "us-east-1"
SKLEARN_IMAGE = "683313688378.dkr.ecr.us-east-1.amazonaws.com/sagemaker-scikit-learn:1.2-1-cpu-py3"
RAW = ROOT / "data_raw" / "accepted_2007_to_2018Q4.csv.gz"
STATE = ROOT / "reports" / "aws" / "state.json"
TAGS = [{"Key": "project", "Value": "borrower-text-and-credit-risk"}]


def state():
    return json.loads(STATE.read_text()) if STATE.exists() else {}


def save(**kw):
    s = state()
    s.update(kw)
    STATE.parent.mkdir(parents=True, exist_ok=True)
    STATE.write_text(json.dumps(s, indent=2, default=str))
    return s


def bucket():
    account = boto3.client("sts").get_caller_identity()["Account"]
    return f"btcr-{account}-{REGION}"


def role(iam, name, service, b, extra):
    trust = {"Version": "2012-10-17", "Statement": [{"Effect": "Allow", "Principal": {"Service": service},
                                                      "Action": "sts:AssumeRole"}]}
    s3 = [{"Effect": "Allow", "Action": ["s3:GetObject", "s3:PutObject", "s3:DeleteObject"],
           "Resource": f"arn:aws:s3:::{b}/*"},
          {"Effect": "Allow", "Action": ["s3:ListBucket", "s3:GetBucketLocation"], "Resource": f"arn:aws:s3:::{b}"}]
    try:
        arn = iam.create_role(RoleName=name, AssumeRolePolicyDocument=json.dumps(trust), Tags=TAGS)["Role"]["Arn"]
    except iam.exceptions.EntityAlreadyExistsException:
        arn = iam.get_role(RoleName=name)["Role"]["Arn"]
    iam.put_role_policy(RoleName=name, PolicyName="btcr-access",
                        PolicyDocument=json.dumps({"Version": "2012-10-17", "Statement": s3 + extra}))
    return arn


def setup():
    b = bucket()
    s3 = boto3.client("s3", region_name=REGION)
    if b not in [x["Name"] for x in s3.list_buckets()["Buckets"]]:
        s3.create_bucket(Bucket=b)
    s3.put_public_access_block(Bucket=b, PublicAccessBlockConfiguration={
        "BlockPublicAcls": True, "IgnorePublicAcls": True, "BlockPublicPolicy": True, "RestrictPublicBuckets": True})
    iam = boto3.client("iam")
    emr = role(iam, "btcr-emr-serverless", "emr-serverless.amazonaws.com", b, [])
    sm = role(iam, "btcr-sagemaker", "sagemaker.amazonaws.com", b, [
        {"Effect": "Allow", "Action": ["logs:CreateLogGroup", "logs:CreateLogStream", "logs:PutLogEvents",
                                       "logs:DescribeLogStreams", "cloudwatch:PutMetricData",
                                       "ecr:GetAuthorizationToken", "ecr:BatchGetImage",
                                       "ecr:GetDownloadUrlForLayer", "ecr:BatchCheckLayerAvailability"],
         "Resource": "*"}])
    print(json.dumps(save(bucket=b, emr_role=emr, sagemaker_role=sm), indent=1))


def source_tar():
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as t:
        t.add(ROOT / "aws" / "train_entry.py", "train_entry.py")
        t.add(ROOT / "aws" / "requirements.txt", "requirements.txt")
        for f in sorted((ROOT / "src" / "btcr").glob("*.py")):
            t.add(f, f"btcr/{f.name}")
    return buf.getvalue()


def upload():
    b = state()["bucket"]
    s3 = boto3.client("s3", region_name=REGION)
    s3.upload_file(str(RAW), b, f"raw/{RAW.name}")
    s3.upload_file(str(ROOT / "aws" / "spark_build_sample.py"), b, "code/spark_build_sample.py")
    s3.put_object(Bucket=b, Key="code/sourcedir.tar.gz", Body=source_tar())
    print("uploaded to", b)


def wait(fn, done, every=30):
    while True:
        status = fn()
        print(time.strftime("%H:%M:%S"), status, flush=True)
        if status in done:
            return status
        time.sleep(every)


def spark():
    s = state()
    emr = boto3.client("emr-serverless", region_name=REGION)
    app = s.get("emr_application")
    if not app:
        app = emr.create_application(name="btcr", releaseLabel="emr-7.5.0", type="SPARK",
                                     maximumCapacity={"cpu": "16 vCPU", "memory": "64 GB"},
                                     autoStopConfiguration={"enabled": True, "idleTimeoutMinutes": 5},
                                     tags={t["Key"]: t["Value"] for t in TAGS})["applicationId"]
        save(emr_application=app)
    b = s["bucket"]
    run = emr.start_job_run(applicationId=app, executionRoleArn=s["emr_role"], name="build-sample", jobDriver={
        "sparkSubmit": {"entryPoint": f"s3://{b}/code/spark_build_sample.py",
                        "entryPointArguments": [f"s3://{b}/raw/{RAW.name}", f"s3://{b}/sample/"],
                        "sparkSubmitParameters": "--conf spark.driver.memory=8g --conf spark.executor.memory=8g "
                                                 "--conf spark.executor.cores=2 --conf spark.executor.instances=2"}},
        configurationOverrides={"monitoringConfiguration": {"s3MonitoringConfiguration": {
            "logUri": f"s3://{b}/logs/emr/"}}})["jobRunId"]
    save(emr_job_run=run)
    status = wait(lambda: emr.get_job_run(applicationId=app, jobRunId=run)["jobRun"]["state"],
                  {"SUCCESS", "FAILED", "CANCELLED"})
    jr = emr.get_job_run(applicationId=app, jobRunId=run)["jobRun"]
    save(emr_status=status, emr_billed=jr.get("totalResourceUtilization"), emr_seconds=jr.get("totalExecutionDurationSeconds"))


def athena():
    b = state()["bucket"]
    ath = boto3.client("athena", region_name=REGION)
    out = {"OutputLocation": f"s3://{b}/athena/"}

    def q(sql):
        qid = ath.start_query_execution(QueryString=sql, ResultConfiguration=out)["QueryExecutionId"]
        st = wait(lambda: ath.get_query_execution(QueryExecutionId=qid)["QueryExecution"]["Status"]["State"],
                  {"SUCCEEDED", "FAILED", "CANCELLED"}, every=2)
        if st != "SUCCEEDED":
            raise RuntimeError(ath.get_query_execution(QueryExecutionId=qid)["QueryExecution"]["Status"])
        rows = ath.get_query_results(QueryExecutionId=qid)["ResultSet"]["Rows"]
        return [[c.get("VarCharValue") for c in r["Data"]] for r in rows]

    q("CREATE DATABASE IF NOT EXISTS btcr")
    q((ROOT / "aws" / "athena_table.sql").read_text().replace("{bucket}", b))
    q("MSCK REPAIR TABLE btcr.sample")
    main = q("SELECT split_main, count(*) FROM btcr.sample GROUP BY split_main ORDER BY 1")
    desc = q("SELECT split_desc, count(*) FROM btcr.sample GROUP BY split_desc ORDER BY 1")
    print(json.dumps(save(athena_counts={"split_main": dict(main[1:]), "split_desc": dict(desc[1:])}), indent=1))


def train():
    s = state()
    b = s["bucket"]
    sm = boto3.client("sagemaker", region_name=REGION)
    plan = (ROOT / "logs" / "plan_hash.txt").read_text().split()[0]
    name = time.strftime("btcr-main-window-%Y%m%d-%H%M%S")
    hp = {"sagemaker_program": "train_entry.py", "sagemaker_submit_directory": f"s3://{b}/code/sourcedir.tar.gz",
          "sagemaker_region": REGION, "plan-sha256": plan, "seeds": 5}
    sm.create_training_job(
        TrainingJobName=name, RoleArn=s["sagemaker_role"], Tags=TAGS,
        AlgorithmSpecification={"TrainingImage": SKLEARN_IMAGE, "TrainingInputMode": "File"},
        HyperParameters={k: json.dumps(v) for k, v in hp.items()},
        InputDataConfig=[{"ChannelName": "sample", "DataSource": {"S3DataSource": {
            "S3DataType": "S3Prefix", "S3Uri": f"s3://{b}/sample/", "S3DataDistributionType": "FullyReplicated"}}}],
        OutputDataConfig={"S3OutputPath": f"s3://{b}/sagemaker/"},
        ResourceConfig={"InstanceType": "ml.m5.2xlarge", "InstanceCount": 1, "VolumeSizeInGB": 30},
        StoppingCondition={"MaxRuntimeInSeconds": 3 * 3600})
    save(training_job=name)
    status = wait(lambda: sm.describe_training_job(TrainingJobName=name)["TrainingJobStatus"],
                  {"Completed", "Failed", "Stopped"}, every=60)
    desc = sm.describe_training_job(TrainingJobName=name)
    save(training_status=status, training_billable_seconds=desc.get("BillableTimeInSeconds"),
         training_failure=desc.get("FailureReason"))
    if status == "Completed":
        obj = boto3.client("s3", region_name=REGION).get_object(
            Bucket=b, Key=f"sagemaker/{name}/output/model.tar.gz")["Body"].read()
        with tarfile.open(fileobj=io.BytesIO(obj)) as t:
            metrics = json.load(t.extractfile("metrics.json"))
        save(training_metrics=metrics)
        print(json.dumps(metrics, indent=1))


def parity():
    import pandas as pd
    s = state()
    local = pd.read_parquet(ROOT / "data" / "sample.parquet", columns=["split_main", "split_desc"])
    res = json.loads((ROOT / "reports" / "main" / "results.json").read_text())
    m = s["training_metrics"]
    rows = {}
    for col in ["split_main", "split_desc"]:
        lc = {k: int(v) for k, v in local[col].value_counts().items()}
        for k in sorted(set(lc) | set(s["athena_counts"][col]) | set(m["counts"][col])):
            rows[f"{col}={k}"] = {"local": lc.get(k), "athena": int(s["athena_counts"][col].get(k, 0)),
                                  "sagemaker": m["counts"][col].get(k)}
    auc = {k: {"local": res["auc_test"][k]["estimate"], "aws": m["auc_test_mean_of_seeds"][k]}
           for k in ["B+G", "B+G+J"]}
    out = {"row_counts": rows, "row_counts_agree": all(len({v["local"], v["athena"], v["sagemaker"]}) == 1
                                                       for v in rows.values()),
           "auc_test": auc, "auc_agree_to_3_decimals": all(round(v["local"], 3) == round(v["aws"], 3)
                                                          for v in auc.values()),
           "emr_seconds": s.get("emr_seconds"), "training_billable_seconds": s.get("training_billable_seconds")}
    (ROOT / "reports" / "aws" / "parity.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=1))


def teardown():
    s = state()
    if s.get("emr_application"):
        emr = boto3.client("emr-serverless", region_name=REGION)
        emr.stop_application(applicationId=s["emr_application"])
        wait(lambda: emr.get_application(applicationId=s["emr_application"])["application"]["state"],
             {"STOPPED", "CREATED"}, every=10)
        emr.delete_application(applicationId=s["emr_application"])
        save(emr_application=None)
    print("EMR Serverless application deleted; bucket", s.get("bucket"), "kept")


if __name__ == "__main__":
    {"setup": setup, "upload": upload, "spark": spark, "athena": athena, "train": train, "parity": parity,
     "teardown": teardown}[sys.argv[1]]()
