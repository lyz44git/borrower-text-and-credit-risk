"""The analysis sample of src/btcr/sample.py rebuilt in PySpark (Spark 3.5 or later), run as a SageMaker Processing
job by aws/pipeline.py and on a laptop by aws/check_spark_local.py. Same filters, features, text cleaning and splits;
writes Parquet partitioned by issue year.

    spark-submit spark_build_sample.py s3://<bucket>/raw/accepted_2007_to_2018Q4.csv.gz s3://<bucket>/sample/
"""
import sys

from pyspark.sql import SparkSession
from pyspark.sql import functions as F

BAD = ["Charged Off", "Default", "Does not meet the credit policy. Status:Charged Off"]
GOOD = ["Fully Paid", "Does not meet the credit policy. Status:Fully Paid"]
STAMP = r"(?i)Borrower added on \d{2}/\d{2}/\d{2}\s*>"
M_STAR = "2014-03"
MAIN = {"fit": ("2007-06", "2012-12"), "valid": ("2013-01", "2013-12"), "test": ("2014-01", "2015-12")}
NUMERIC = ["loan_amnt", "annual_inc", "dti", "fico_range_low", "fico_range_high", "open_acc", "total_acc", "revol_bal",
           "inq_last_6mths", "delinq_2yrs", "pub_rec", "mths_since_last_delinq"]
# strings that pandas.read_csv reads as missing by default (the local build uses its defaults)
NA_STRINGS = ["", "#N/A", "#N/A N/A", "#NA", "-1.#IND", "-1.#QNAN", "-NaN", "-nan", "1.#IND", "1.#QNAN", "<NA>", "N/A",
              "NA", "NULL", "NaN", "None", "n/a", "nan", "null"]
READ = ["id", "issue_d", "term", "application_type", "loan_status", "loan_amnt", "annual_inc", "verification_status",
        "dti", "emp_length", "home_ownership", "purpose", "addr_state", "fico_range_low", "fico_range_high",
        "earliest_cr_line", "open_acc", "total_acc", "revol_bal", "revol_util", "inq_last_6mths", "delinq_2yrs",
        "pub_rec", "mths_since_last_delinq", "sub_grade", "emp_title", "desc"]
CATEGORICAL = ["verification_status", "emp_length", "home_ownership", "purpose", "addr_state"]
KEEP = ["id", "month", "year", "default", "loan_amnt", "log_annual_inc", "verification_status", "dti", "emp_length",
        "home_ownership", "purpose", "addr_state", "fico", "credit_history_months", "open_acc", "total_acc",
        "revol_bal", "revol_util", "inq_last_6mths", "delinq_2yrs", "pub_rec", "mths_since_last_delinq", "sub_grade",
        "job_title", "description", "added_on_stamps", "has_description", "log_words", "split_main", "split_desc"]


def squash(col):
    """Collapse runs of white space to one space and trim, as " ".join(text.split()) does."""
    return F.trim(F.regexp_replace(col, r"(?U)\s+", " "))


def main(src, dst):
    spark = SparkSession.builder.appName("btcr-sample").getOrCreate()
    spark.conf.set("spark.sql.legacy.timeParserPolicy", "LEGACY")
    spark.conf.set("spark.sql.ansi.enabled", "false")          # unparseable numbers become null, as in pandas
    d = spark.read.option("header", True).option("multiLine", True).option("escape", '"').csv(src).select(*READ)
    for c in READ:
        d = d.withColumn(c, F.when(F.col(c).isin(NA_STRINGS), F.lit(None)).otherwise(F.col(c)))
    d = d.withColumn("issue", F.to_date(F.col("issue_d"), "MMM-yyyy"))
    d = d.filter((F.trim("term") == "36 months")
                 & (F.trim(F.coalesce("application_type", F.lit("Individual"))) == "Individual")
                 & F.col("issue").between(F.lit("2007-06-01"), F.lit("2015-12-01"))
                 & F.col("loan_status").isin(BAD + GOOD))
    for c in NUMERIC:
        d = d.withColumn(c, F.col(c).cast("double"))
    d = (d.withColumn("default", F.col("loan_status").isin(BAD).cast("tinyint"))
         .withColumn("month", F.date_format("issue", "yyyy-MM"))
         .withColumn("year", F.year("issue"))
         .withColumn("log_annual_inc", F.log1p("annual_inc"))
         .withColumn("fico", (F.col("fico_range_low") + F.col("fico_range_high")) / 2)
         .withColumn("ecl", F.to_date("earliest_cr_line", "MMM-yyyy"))
         .withColumn("credit_history_months",
                     ((F.year("issue") - F.year("ecl")) * 12 + (F.month("issue") - F.month("ecl"))).cast("double"))
         .withColumn("revol_util", F.regexp_replace(F.trim("revol_util"), "%$", "").cast("double")))
    for c in CATEGORICAL:
        d = d.withColumn(c, F.trim(F.coalesce(F.col(c), F.lit("missing"))))

    d = d.withColumn("job_title", F.coalesce(squash(F.regexp_replace(F.lower("emp_title"), "[^a-z0-9 ]+", " ")),
                                             F.lit("")))
    body = squash(F.regexp_replace(F.regexp_replace(F.col("desc"), STAMP, " "), "<[^>]+>", " "))
    d = (d.withColumn("description", F.coalesce(body, F.lit("")))
         .withColumn("added_on_stamps", F.when(F.col("desc").isNull(), 0)
                     .otherwise(F.size(F.regexp_extract_all(F.col("desc"), F.lit(STAMP), F.lit(0)))).cast("smallint"))
         .withColumn("has_description", (F.length("description") > 0).cast("tinyint"))
         .withColumn("log_words", F.log1p(F.when(F.col("description") == "", 0)
                                          .otherwise(F.size(F.split("description", " "))))))

    split_main = F.lit("none")
    for name, (a, b) in MAIN.items():
        split_main = F.when(F.col("month").between(a, b), name).otherwise(split_main)
    d = d.withColumn("split_main", split_main)
    months = sorted(r[0] for r in d.select("month").distinct().collect() if r[0] <= M_STAR)
    n = len(months)
    i60, i75 = int(round(0.60 * n)), int(round(0.75 * n))
    fit_end, valid_end = months[i60 - 1], months[i75 - 1]
    d = d.withColumn("split_desc", F.when(F.col("month") > M_STAR, "after")
                     .when(F.col("month") <= fit_end, "fit").when(F.col("month") <= valid_end, "valid")
                     .otherwise("test"))
    d.select(*KEEP).repartition("year").write.mode("overwrite").partitionBy("year").parquet(dst)
    spark.stop()


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
