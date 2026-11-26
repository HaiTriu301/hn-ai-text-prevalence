"""
src/spark_utils.py
==================
Create a SparkSession that can read/write S3 (s3a://) from EC2.

Credentials come from the EC2 instance IAM role (recommended) — no keys in code.
Spark 3.5.x is built with Hadoop 3.3.4, so hadoop-aws 3.3.4 is used.
"""

from pyspark.sql import SparkSession

HADOOP_AWS = "org.apache.hadoop:hadoop-aws:3.3.4"


def get_spark(app_name: str, master: str = None, use_s3: bool = True, extra_conf: dict = None) -> SparkSession:
    """Build (or reuse) a SparkSession.

    master    : e.g. "spark://<master-host>:7077"; None = use spark-submit / local default
    use_s3    : add the hadoop-aws package and S3A settings
    extra_conf: any other Spark settings, e.g. {"spark.executor.memory": "6g"}
    """
    builder = SparkSession.builder.appName(app_name)
    if master:
        builder = builder.master(master)
    if use_s3:
        builder = (builder
                   .config("spark.jars.packages", HADOOP_AWS)
                   .config("spark.jars.ivy", "/tmp/.ivy2")          # writable cache inside containers
                   .config("spark.hadoop.fs.s3a.impl", "org.apache.hadoop.fs.s3a.S3AFileSystem")
                   .config("spark.hadoop.fs.s3a.aws.credentials.provider",
                           "com.amazonaws.auth.DefaultAWSCredentialsProviderChain"))
    for k, v in (extra_conf or {}).items():
        builder = builder.config(k, v)
    return builder.getOrCreate()
