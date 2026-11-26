# Spark image used by the master and all workers.
# Base: Docker Official Image "spark" (Spark 3.5.8, Java 17, Python 3).
# Workers need the Python libraries used inside pandas_udf (cleaning + detector scoring).
FROM spark:3.5.8-java17-python3

USER root
COPY requirements-spark.txt /tmp/requirements-spark.txt
RUN pip install --no-cache-dir -r /tmp/requirements-spark.txt
USER spark
