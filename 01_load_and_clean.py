# Databricks notebook source
# MAGIC %md
# MAGIC # California hospital readmissions: load and clean
# MAGIC Source: CMS Hospital Readmissions Reduction Program and Hospital General Information.

# COMMAND ----------

import re
from pyspark.sql import functions as F

spark.sql("CREATE SCHEMA IF NOT EXISTS workspace.readmissions")
spark.sql("CREATE VOLUME IF NOT EXISTS workspace.readmissions.raw")
RAW = "/Volumes/workspace/readmissions/raw"

# Upload readmissions.csv and hospitals.csv to this volume, then run the next cells.

# COMMAND ----------

def load(name):
    df = spark.read.csv(f"{RAW}/{name}", header=True, multiLine=True, escape='"')
    return df.toDF(*[re.sub(r"[^a-z0-9]+", "_", c.lower()).strip("_") for c in df.columns])

readmissions = load("readmissions.csv")
hospitals = load("hospitals.csv")
print(readmissions.columns)
print(hospitals.columns)

# COMMAND ----------

# Text such as "N/A" or "Too Few to Report" becomes null
clean = readmissions.filter(F.col("state") == "CA")
for c in ["number_of_discharges", "excess_readmission_ratio", "predicted_readmission_rate",
          "expected_readmission_rate", "number_of_readmissions"]:
    clean = clean.withColumn(c, F.expr(f"try_cast({c} AS double)"))

info = hospitals.select(
    "facility_id", "county_parish", "hospital_type", "hospital_ownership",
    F.expr("try_cast(hospital_overall_rating AS int)").alias("overall_rating"),
)

joined = clean.join(info, "facility_id", "left")
joined.write.mode("overwrite").saveAsTable("workspace.readmissions.ca_readmissions")

# COMMAND ----------

# Data quality check
display(spark.sql("""
    SELECT measure_name,
           COUNT(*) AS hospitals,
           COUNT(excess_readmission_ratio) AS with_ratio,
           SUM(CASE WHEN hospital_ownership IS NULL THEN 1 ELSE 0 END) AS unmatched
    FROM workspace.readmissions.ca_readmissions
    GROUP BY measure_name
    ORDER BY measure_name
"""))

# COMMAND ----------

# First question: where are readmissions higher than expected? (ratio above 1)
display(spark.sql("""
    SELECT measure_name,
           COUNT(excess_readmission_ratio) AS hospitals,
           ROUND(AVG(excess_readmission_ratio), 4) AS avg_ratio,
           ROUND(100 * AVG(CASE WHEN excess_readmission_ratio > 1 THEN 1.0
                                WHEN excess_readmission_ratio IS NOT NULL THEN 0.0 END), 1) AS pct_above_expected
    FROM workspace.readmissions.ca_readmissions
    GROUP BY measure_name
    ORDER BY pct_above_expected DESC
"""))
