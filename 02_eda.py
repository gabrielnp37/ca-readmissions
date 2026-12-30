# Databricks notebook source
# MAGIC %md
# MAGIC # Exploratory analysis
# MAGIC Run 01_load_and_clean first.

# COMMAND ----------

import pandas as pd
import matplotlib.pyplot as plt

df = spark.table("workspace.readmissions.ca_readmissions").toPandas()
df["condition"] = df["measure_name"].str.replace("READM-30-", "").str.replace("-HRRP", "")
print(df.shape)

# COMMAND ----------

# 1. Missing data by condition
missing = df.groupby("condition").agg(
    rows=("facility_id", "size"),
    no_ratio=("excess_readmission_ratio", lambda s: s.isna().sum()),
    no_discharges=("number_of_discharges", lambda s: s.isna().sum()),
)
print(missing)
print(df[df["excess_readmission_ratio"].isna()]["footnote"].value_counts(dropna=False))

# COMMAND ----------

# 2. Spread of the ratio
data = df.dropna(subset=["excess_readmission_ratio"])
print(data.groupby("condition")["excess_readmission_ratio"].describe().round(3))
data.boxplot(column="excess_readmission_ratio", by="condition", figsize=(10, 5))
plt.axhline(1, color="red", linestyle="--")
plt.suptitle("")
plt.title("Excess readmission ratio by condition")
plt.show()

# COMMAND ----------

# 3. Do extreme ratios come from small hospitals?
plt.figure(figsize=(8, 5))
plt.scatter(data["number_of_discharges"], data["excess_readmission_ratio"], s=10, alpha=0.4)
plt.axhline(1, color="red", linestyle="--")
plt.xlabel("Discharges")
plt.ylabel("Excess readmission ratio")
plt.show()

# COMMAND ----------

# 4. Group comparisons, one row per hospital (average across its conditions)
hosp = data.groupby("facility_id").agg(
    ratio=("excess_readmission_ratio", "mean"),
    conditions=("condition", "size"),
    above=("excess_readmission_ratio", lambda s: (s > 1).sum()),
    ownership=("hospital_ownership", "first"),
    rating=("overall_rating", "first"),
    county=("county_parish", "first"),
)

def compare(col, min_n=1):
    t = hosp.groupby(col)["ratio"].agg(["size", "mean", "median"])
    return t[t["size"] >= min_n].sort_values("mean", ascending=False).round(3)

print(compare("ownership"))
print(compare("rating"))
print(compare("county", min_n=8))

# COMMAND ----------

# 5. Hospitals above expected on several conditions
priority = hosp[(hosp["conditions"] >= 4) & (hosp["above"] >= 4)]
names = data[["facility_id", "facility_name"]].drop_duplicates().set_index("facility_id")
print(len(priority), "hospitals above expected on 4 or more conditions")
print(priority.join(names).sort_values("ratio", ascending=False)
      [["facility_name", "county", "conditions", "above", "ratio"]].head(15).round(3).to_string(index=False))

# COMMAND ----------

# 6. Histogram of ratios and extreme values
data["excess_readmission_ratio"].astype(float).hist(bins=40)
plt.xlabel("Excess readmission ratio")
plt.show()
extreme = data[(data["excess_readmission_ratio"] > 1.3) | (data["excess_readmission_ratio"] < 0.75)]
print(len(extreme), "extreme values")
print(extreme[["facility_name", "condition", "excess_readmission_ratio"]]
      .sort_values("excess_readmission_ratio", ascending=False).to_string(index=False))
