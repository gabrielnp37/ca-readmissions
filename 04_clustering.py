# Databricks notebook source
# MAGIC %md
# MAGIC # Clustering
# MAGIC k-means groups hospitals with similar heart failure, pneumonia and COPD ratios.
# MAGIC These three have the most complete data. Run 01_load_and_clean first.

# COMMAND ----------

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

df = spark.table("workspace.readmissions.ca_readmissions").toPandas()
df["condition"] = df["measure_name"].str.extract(r"READM-30-(.*)-HRRP")[0]

# One row per hospital, one column per condition; keep hospitals with all three
wide = df.pivot(index="facility_id", columns="condition", values="excess_readmission_ratio")
wide = wide[["HF", "PN", "COPD"]].astype(float).dropna()
print("Hospitals used:", len(wide))

# COMMAND ----------

# Choose k. All columns are ratios on the same scale, so no rescaling is needed
ks = range(2, 8)
inertia, silhouette = [], []
for k in ks:
    m = KMeans(n_clusters=k, n_init=25, random_state=1).fit(wide)
    inertia.append(m.inertia_)
    silhouette.append(silhouette_score(wide, m.labels_))

fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
ax[0].plot(ks, inertia, marker="o")
ax[0].set(xlabel="k", ylabel="Within-cluster sum of squares")
ax[1].plot(ks, silhouette, marker="o")
ax[1].set(xlabel="k", ylabel="Silhouette score")
fig.tight_layout()
plt.show()
print(pd.DataFrame({"k": list(ks), "silhouette": silhouette}).round(3))

# COMMAND ----------

model = KMeans(n_clusters=2, n_init=25, random_state=1).fit(wide)
# Name the groups by their average ratio, so the labels do not depend on k-means numbering
order = pd.Series(model.cluster_centers_.mean(axis=1)).sort_values().index
names = {order[0]: "Lower readmissions", order[1]: "Higher readmissions"}
wide["cluster"] = [names[i] for i in model.labels_]

print(wide.groupby("cluster")[["HF", "PN", "COPD"]].mean().round(3))
print(wide["cluster"].value_counts())

# COMMAND ----------

# Compare with ownership
owner = df.drop_duplicates("facility_id").set_index("facility_id")["hospital_ownership"]
wide["ownership"] = owner.reindex(wide.index)
wide["owner"] = wide["ownership"].map({"Proprietary": "For-profit",
                                       "Voluntary non-profit - Private": "Private non-profit"}).fillna("Other")
wide.loc[wide["ownership"].isna(), "owner"] = None
table = pd.crosstab(wide["owner"], wide["cluster"])
table["higher_share_%"] = (100 * table["Higher readmissions"] / table.sum(axis=1)).round(1)
print(table)

# COMMAND ----------

for name, g in wide.groupby("cluster"):
    plt.scatter(g["HF"], g["PN"], s=14, alpha=0.6, label=name)
plt.xlabel("Heart failure ratio")
plt.ylabel("Pneumonia ratio")
plt.legend()
plt.show()
