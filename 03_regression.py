# Databricks notebook source
# MAGIC %md
# MAGIC # Regression
# MAGIC Hypothesis: for-profit hospitals have higher excess readmission ratios than private non-profits,
# MAGIC after accounting for condition and county. Run 01_load_and_clean first.

# COMMAND ----------

import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.formula.api as smf

df = spark.table("workspace.readmissions.ca_readmissions").toPandas()
df = df.dropna(subset=["excess_readmission_ratio", "hospital_ownership", "county_parish"]).copy()

def group(o):
    if o == "Proprietary": return "For-profit"
    if o == "Voluntary non-profit - Private": return "Private non-profit"
    if o.startswith("Voluntary"): return "Other non-profit"
    if o.startswith("Government"): return "Government"
    return "Physician"

df["owner"] = df["hospital_ownership"].apply(group)
print(df.groupby("owner")["facility_id"].nunique())

# COMMAND ----------

# Each hospital appears several times, so standard errors are clustered by hospital
formula = ('excess_readmission_ratio ~ C(owner, Treatment("Private non-profit"))'
           ' + C(measure_name) + C(county_parish)')

def fit(data):
    return smf.ols(formula, data=data).fit(cov_type="cluster", cov_kwds={"groups": data["facility_id"]})

def report(name, m):
    ci = m.conf_int()
    rows = [i for i in m.params.index if "owner" in i]
    out = pd.DataFrame({"estimate": m.params[rows], "low": ci.loc[rows, 0],
                        "high": ci.loc[rows, 1], "p_value": m.pvalues[rows]})
    out.index = [i.split("[T.")[1].rstrip("]") for i in rows]
    print(f"\n{name}: rows={int(m.nobs)}, R-squared={m.rsquared:.3f}")
    print(out.round(4))

main = fit(df)
report("All conditions", main)
report("Without hip/knee", fit(df[~df["measure_name"].str.contains("HIP")]))

# COMMAND ----------

# Residual check
plt.scatter(main.fittedvalues, main.resid, s=10, alpha=0.4)
plt.axhline(0, color="red", linestyle="--")
plt.xlabel("Fitted ratio")
plt.ylabel("Residual")
plt.show()
main.resid.hist(bins=40)
plt.xlabel("Residual")
plt.show()
