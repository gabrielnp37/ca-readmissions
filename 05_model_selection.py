# Databricks notebook source
# MAGIC %md
# MAGIC # Model selection
# MAGIC Cross-validation compares regression models, then lasso and elastic net select variables.
# MAGIC Folds are split by hospital, so one hospital is never in both training and test data.
# MAGIC Run 01_load_and_clean first. Hospital type is not used: every hospital here is acute care.

# COMMAND ----------

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, Lasso, ElasticNet
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

df = spark.table("workspace.readmissions.ca_readmissions").toPandas()
df = df.dropna(subset=["excess_readmission_ratio", "hospital_ownership", "county_parish"])
df = df.sort_values(["facility_id", "measure_name"]).reset_index(drop=True)

def group(o):
    if o == "Proprietary": return "For-profit"
    if o == "Voluntary non-profit - Private": return "Private non-profit"
    if o.startswith("Voluntary"): return "Other non-profit"
    if o.startswith("Government"): return "Government"
    return "Physician"

df["owner"] = df["hospital_ownership"].apply(group)
# Rare categories cannot be estimated once a hospital is held out, so merge them
df["owner"] = df["owner"].replace({"Physician": "Other", "Other non-profit": "Other"})  # physician: only 2 hospitals
size = df.groupby("county_parish")["facility_id"].transform("nunique")
df["county_group"] = df["county_parish"].where(size >= 5, "Small counties")
df["condition"] = df["measure_name"].str.extract(r"READM-30-(.*)-HRRP")[0]
y = df["excess_readmission_ratio"].astype(float).to_numpy()

# 0/1 columns, leaving out one reference level for each variable
cond = pd.get_dummies(df["condition"], prefix="cond", dtype=float).drop(columns="cond_PN")
own = pd.get_dummies(df["owner"], prefix="own", dtype=float).drop(columns="own_Private non-profit")
county = pd.get_dummies(df["county_group"], prefix="county", dtype=float).drop(columns="county_LOS ANGELES")
inter = pd.DataFrame({f"{o}:{c}": own[o] * cond[c] for o in own for c in cond})
print(len(df), "rows,", df["facility_id"].nunique(), "hospitals")

# COMMAND ----------

def folds(ids, k, seed):
    """Random folds that keep each hospital together."""
    u = np.random.default_rng(seed).permutation(np.unique(ids))
    fold = pd.Series(np.arange(len(u)) % k, index=u)
    f = fold.loc[ids].to_numpy()
    return [(np.where(f != i)[0], np.where(f == i)[0]) for i in range(k)]

def predict(model, X, train, test):
    return model.fit(X.iloc[train], y[train]).predict(X.iloc[test])

def r2(pred):
    return 1 - np.sum((y - pred) ** 2) / np.sum((y - y.mean()) ** 2)

ids = df["facility_id"].to_numpy()
models = {
    "1. condition": cond,
    "2. + ownership": pd.concat([cond, own], axis=1),
    "3. + county": pd.concat([cond, own, county], axis=1),
    "4. + ownership x condition": pd.concat([cond, own, county, inter], axis=1),
}
seeds = range(5)  # repeat 10-fold CV with different splits
rows = []
for name, X in models.items():
    scores, rmses = [], []
    for s in seeds:
        pred = np.empty(len(y))
        for train, test in folds(ids, 10, s):
            pred[test] = predict(LinearRegression(), X, train, test)
        scores.append(r2(pred))
        rmses.append(np.sqrt(np.mean((y - pred) ** 2)))
    in_sample = LinearRegression().fit(X, y).score(X, y)
    rows.append([name, X.shape[1], in_sample, np.mean(scores), np.min(scores), np.max(scores), np.mean(rmses)])
cv_table = pd.DataFrame(rows, columns=["model", "variables", "in_sample_R2", "cv_R2", "cv_low", "cv_high", "cv_RMSE"])
print(cv_table.round(4).to_string(index=False))

# COMMAND ----------

# Lasso and elastic net. Inner CV picks the penalty, outer CV scores the whole procedure
full = models["4. + ownership x condition"]
alphas = np.logspace(-4, -1, 25)

def build(alpha, l1):
    penalty = Lasso(alpha=alpha, max_iter=50000) if l1 == 1 else ElasticNet(alpha=alpha, l1_ratio=l1, max_iter=50000)
    return make_pipeline(StandardScaler(), penalty)

def best_setting(rows_, l1_values, seed):
    """Lowest cross-validated squared error within the given rows."""
    inner = folds(ids[rows_], 10, seed)
    errors = {}
    for l1 in l1_values:
        for a in alphas:
            sse = 0.0
            for tr, te in inner:
                pred = predict(build(a, l1), full, rows_[tr], rows_[te])
                sse += np.sum((y[rows_[te]] - pred) ** 2)
            errors[(a, l1)] = sse
    return min(errors, key=errors.get)

methods = {"Lasso": [1], "Elastic net": [0.1, 0.5, 0.9]}
everything = np.arange(len(y))
for name, l1_values in methods.items():
    pred = np.empty(len(y))
    for train, test in folds(ids, 10, 0):
        a, l1 = best_setting(train, l1_values, 1)
        pred[test] = predict(build(a, l1), full, train, test)

    a, l1 = best_setting(everything, l1_values, 1)
    model = build(a, l1).fit(full, y)
    # Convert back from standardized units to ratio units
    coef = pd.Series(model[-1].coef_ / model[0].scale_, index=full.columns)
    kept = coef[coef.abs() > 1e-10]
    print(f"\n{name}: cv_R2={r2(pred):.4f}, alpha={a:.5f}, l1_ratio={l1}, kept {len(kept)} of {full.shape[1]}")
    print("Ownership terms kept:")
    print(kept[[i for i in kept.index if i.startswith("own")]].round(4).to_string())
    print("Largest other terms:")
    other = kept[[i for i in kept.index if not i.startswith("own")]]
    print(other.reindex(other.abs().sort_values(ascending=False).index).head(8).round(4).to_string())
