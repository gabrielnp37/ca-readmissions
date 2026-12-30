# California hospital readmissions

Do some kinds of California hospitals have more readmissions than expected? This project analyzes public CMS data in Databricks.

## Main findings

- After accounting for condition and county, **for-profit hospitals had excess readmission ratios 0.034 higher** than private non-profit hospitals (95% CI 0.018 to 0.050).
- **The variables explain very little.** The best cross-validated R² was 0.026, so they cannot predict or rank individual hospitals.
- **Adding county overfits:** it raises in-sample fit but lowers cross-validated fit.
- **Clustering found no distinct hospital types**, only a continuum from lower to higher ratios.

These are exploratory associations, not causes. The hypothesis was formed from the same data used to test it.

![Ratio by condition](report/boxplot.png)

## Data

Two CMS files, not included here. Downloaded December 29, 2026.

| Save as | Source |
|---|---|
| `readmissions.csv` | [Hospital Readmissions Reduction Program](https://data.cms.gov/provider-data/dataset/9n3s-kdb3) (discharges July 2021 to June 2024) |
| `hospitals.csv` | [Hospital General Information](https://data.cms.gov/provider-data/dataset/xubh-q36u) |

CMS updates these files, so a newer download may give different numbers.

## How to run

1. In Databricks, import the five `.py` files as notebooks.
2. Run `01_load_and_clean` as far as the cell that creates the volume, upload both CSV files to `/Volumes/workspace/readmissions/raw`, then run the rest.
3. Run notebooks `02` to `05` in order. If a package is missing, run `%pip install <name>`, then `dbutils.library.restartPython()`.

| Notebook | What it does |
|---|---|
| `01_load_and_clean` | Load, filter to California, join |
| `02_eda` | Missing data, distributions, group comparisons |
| `03_regression` | OLS with standard errors clustered by hospital |
| `04_clustering` | k-means on heart failure, pneumonia and COPD ratios |
| `05_model_selection` | Cross-validation by hospital, lasso, elastic net |

The full write-up is in [`report/`](report/) (LaTeX source).

## Tools

Databricks, Python, pandas, statsmodels, scikit-learn, LaTeX. Built with help from an AI assistant (Claude).
