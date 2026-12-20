# Week 1 — Task 01: Setup Your ML Workspace

## What I Did
- Confirmed my ML workspace accounts and tooling across **Google Colab**, **Kaggle**, **GitHub**, and **VS Code**.
- Created this public GitHub repository (`MRS-ML-Internship`) with a structured folder layout (`W01-T01_Setup`) to store each internship task cleanly.
- Loaded the built-in Seaborn **Titanic** dataset in a Jupyter notebook (`W01-T01_Setup.ipynb`).
- Inspected the dataset using `df.shape`, `df.head()`, `df.info()`, and `df.describe()`, adding concise Markdown explanations beneath each output.
- Answered the required inspection questions directly in Markdown with exact figures verified from the dataset.

## Key Dataset Findings
- **Passengers:** 891 rows × 15 columns
- **Missing values:** `age` (177), `embarked` (2), `deck` (688), `embark_town` (2)
- **Average age:** 29.70 years (714 non-null entries)
- **Average fare:** 32.20

## 3 Things I Learned
1. **Fast dataset profiling matters:** Running `shape`, `head()`, `info()`, and `describe()` together immediately highlights data size, mixed data types, missing values, and potential outliers before any modeling begins.
2. **Mean vs. median reveals skewness:** On the Titanic dataset, the mean fare (32.20) is more than double the median fare (14.45), showing how high-value outliers pull the average upward.
3. **Not all missing data is equal:** While `embarked` and `embark_town` are each missing only 2 rows (easy to impute or inspect), `deck` is missing 688 out of 891 rows (~77%), which typically calls for careful handling or dropping during feature engineering.
