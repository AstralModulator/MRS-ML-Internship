# Week 2 — Task 03: Data Cleaning (Missing Values, Duplicates & Outliers)

## What I Did

* Audited the raw Seaborn **Titanic** dataset (`891 rows × 15 columns`) in `W02-T01_Cleaning.ipynb` and built a missing-values table (count and percentage) with a horizontal bar chart.
* Applied and justified column-level missing-value decisions:
  * **`deck` (688 missing, 77.22%):** Dropped — too sparse to impute reliably without injecting synthetic noise.
  * **`age` (177 missing, 19.87%):** Filled with the **median (`28.0`)** — preserves a key survival feature while staying robust to right-skewness.
  * **`embarked` (2 missing, 0.22%):** Filled with the **mode (`'S'`)** — preserves both rows using the dominant embarkation port.
  * **`embark_town` (2 missing, 0.22%):** Dropped — exact 1-to-1 text duplicate of `embarked`.
* Detected and removed **116 duplicate rows** (`107` exact duplicates in the raw data plus `9` rows that became identical after dropping `deck`/`embark_town` and imputing `age`), reducing the dataset from `891` to `775` unique rows.
* Analyzed outliers in `fare` and `age` using side-by-side **box plots** and the **1.5 × IQR rule**, and chose to **keep** them because all flagged values represent legitimate passengers (First-Class fares up to `512.33`; ages from `0.42` to `80.0` years) rather than data-entry errors.
* Encoded **`sex`** as binary (`male: 0`, `female: 1`) and one-hot encoded **`embarked`** (`embarked_Q`, `embarked_S` with `C` as baseline via `drop_first=True`), and dropped redundant/leakage columns (`alive`, `class`, `who`, `adult_male`, `alone`).
* Exported the cleaned, 100% numeric dataset to `titanic_clean.csv` and compared `df.info()` before vs. after.
* **Pro Challenge:** Built a reusable, leakage-free `clean_titanic(df, fit_stats=None, drop_dupes=True)` pipeline and validated it on Kaggle's `train.csv` (`891 × 12` → `775 × 9`, `0` nulls) and `test.csv` (`418 × 11` → `418 × 8`, `0` nulls) with verified feature alignment.

## Before vs. After Summary

| Metric | Before (Raw Titanic) | After (`titanic_clean.csv`) |
| ----- | ----- | ----- |
| **Rows** | 891 | 775 |
| **Columns** | 15 | 9 |
| **Total Missing Values** | 869 | 0 |
| **Duplicate Rows** | 107 (116 after Step 2) | 0 |
| **Non-Numeric Columns** | 9 | 0 |
| **Outliers (IQR Rule)** | Unverified | Kept (102 `fare`, 27 `age` — all valid) |
| **Model-Ready** | No | Yes (100% numeric, zero leakage) |

## Outlier Audit (IQR Rule)

| Feature | Q1 | Median | Q3 | IQR | Upper Fence | Min – Max | Outliers | Decision |
| ----- | ----- | ----- | ----- | ----- | ----- | ----- | ----- | ----- |
| **`fare`** | 8.05 | 15.90 | 34.20 | 26.15 | 73.42 | 0.00 – 512.33 | 102 (13.16%) | **Keep** (valid First-Class tickets) |
| **`age`** | 21.00 | 28.00 | 36.00 | 15.00 | 58.50 | 0.42 – 80.00 | 27 (3.48%) | **Keep** (valid passenger ages) |

## Files in This Folder

* `W02-T01_Cleaning.ipynb` — Executed Jupyter Notebook with all tables, charts, `df.info()` outputs, Markdown explanations, and the Pro Challenge.
* `titanic_clean.csv` — Cleaned, model-ready Titanic dataset (`775 rows × 9 numeric columns`).
* `README.md` — Summary of cleaning decisions and before/after comparison table.
