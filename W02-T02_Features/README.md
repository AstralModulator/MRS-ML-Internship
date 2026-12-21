# Week 2 — Task 04: Feature Engineering and Your First Baseline Model

## What I Did

* Loaded `titanic_clean.csv` (`775 rows × 9 numeric columns`, `0` missing values) from Task 03 inside `W02-T02_Features.ipynb`.
* Engineered **4 new domain-driven features** from the cleaned dataset:
  1. **`family_size = sibsp + parch + 1`** — Total family members traveling together (including the passenger), capturing group evacuation dynamics.
  2. **`is_alone = (family_size == 1).astype(int)`** — Binary flag for solo travelers, who survived at lower rates than small families.
  3. **`fare_per_person = fare / family_size`** — Per-capita ticket fare, correcting for multi-passenger group tickets that inflate raw `fare`.
  4. **`age_group` (`0–4` ordinal bins: Child `<12`, Teen `12–17`, Young Adult `18–35`, Adult `36–55`, Senior `56+`)** — Captures non-linear life-stage priority ("women and children first") that raw linear `age` misses.
* Split the data **80/20** (`620` train / `155` test) using `random_state=42`.
* Scaled all numeric features using **`StandardScaler` fit on the training split only** (`X_train`) before transforming `X_test`, preventing data leakage.
* Trained a baseline **`LogisticRegression`** model with the 4 engineered features, then re-trained the exact same model **without** the new features for a direct comparison.
* **Pro Challenge:** Extracted passenger **`Title`** (`Mr`, `Mrs`, `Miss`, `Master`, `Rare`) from the `Name` column on Kaggle's `train.csv` and `test.csv`, verified a further accuracy gain, and generated `kaggle_titanic_submission.csv` (`418` predictions).
* **Dataset Hunt (Bonus):** Added `datasets.md` with 2 free, open-license tabular datasets (UCI Adult and Palmer Penguins) with verified source and license links.

## Model Comparison — With vs. Without New Features

| Model Variant | Features | Test Accuracy | Test F1 Score | 5-Fold CV Accuracy |
| :--- | :---: | :---: | :---: | :---: |
| **Without New Features (Base 8)** | 8 | 76.77% (0.7677) | 0.7000 | 75.87% (0.7587) |
| **With New Features (Base + 4 Engineered)** | 12 | **80.65% (0.8065)** | **0.7581** | **77.03% (0.7703)** |
| **Improvement (Delta)** | +4 | **+3.87 pp** | **+0.0581** | **+1.16 pp** |

**Did the new features help?** Yes — adding `family_size`, `is_alone`, `fare_per_person`, and `age_group` increased holdout test accuracy by **+3.87 percentage points** (`76.77%` → `80.65%`), boosted F1 score by **+0.0581**, and improved 5-fold cross-validation accuracy by **+1.16 percentage points**.

## Pro Challenge — Kaggle `Title` Feature Impact

| Kaggle Variant (`train.csv`, 891 rows) | 80/20 Test Accuracy | 5-Fold CV Accuracy |
| :--- | :---: | :---: |
| **Engineered Features (No `Title`)** | 80.45% (0.8045) | 79.13% (0.7913) |
| **Engineered Features + `Title`** | **81.56% (0.8156)** | **82.38% (0.8238)** |

## Files in This Folder

* `W02-T02_Features.ipynb` — Executed Jupyter Notebook with engineered features, charts, confusion matrix, standardized coefficients, comparison table, and Kaggle `Title` Pro Challenge.
* `README.md` — Summary of feature engineering decisions and before/after model score table.
* `datasets.md` — Optional Dataset Hunt bonus with 2 open-license tabular datasets.
