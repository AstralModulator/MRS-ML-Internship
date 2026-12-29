# Week 3 — Task 05: Linear Regression (Predicting Numbers)

## What I Did

* Loaded scikit-learn's **California Housing** dataset (`20,640 rows × 8 features`, `0` missing values) in `W03-T01_LinearRegression.ipynb` and documented every feature and the target (`MedHouseVal`, in `$100,000s`, capped at `5.00001`).
* Performed quick EDA with a histogram of `MedHouseVal` (highlighting the right-skew and the `4.81%` ceiling at `$500k`) and a scatter plot of `MedInc` vs. `MedHouseVal`.
* Split the data **80/20** (`16,512` train / `4,128` test, `random_state=42`) and trained `LinearRegression`.
* Evaluated **MAE, RMSE, and $R^2$** on the test set and compared them against a **Mean Baseline** that always predicts the training set mean price.
* Inspected both raw (`lr.coef_`) and standardized coefficients to identify which features push house prices up (`MedInc`, `AveBedrms`, `HouseAge`) vs. down (`Latitude`, `Longitude`, `AveRooms`, `AveOccup`, `Population`).
* Plotted **Predicted vs. Actual** prices and residuals, diagnosing major error sources: the artificial `$500k` target cap, extreme feature outliers (`AveRooms`/`AveOccup`) causing negative or wildly high predictions, and non-linear coastal geography.
* **Pro Challenge:** Implemented 1-feature batch gradient descent (`MedInc` → `MedHouseVal`) from scratch in **pure NumPy** (`4,000` epochs, `lr = 0.03`), matching `scikit-learn`'s `w` (`0.419338`) and `b` (`0.444597`) to machine precision (`< 3e-15` difference).

## Model Metric Table (Test Set — 4,128 Block Groups)

| Model | MAE ($100k) | MAE (USD) | RMSE ($100k) | RMSE (USD) | R² |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Mean Baseline (Always Predict Mean)** | 0.9061 | $90,607 | 1.1449 | $114,486 | -0.0002 |
| **Linear Regression (8 Features)** | **0.5332** | **$53,320** | **0.7456** | **$74,558** | **0.5758** |

*Linear Regression cuts average error (MAE) by **41.15%** (`$37,287` closer per home), lowers RMSE by **34.88%**, and explains **57.58%** of house price variance vs. `0%` for the mean baseline.*

## Pro Challenge — Pure NumPy Gradient Descent vs. `scikit-learn` (1 Feature: `MedInc`)

| Method | Weight (`w`) | Bias (`b`) | Test R² |
| :--- | :---: | :---: | :---: |
| **Pure NumPy Gradient Descent** | 0.419338 | 0.444597 | 0.458859 |
| **scikit-learn `LinearRegression`** | 0.419338 | 0.444597 | 0.458859 |
| **Absolute Difference** | `5.55e-16` | `2.55e-15` | `0.00e+00` |

## Files in This Folder

* `W03-T01_LinearRegression.ipynb` — Executed Jupyter Notebook with EDA charts, metric & baseline comparison, raw + standardized coefficient plots, predicted vs. actual / residual plots, and the pure NumPy gradient descent Pro Challenge.
* `README.md` — Summary of results and metric comparison table.
