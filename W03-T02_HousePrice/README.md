# PROJECT 1: House Price Predictor (California Housing — Linear vs. Ridge vs. Lasso)

## Problem
Homebuyers, real estate agents, property portals, and mortgage underwriters need fast, transparent neighborhood-level home price estimates before listing, bidding, or approving loans. Manual appraisals are slow and expensive; this project builds an explainable, regularized linear regression pipeline that estimates median house values from public census and geographic features while identifying which factors matter most.

## Data
* **Primary Dataset:** scikit-learn **California Housing** (`20,640` block groups × `8` numeric features, `0` missing values).
* **Target:** `MedHouseVal` — median house value in `$100,000` units (`1.0` = `$100,000`, censored at `$500,001`).
* **Pro Challenge Dataset:** Public Zameen.com **Pakistan House Price** dataset (`99,499` listings; filtered to clean `For Sale` listings with target in Crores PKR).
* **Dataset Hunt Bonus:** See [`datasets.md`](./datasets.md) for 2 additional open-license regression datasets (UCI Real Estate Valuation & UCI Auto MPG).

## Method
1. **EDA (4 Charts):** Audited target skewness and the `$500k` cap, mapped prices geographically across California (`california_housing_map.png`), inspected feature correlations, and plotted `MedInc` vs. `MedHouseVal`.
2. **Feature Engineering (4 New Features):**
   * `rooms_per_household = AveRooms / AveOccup` — living space per occupant.
   * `bedrooms_ratio = AveBedrms / AveRooms` — bedroom proportion (separates dense urban apartments from spacious homes).
   * `income_per_room = MedInc / AveRooms` — income density per room.
   * `dist_to_coastal_hub` — Euclidean degree distance to the closer of San Francisco or Los Angeles, capturing California's coastal price premium.
3. **Leakage-Free Preprocessing:** 80/20 train/test split (`random_state=42`) followed by `StandardScaler` fit **strictly on `X_train`** before transforming `X_test`.
4. **Model Comparison & Alpha Tuning:** Trained **Linear Regression**, **Ridge** (`alpha ∈ {0.1, 10.0, 100.0}`), and **Lasso** (`alpha ∈ {0.001, 0.01, 0.1}`), evaluated on holdout **MAE**, **RMSE**, **$R^2$**, and **5-fold CV $R^2$**.

## Results

| Model | MAE ($100k) | MAE (USD) | RMSE ($100k) | RMSE (USD) | Test R² | 5-Fold CV R² |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Mean Baseline** | 0.9061 | $90,607 | 1.1449 | $114,486 | -0.0002 | — |
| **Linear (Base 8 features)** | 0.5332 | $53,320 | 0.7456 | $74,558 | 0.5758 | 0.6115 |
| **Linear (12 features)** | 0.4785 | $47,847 | 0.6655 | $66,552 | 0.6620 | 0.6597 |
| **Ridge (`alpha=0.1`)** | 0.4785 | $47,847 | 0.6655 | $66,552 | 0.6620 | 0.6597 |
| **Ridge (`alpha=10.0`)** *(Chosen)* | **0.4786** | **$47,857** | **0.6656** | **$66,561** | **0.6619** | **0.6599** |
| **Ridge (`alpha=100.0`)** | 0.4798 | $47,979 | 0.6670 | $66,697 | 0.6605 | 0.6598 |
| **Lasso (`alpha=0.001`)** | 0.4789 | $47,892 | 0.6660 | $66,595 | 0.6616 | 0.6601 |
| **Lasso (`alpha=0.01`)** | 0.4850 | $48,500 | 0.6734 | $67,345 | 0.6539 | 0.6579 |
| **Lasso (`alpha=0.1`)** | 0.5677 | $56,768 | 0.7666 | $76,663 | 0.5515 | 0.5681 |

* **Best Model Choice — `Ridge (alpha=10.0)`:** Adding the 4 engineered features boosted Test $R^2$ by **+8.62 percentage points** (`0.5758` → `0.6620`) and cut MAE by `$5,473` per home. `Ridge (alpha=10.0)` matches top test performance (`R² = 0.6619`, `MAE = $47,857`) while delivering higher 5-fold CV stability (`0.6599`) and shrinking collinear room/coordinate weights cleanly.
* **Lasso Zeroed Features:** At `alpha=0.01`, Lasso zeroed out `Population` and `income_per_room`. At `alpha=0.1`, Lasso zeroed out 7 features (`AveRooms`, `AveBedrms`, `Population`, `AveOccup`, `Latitude`, `Longitude`, `bedrooms_ratio`), proving that **`MedInc`** and **`dist_to_coastal_hub`** carry the strongest linear signal.
* **Pro Challenge (Pakistan vs. California):** On Zameen.com `For Sale` listings, `Linear` and `Ridge (alpha=10.0)` both achieved **Test $R^2 = 0.6563$** (`MAE = 0.3945 Cr PKR`), closely matching California Housing (`0.6620`).

### Key Visuals
![California Housing Geographic Price Map](./california_housing_map.png)
![Model Comparison and Lasso Feature Selection](./model_comparison_and_lasso.png)

## Limitations
* **Target Censoring (`$500k` cap):** 4.81% of California block groups are capped at `5.00001`, limiting accuracy on luxury neighborhoods.
* **Linearity Assumption:** Even with `dist_to_coastal_hub`, local neighborhood boundaries, school districts, and micro-market pricing are non-linear; tree-based ensembles (Random Forest / Gradient Boosting) will capture these better.
* **1990 Census Vintage:** California Housing reflects 1990 census prices and must be retrained on current MLS/portal data before real-world deployment.

## How to Run
```bash
pip install numpy pandas matplotlib seaborn scikit-learn jupyter
jupyter notebook W03-T02_HousePrice.ipynb
```
Run all cells top-to-bottom to reproduce every chart, metric table, standalone PNG, and the Pakistan Pro Challenge comparison.
