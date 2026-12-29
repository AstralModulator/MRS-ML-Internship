# Week 3 — Dataset Hunt (Regression & House Price Prediction)

Two free, open-license tabular regression datasets well-suited for practicing Linear, Ridge, and Lasso regression, feature scaling, and regularization tuning:

## 1. UCI Real Estate Valuation Dataset (New Taipei City, Taiwan)
* **Description:** 414 historical residential real estate transactions from Sindian District, New Taipei City, Taiwan, with 6 features (`transaction date`, `house age`, `distance to nearest MRT station`, `number of convenience stores`, `latitude`, `longitude`) and target `house price of unit area` (10,000 NTD/Ping). Directly mirrors geographic house-price regression with distance-to-transit features.
* **Source Link:** https://archive.ics.uci.edu/ml/datasets/Real+estate+valuation+data+set
* **License:** Creative Commons Attribution 4.0 International (CC BY 4.0)
* **License Link:** https://creativecommons.org/licenses/by/4.0/

## 2. UCI Auto MPG Dataset
* **Description:** 398 vehicle records with 7 mixed continuous/discrete features (`cylinders`, `displacement`, `horsepower`, `weight`, `acceleration`, `model_year`, `origin`) for predicting city-cycle fuel consumption (`mpg`). Features strong multicollinearity (`weight`, `displacement`, `horsepower`, `cylinders`), making it a classic benchmark for comparing OLS, Ridge (L2), and Lasso (L1) regularization.
* **Source Link:** https://archive.ics.uci.edu/ml/datasets/auto+mpg
* **License:** Creative Commons Attribution 4.0 International (CC BY 4.0)
* **License Link:** https://creativecommons.org/licenses/by/4.0/
