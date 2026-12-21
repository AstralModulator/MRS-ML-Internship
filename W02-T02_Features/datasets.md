# Week 2 — Dataset Hunt (Data Cleaning & Feature Engineering)

Two free, open-license tabular datasets well-suited for practicing missing-value handling, outlier inspection, categorical encoding, feature engineering, and baseline classification models:

## 1. UCI Adult (Census Income) Dataset
* **Description:** 48,842 census records across 14 mixed numerical and categorical features (`age`, `workclass`, `education`, `occupation`, `hours-per-week`, `capital-gain`, etc.) for predicting whether annual income exceeds $50K/yr. Ideal for practicing missing-value imputation (`?` markers), high-cardinality categorical encoding, skewed feature transforms, and scaling.
* **Source Link:** https://archive.ics.uci.edu/dataset/2/adult
* **License:** Creative Commons Attribution 4.0 International (CC BY 4.0)
* **License Link:** https://creativecommons.org/licenses/by/4.0/

## 2. Palmer Archipelago (Antarctica) Penguins Dataset
* **Description:** 344 penguin observations across 3 species (`Adelie`, `Chinstrap`, `Gentoo`) and 3 islands with morphological measurements (`bill_length_mm`, `bill_depth_mm`, `flipper_length_mm`, `body_mass_g`) and `sex`. Contains 19 missing values and mixed numeric/categorical columns, making it ideal for practicing ratio feature engineering (e.g., bill length-to-depth ratio), `StandardScaler`, and multiclass baseline modeling.
* **Source Link:** https://github.com/allisonhorst/palmerpenguins
* **License:** CC0 1.0 Universal (Public Domain Dedication)
* **License Link:** https://creativecommons.org/publicdomain/zero/1.0/
