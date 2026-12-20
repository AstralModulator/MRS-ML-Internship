# Week 1 — Task 02: Exploratory Data Analysis (EDA) with Charts

## What I Did

* Loaded the Seaborn **Titanic** dataset (891 passengers × 15 columns) in a new notebook (`W01-T02_EDA.ipynb`).

* Built **6 fully labeled charts** (with titles, axis labels, and short observations):

  1. Histogram — Passenger Age Distribution

  2. Histogram — Passenger Ticket Fare Distribution

  3. Bar Chart — Survival Rate by Sex

  4. Bar Chart — Survival Rate by Passenger Class (`Code_Generated_Image.png`)

  5. Box Plot — Ticket Fare Spread and Outliers by Passenger Class

  6. Correlation Heatmap — Numerical Features (`Code_Generated_Image (1).png`)

* Calculated exact survival rates using `groupby()` for `sex`, `class`, and `embark_town`.

* Saved 2 standalone PNG chart images directly inside this folder: `Code_Generated_Image.png` and `Code_Generated_Image (1).png`.

## 5 Data-Backed Insights

1. **Strong gender gap in survival:** Female passengers had a **74.20%** survival rate compared to just **18.89%** for male passengers — nearly 4× higher, reflecting the "women and children first" evacuation policy.

2. **Passenger class strongly affected survival:** First-class passengers survived at **62.96%**, second-class at **47.28%**, and third-class at only **24.24%** (nearly a 39-percentage-point gap).

3. **Embarkation town reflects survival differences:** Passengers who embarked at **Cherbourg** survived at **55.36%**, noticeably higher than **Queenstown** (**38.96%**) and **Southampton** (**33.70%**).

4. **Fares are heavily right-skewed with extreme outliers:** Across all 891 passengers, the median fare is **14.45** while the mean is **32.20**, driven by first-class luxury tickets reaching **512.33**.

5. **Class and fare show the strongest numeric relationships with survival:** In the correlation heatmap, `pclass` correlates with `survived` at **-0.34** and `fare` at **+0.26**, while `pclass` and `fare` correlate at **-0.55** with each other. Raw `age` alone shows a weak linear correlation (**-0.08**).

## Summary — Top 3 Columns for Predicting Survival

1. **`sex`** — Largest survival separation (**74.20%** vs. **18.89%**).

2. **`pclass`** — Clear socio-economic separation (**62.96%** down to **24.24%**) and strongest numeric correlation with survival (**-0.34**).

3. **`fare`** — Continuous ticket-tier nuance within each class and highest positive numeric correlation with survival (**+0.26**).
