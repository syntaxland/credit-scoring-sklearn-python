## Credit Scoring Model in Python

This project walks through building a **credit scoring classification model** in Python using a simplified loan dataset (income, loan amount, term, credit history) to predict whether a customer **defaults**.

### What you’ll build

* End-to-end **ML pipeline** for credit risk prediction
* **Data cleaning** (missing values: median/mode imputation)
* **EDA + visualizations** (distributions, counts, correlation heatmap)
* **Feature engineering**

  * `term_binary` (36 vs 60 months)
  * log transforms: `log_income`, `log_loan_amount`
* **Model training + evaluation** using:

  * Logistic Regression
  * Decision Tree
  * Random Forest
* Metrics: **accuracy, precision, recall, F1-score**

### Dataset

A small CSV loan dataset (downloaded via Google Drive using `gdown`).

### Install

```bash
pip install -r requirements.txt
```

Example `requirements.txt`:

```txt
pandas
numpy
matplotlib
seaborn
scikit-learn
gdown
```

### Run (typical flow)

1. Download + load dataset (`loan_data.csv`)
2. Clean missing values
3. Explore/visualize
4. Engineer features + scale
5. Train and compare models
6. Review classification reports

### Results (sample)

* Logistic Regression performed best overall (~0.67 accuracy in the sample output), but **recall for defaulters is low**, which is critical in credit scoring.

### Next improvements

* Handle class imbalance: `class_weight="balanced"`, SMOTE, etc.
* Hyperparameter tuning (GridSearchCV/RandomizedSearchCV)
* Threshold tuning to increase defaulter recall
* Try boosted models (XGBoost/LightGBM) if allowed

---
