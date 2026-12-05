# Assignment 15 – Loan Default Prediction with Fairness Analysis

**Course:** Introduction to AI – Diploma in Business Intelligence Analyst (BIA), Willis College
**Student:** Meryulis Zambrano
**Date:** December 2026

## Project Overview

A financial institution wants to predict which borrowers are likely to default on their loans. This project:

1. Analyzes and cleans a public loan default dataset.
2. Creates new features and scales the data.
3. Trains and evaluates machine learning models (Random Forest and Logistic Regression).
4. Explains the predictions with SHAP and checks the model for fairness across demographic groups.
5. Discusses ethical considerations and gives recommendations to reduce default risk.

**Type of problem:** supervised learning – binary classification (`default`: 1 = defaulted, 0 = did not default).

## Dataset

**`bank-loan.csv`** – classic bank loan sample dataset (IBM SPSS / Kaggle), 850 customers, 9 columns.

| Column | Meaning |
|---|---|
| `age` | Age in years |
| `ed` | Education level (1 = no high school ... 5 = post-graduate) |
| `employ` | Years with the current employer |
| `address` | Years at the current address |
| `income` | Household income (thousands of dollars) |
| `debtinc` | Debt-to-income ratio (%) |
| `creddebt` | Credit card debt (thousands of dollars) |
| `othdebt` | Other debt (thousands of dollars) |
| `default` | Target: 1 = defaulted, 0 = did not default |

150 customers have no `default` value. They were kept apart, not used for training, and scored at the end as **new applicants**.

## Repository Contents

| File | Description |
|---|---|
| `Assignment15_Loan_Default.ipynb` | Complete Python notebook (Tasks 1–4) |
| `Assignment15_Loan_Default.pdf` | Notebook exported to PDF with all outputs and charts |
| `Assignment15_Ethical_Considerations_Report.pdf` | Task 5 – ethical considerations report (1–2 pages) |
| `bank-loan.csv` | Dataset |
| `README.md` | This file |

## What the Notebook Does

| Task | Content |
|---|---|
| 1. Data analysis and cleaning | Summary statistics, histograms, default rate by group, correlation heatmap; 150 unlabeled rows separated; encoding check (no text columns, `ed` already ordinal) |
| 2. Feature engineering | Stratified 80/20 split; new features `total_debt`, `creddebt_share`, `employ_to_age`, `address_to_age`; MinMax scaling fit on training data only |
| 3. Model building and evaluation | Random Forest (lab approach), balanced Random Forest, balanced Logistic Regression; accuracy, confusion matrix, classification report, ROC-AUC, 5-fold cross-validation; impurity and permutation feature importance |
| 4. Explainability and fairness | SHAP (global, direction, and individual waterfall charts); fairness by age group and education level using cross-validated predictions; mitigation test without age |
| Extra | Risk scoring of the 150 new applicants (Low / Medium / High) |

## Results

| Model | Accuracy | Precision (default) | Recall (default) | F1 (default) | ROC-AUC (test) | ROC-AUC (5-fold CV) |
|---|---|---|---|---|---|---|
| Random Forest (lab approach) | 0.814 | 0.667 | 0.595 | 0.629 | 0.830 | 0.825 |
| **Random Forest (balanced) – selected** | 0.757 | 0.526 | **0.811** | **0.638** | 0.838 | 0.819 |
| Logistic Regression (balanced) | 0.743 | 0.509 | 0.784 | 0.617 | 0.863 | 0.851 |

The balanced Random Forest catches **30 of 37 defaulters** in the test set (81%), compared with 22 (59%) for the lab-approach model.

## Key Findings

- **Debt-to-income ratio** is the strongest factor: the default rate rises from 10% (ratio 0–5%) to 66% (ratio above 20%).
- **Job stability** matters a lot: 49% of customers with 0–2 years at their job defaulted vs 12% with 11+ years. The new feature `employ_to_age` was one of the top predictors.
- **Credit card debt** and **residential stability** are also important. Age and education have low importance in the model.
- **Fairness:** young applicants (20–29) who repaid were wrongly flagged as risky at a rate of 0.40, vs 0.17 for ages 30–44. Removing `age` did not fix it, because `employ` and `address` act as proxies for age.

## Recommendations

- Apply extra review or smaller loan amounts when the debt-to-income ratio is above 15%.
- Verify employment and total work history for applicants with less than 3 years at their current job.
- Offer credit card debt consolidation to applicants with high credit card debt.
- Use the risk score as decision support: a loan officer reviews Medium- and High-risk applicants.
- Reduce the age bias with fairer stability features, bias-mitigation techniques (Fairlearn, AIF360) and regular fairness monitoring.

## How to Run

1. Open `Assignment15_Loan_Default.ipynb` in **Google Colab** (or Jupyter Notebook).
2. Upload `bank-loan.csv` using the Files panel (folder icon on the left).
3. Click **Runtime → Run all**.
4. Libraries used (all pre-installed in Colab): `pandas`, `numpy`, `scikit-learn`, `matplotlib`, `seaborn`, `shap`.
   If SHAP is missing in a local environment, install it with `pip install shap`.

## Tools

Python · Google Colab · pandas · NumPy · scikit-learn · matplotlib · seaborn · SHAP · GitHub

## AI Use Disclosure

AI tools (Claude) were used to support code development, code review, visualizations and report writing.
