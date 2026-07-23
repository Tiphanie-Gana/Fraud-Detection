## Overview
This project builds a *machine learning model* to detect fraudulent financial transactions in a simulated mobile money environment. The goal is to identify potentially fraudulent activity (e.g., money laundering patterns) to help financial institutions reduce risk and comply with AML regulations.

## Business Problem
- Financial fraud causes massive losses and regulatory penalties.
- Traditional rule-based systems often miss sophisticated fraud.
- The model aims to flag suspicious transactions with high accuracy while minimizing false positives.

## Dataset
- *Size*: \~6.3 million records
- *Type*: Tabular transaction data (PaySim simulator)
- *Key Features*:
  - Transaction type (CASH-IN, CASH-OUT, TRANSFER, DEBIT, PAYMENT)
  - Amount
  - Old/New balance (origin & destination)
  - isFraud (target label)
  - isFlaggedFraud (existing rule-based flag)

## Project Workflow

1. *Exploratory Data Analysis (EDA)*
   - Analyzed transaction patterns, amount distributions, and fraud rate (\~very imbalanced)

2. *Data Preprocessing*
   - Handled class imbalance (SMOTE / undersampling / class weights)
   - Feature engineering (e.g., transaction velocity, balance changes, type encoding)

3. *Modeling*
   - Trained classification models (XGBoost, Random Forest, Logistic Regression)
   - Used pipelines for reproducibility

4. *Evaluation*
   - Metrics: Precision, Recall, F1-Score, ROC-AUC, PR-AUC (critical for imbalanced data)
   - Focused on catching fraud (high recall) while controlling false alarms

5. *Interpretability*
   - Used SHAP to understand which features drive fraud predictions (e.g., large transfers, unusual balance changes)

## Results
- *Best Model*: XGBoost
- *Performance*: 0.97
  - ROC-AUC: 0.98
  - Precision / Recall / F1 for fraud class 1 : 0.84
- The model significantly outperforms simple rule-based flagging.

## Key Insights
- Large TRANSFER and CASH-OUT transactions are high-risk.
- Significant changes in old/new balance between origin and destination are strong fraud indicators.
- The dataset is highly imbalanced — special handling (e.g., class weights) is essential.
- SHAP analysis revealed actionable patterns for improving existing fraud detection systems.

## Technologies Used
- Python, Pandas, NumPy
- Matplotlib, Seaborn
- Scikit-learn, Imbalanced-learn
- XGBoost / LightGBM
- SHAP (Explainability)
