# Imbalanced Classification for Credit Default Prediction

## Overview

This project investigates the impact of class imbalance on machine learning classification and explores different techniques to improve the detection of customers likely to default on credit payments.

Using a credit card default dataset containing 30,000 customer records, several Logistic Regression models are developed and compared under different class-balancing strategies.

The main objective is to understand how class imbalance affects model performance and why Accuracy alone is not sufficient for evaluating classification models.

## Objectives

- Analyse the distribution of the target variable.
- Build a baseline Logistic Regression classifier.
- Investigate the impact of class weighting.
- Apply different oversampling and undersampling techniques.
- Compare classification performance using multiple evaluation metrics.
- Identify an appropriate approach for detecting default cases.

## Dataset

**Credit Card Default Dataset**

The dataset contains 30,000 observations and 25 original columns, including:

- Credit limit (`LIMIT_BAL`)
- Customer demographic information (`SEX`, `EDUCATION`, `MARRIAGE`, `AGE`)
- Repayment status (`PAY_0` to `PAY_6`)
- Bill statement amounts (`BILL_AMT1` to `BILL_AMT6`)
- Previous payment amounts (`PAY_AMT1` to `PAY_AMT6`)
- Default payment status (`default`)

The target variable is `default`:

- `0`: No default
- `1`: Default

### Class Distribution

| Class | Customers | Percentage |
|---|---:|---:|
| No Default (0) | 23,364 | 77.88% |
| Default (1) | 6,636 | 22.12% |

The dataset presents a noticeable class imbalance, with non-default cases representing the majority class.

## Methodology

### 1. Data Exploration

- Inspected dataset dimensions and feature types.
- Checked for missing values.
- Analysed target class distribution.
- Removed the customer ID column because it is an identifier rather than a predictive feature.

### 2. Baseline Model

A Logistic Regression classifier was trained without any class-balancing technique.

This model serves as a reference point for evaluating the impact of subsequent approaches.

### 3. Class Weighting

The `class_weight="balanced"` parameter was applied to give more importance to the minority class during model training.

### 4. Resampling Techniques

Four resampling strategies were investigated:

- **Random Oversampling:** increases minority-class observations through random duplication.
- **Random Undersampling:** reduces the number of majority-class observations.
- **SMOTE:** generates synthetic minority-class observations.
- **Borderline-SMOTE:** focuses synthetic sample generation on minority observations near the class boundary.

All resampling operations were performed on the training data only. The original test set was retained for fairer evaluation.

## Model Evaluation

Six Logistic Regression configurations were compared using:

- Accuracy
- Precision
- Recall
- F1-score
- Balanced Accuracy
- Average Precision (AP), used as the AUC-PR summary

### Performance Comparison

| Model | Accuracy | Precision | Recall | F1-score | Balanced Accuracy | AUC-PR |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | **0.8077** | **0.6868** | 0.2396 | 0.3553 | 0.6043 | **0.4939** |
| Class Weight Balanced | 0.6797 | 0.3672 | 0.6202 | **0.4613** | **0.6584** | 0.4904 |
| Random Oversampling | 0.6755 | 0.3634 | 0.6217 | 0.4587 | 0.6562 | 0.4918 |
| Random Undersampling | 0.6785 | 0.3659 | 0.6187 | 0.4598 | 0.6571 | 0.4902 |
| SMOTE | 0.6723 | 0.3614 | 0.6277 | 0.4587 | 0.6564 | 0.4917 |
| Borderline-SMOTE | 0.6238 | 0.3292 | **0.6752** | 0.4426 | 0.6422 | 0.4725 |

### Key Findings

- The Baseline model achieved the highest Accuracy (80.77%), but its Recall was only 23.96%.
- Class Weight Balanced achieved the highest F1-score (0.4613) and Balanced Accuracy (0.6584).
- Borderline-SMOTE achieved the highest Recall (67.52%), making it the strongest approach when maximising default detection is the main priority.
- The Baseline model obtained the highest Average Precision (0.4939), showing that ranking performance and classification performance at a fixed threshold can lead to different conclusions.

### Conclusion

Class Weight Balanced provided the best overall compromise among the evaluated models, based on F1-score and Balanced Accuracy.

However, Borderline-SMOTE may be preferable when identifying as many default cases as possible is the primary objective, even at the cost of more false-positive predictions.

The results highlight the importance of selecting evaluation metrics according to the practical objectives of a classification problem.

## Technologies & Libraries

- Python
- Pandas
- NumPy
- Matplotlib
- Scikit-learn
- Imbalanced-learn
- Jupyter Notebook

## Repository Structure

```text
Imbalanced-Classification-Credit-Default/
│
├── credit_card_default_eda.ipynb
├── default_of_credit.csv
└── README.md
```

## How to Run

1. Clone the repository:

```bash
git clone https://github.com/Mamoun0/Imbalanced-Classification-Credit-Default
```

2. Navigate to the project directory:

```bash
cd Imbalanced-Classification-Credit-Default
```

3. Install the required libraries:

```bash
pip install pandas numpy matplotlib scikit-learn imbalanced-learn jupyter
```

4. Launch Jupyter Notebook:

```bash
jupyter notebook
```

5. Open `credit_card_default_eda.ipynb` and execute the cells sequentially.
