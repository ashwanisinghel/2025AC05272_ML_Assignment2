# ML Assignment 2 — Bank Customer Churn Classification

## a. Problem Statement

Customer retention is critical for retail banking. This project implements a comprehensive machine learning classification pipeline to predict customer attrition (**Bank Customer Churn**). Given customer demographic, financial, and behavioral attributes, the goal is to classify whether a customer will exit/churn (`target = 1`) or remain with the bank (`target = 0`).

We implement, evaluate, and benchmark **5 distinct classification models** using **6 evaluation metrics**, providing an interactive **Streamlit Web Application** for diagnostic model inspection.

## b. Dataset Description

- **Source**: [Kaggle / UCI Repository — Bank Customer Churn Modelling Dataset](https://www.kaggle.com/datasets/barelydedicated/bank-customer-churn-modeling)
- **Total Instances**: 10,000 records (*meets the ≥ 500 requirement*)
- **Total Features**: 14 input attributes (*meets the ≥ 12 requirement*)
- **Target Variable**: `target` (0 = Retained Customer, 1 = Churned/Exited Customer)

### Feature Dictionary

| # | Attribute Name | Type | Description |
|---|----------------|------|-------------|
| 1 | `CreditScore` | Numeric | Customer's credit rating score (350–850) |
| 2 | `Age` | Numeric | Customer age in years |
| 3 | `Tenure` | Numeric | Number of years the customer has had an account |
| 4 | `Balance` | Numeric | Customer bank account balance |
| 5 | `NumOfProducts` | Numeric | Number of bank products purchased (1–4) |
| 6 | `HasCreditCard` | Binary | Whether customer holds a credit card (1 = Yes, 0 = No) |
| 7 | `IsActiveMember` | Binary | Customer activity status (1 = Active, 0 = Inactive) |
| 8 | `EstimatedSalary` | Numeric | Estimated annual salary |
| 9 | `ZeroBalance` | Binary | Engineered flag for zero account balance |
| 10 | `IsSenior` | Binary | Engineered indicator for customers aged ≥ 55 |
| 11 | `HighCreditScore` | Binary | Engineered indicator for credit score ≥ 700 |
| 12 | `Geography_Germany` | Binary | One-hot encoded country: Germany |
| 13 | `Geography_Spain` | Binary | One-hot encoded country: Spain |
| 14 | `Gender_Male` | Binary | One-hot encoded gender: Male |
| Target | `target` | Binary | Churn status (1 = Churned, 0 = Retained) |

---

## c. GitHub Repository Link

> [Repository Link Placeholder - Replace with your friend's GitHub URL]

---

## d. Models Used & Evaluation Metrics

All 5 models were trained on 8,000 stratified training samples and evaluated on 2,000 unseen test samples using standard feature scaling.

### Comparison Table

| ML Model Name | Accuracy | AUC | Precision | Recall | F1 | MCC |
|--------------|----------|-----|-----------|--------|-----|-----|
| **Logistic Regression** | 0.8085 | 0.7809 | 0.5857 | 0.2015 | 0.2998 | 0.2605 |
| **Decision Tree** | 0.8560 | 0.8423 | 0.7874 | 0.4005 | 0.5309 | 0.4928 |
| **kNN** | 0.8160 | 0.7333 | 0.5907 | 0.3120 | 0.4084 | 0.3338 |
| **Naive Bayes** | 0.7945 | 0.7512 | 0.4935 | 0.3735 | 0.4252 | 0.3073 |
| **Random Forest (Ensemble)** | **0.8645** | **0.8647** | **0.8505** | **0.4054** | **0.5491** | **0.5267** |

---

### Observations on Model Performance

| ML Model Name | Observation about model performance |
|--------------|-------------------------------------|
| **Logistic Regression** | Demonstrates reasonable baseline accuracy (80.85%) and AUC (0.7809), but exhibits very low recall (20.15%) on the minority churn class. The linear decision boundary fails to capture intricate interactions between balance, age, and product count. |
| **Decision Tree** | Strong overall non-linear partitioner with 85.60% accuracy and 0.8423 AUC. Achieving 78.74% precision and 40.05% recall, it yields an F1 score of 0.5309. Constraining tree depth to 5 prevented severe overfitting while maintaining interpretability. |
| **kNN** | Yields 81.60% accuracy with 0.7333 AUC. Performance suffers slightly in high-dimensional feature spaces (14 dimensions) due to the curse of dimensionality and distance distortion across sparse one-hot encoded regions. |
| **Naive Bayes** | Obtains 79.45% accuracy and an AUC of 0.7512. Shows higher recall (37.35%) than Logistic Regression, but lower precision (49.35%) due to its conditional feature independence assumption, which is violated between correlated attributes like age and balance. |
| **Random Forest (Ensemble)** | **Best overall performer** across 5 out of 6 evaluation metrics with **86.45% Accuracy, 0.8647 AUC, 85.05% Precision, 0.5491 F1 Score, and 0.5267 MCC**. The ensemble of 100 decorrelated trees handles class imbalance effectively and captures complex non-linear churn boundaries. |
| **Overall Winner** | **Random Forest (Ensemble)** is the clear winner for this dataset, achieving the highest discriminatory power (AUC: 0.8647), the cleanest precision (85.05%), and the strongest MCC (0.5267). |

---

## Streamlit Web Application Features

The deployed Streamlit dashboard includes all required submission features:
1. **Dataset Upload Option**: Upload any custom test CSV file containing the specified feature columns and `target`.
2. **Model Selection Dropdown**: Dynamically toggle between any of the 5 trained classifiers.
3. **Metric Cards**: Real-time display of Accuracy, AUC, Precision, Recall, F1, and MCC.
4. **Diagnostic Visualizations**: Interactive Confusion Matrix heatmap, ROC Curve, and detailed Classification Report.
5. **Comparative Benchmarking**: Multi-metric leaderboard and comparative bar chart.

---

## How to Run Locally

```bash
# 1. Clone repository
git clone <repo-url>
cd "ML Assignment 2"

# 2. Activate virtual environment
source venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Train models & export artifacts (optional, already pre-trained)
python model/train_models.py

# 5. Launch Streamlit Application
streamlit run app.py
```

---

## Project Repository Structure

```
project-folder/
│-- app.py                  # Streamlit web application
│-- requirements.txt        # Python dependencies
│-- README.md               # Complete assignment documentation
│-- test_data.csv           # Evaluation test dataset (2000 records)
│-- model/
    │-- train_models.py     # Training and evaluation script
    │-- scaler.pkl          # Fitted StandardScaler
    │-- feature_names.pkl   # Feature column names
    │-- results.csv         # Summary benchmark metrics
    │-- logistic_regression.pkl
    │-- decision_tree.pkl
    │-- knn.pkl
    │-- naive_bayes.pkl
    │-- random_forest.pkl
```
