"""
ML Assignment 2 - Training Script
Trains 5 classification models on the Bank Customer Churn Dataset and saves them.
Outputs evaluation metrics and exports test_data.csv.
"""

import os
import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score,
    matthews_corrcoef,
    classification_report,
    confusion_matrix,
)


def load_and_preprocess_data():
    """Load Bank Customer Churn dataset and preprocess it."""
    url = "https://raw.githubusercontent.com/YBI-Foundation/Dataset/main/Bank%20Churn%20Modelling.csv"

    print(f"🔄 Downloading Bank Customer Churn dataset...")
    df = pd.read_csv(url)
    print(f"✅ Raw Dataset loaded successfully: {df.shape}")

    # Clean column names
    df.columns = df.columns.str.strip().str.replace(' ', '')

    # Drop non-predictive identifiers
    df = df.drop(columns=['CustomerId', 'Surname'], errors='ignore')

    # Domain Feature Engineering
    df['ZeroBalance'] = (df['Balance'] == 0).astype(int)
    df['IsSenior'] = (df['Age'] >= 55).astype(int)
    df['HighCreditScore'] = (df['CreditScore'] >= 700).astype(int)

    # One-Hot Encoding for categorical features
    df = pd.get_dummies(df, columns=['Geography', 'Gender'], drop_first=True, dtype=int)

    # Standardize target name
    df['target'] = df['Churn']
    df = df.drop(columns=['Churn'])

    print(f"\nDataset Info:")
    print(f"  Rows: {df.shape[0]}")
    print(f"  Features: {len(df.columns) - 1}")
    print(f"  Feature Names: {[c for c in df.columns if c != 'target']}")
    print(f"\nTarget distribution (0: Retained, 1: Churned):")
    print(df['target'].value_counts())

    X = df.drop(columns=['target'])
    y = df['target']

    return X, y, df


def train_and_evaluate():
    """Train all 5 models and evaluate them."""
    X, y, df = load_and_preprocess_data()

    # Stratified Train-Test split (80% Train, 20% Test)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Feature scaling
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_dir = os.path.dirname(script_dir)

    # Save scaler and feature names
    joblib.dump(scaler, os.path.join(script_dir, 'scaler.pkl'))
    joblib.dump(list(X.columns), os.path.join(script_dir, 'feature_names.pkl'))
    print("\n✅ Scaler and feature names saved to model/ directory.")

    # Save test dataset (with target)
    test_df = pd.DataFrame(X_test, columns=X.columns)
    test_df['target'] = y_test.values
    test_df.to_csv(os.path.join(project_dir, 'test_data.csv'), index=False)
    print(f"✅ Test data exported to test_data.csv ({test_df.shape[0]} rows, {test_df.shape[1]} columns)")

    # Define 5 distinct classification models
    models = {
        'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
        'Decision Tree': DecisionTreeClassifier(random_state=42, max_depth=5),
        'KNN': KNeighborsClassifier(n_neighbors=5),
        'Naive Bayes': GaussianNB(),
        'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42, max_depth=8),
    }

    results = []

    print("\n" + "=" * 80)
    print("MODEL TRAINING & EVALUATION (6 METRICS)")
    print("=" * 80)

    for name, model in models.items():
        print(f"\n{'─' * 60}")
        print(f"Training: {name}")
        print(f"{'─' * 60}")

        # Train model
        model.fit(X_train_scaled, y_train)

        # Predictions
        y_pred = model.predict(X_test_scaled)

        # Probability estimates for AUC
        if hasattr(model, 'predict_proba'):
            y_prob = model.predict_proba(X_test_scaled)[:, 1]
        else:
            y_prob = model.decision_function(X_test_scaled)

        # Calculate all 6 metrics
        accuracy = accuracy_score(y_test, y_pred)
        auc = roc_auc_score(y_test, y_prob)
        precision = precision_score(y_test, y_pred, zero_division=0)
        recall_val = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        mcc = matthews_corrcoef(y_test, y_pred)

        results.append({
            'Model': name,
            'Accuracy': round(accuracy, 4),
            'AUC': round(auc, 4),
            'Precision': round(precision, 4),
            'Recall': round(recall_val, 4),
            'F1 Score': round(f1, 4),
            'MCC': round(mcc, 4),
        })

        print(f"  Accuracy:  {accuracy:.4f}")
        print(f"  AUC:       {auc:.4f}")
        print(f"  Precision: {precision:.4f}")
        print(f"  Recall:    {recall_val:.4f}")
        print(f"  F1 Score:  {f1:.4f}")
        print(f"  MCC:       {mcc:.4f}")

        # Save model artifact
        model_filename = name.lower().replace(' ', '_').replace('-', '_') + '.pkl'
        joblib.dump(model, os.path.join(script_dir, model_filename))
        print(f"  ✅ Saved model artifact: model/{model_filename}")

    # Output comparison table
    print("\n" + "=" * 80)
    print("SUMMARY COMPARISON TABLE")
    print("=" * 80)
    results_df = pd.DataFrame(results)
    print(results_df.to_string(index=False))

    results_df.to_csv(os.path.join(script_dir, 'results.csv'), index=False)
    print("\n✅ Results saved to model/results.csv")

    winner_idx = results_df['F1 Score'].idxmax()
    print(f"\n🏆 Overall Winner: {results_df.loc[winner_idx, 'Model']} (Best F1 Score: {results_df.loc[winner_idx, 'F1 Score']})")

    return results_df


if __name__ == '__main__':
    results = train_and_evaluate()
