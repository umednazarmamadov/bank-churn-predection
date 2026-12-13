# -*- coding: utf-8 -*-
"""
Bank Customer Churn Prediction

In this project I compare three machine learning models to predict
whether a bank customer will leave (Exited = 1) or stay (Exited = 0).

I start by exploring the data, then prepare the features, train the
models, compare their results and look at which features matter most.

Dataset: Churn_Modelling.csv
https://www.kaggle.com/datasets/shrutimechlearn/churn-modelling

Run: python churn_prediction.py
"""

import os
import warnings

import pandas as pd
import matplotlib

matplotlib.use("Agg")  # I save the plots without opening separate windows.
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    roc_curve,
    confusion_matrix,
    classification_report,
)
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

# Paths and settings I use throughout the project
# I fix the random seed so that the split and model training are repeatable.
RANDOM_STATE = 42
DATA_PATH = "data/Churn_Modelling.csv"
PLOTS_DIR = "plots"
RESULTS_DIR = "results"

sns.set_theme(style="whitegrid")
plt.rcParams["figure.dpi"] = 120

os.makedirs(PLOTS_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)


def save_plot(filename: str) -> None:
    """I use this helper to save each plot and close the figure."""
    path = os.path.join(PLOTS_DIR, filename)
    plt.tight_layout()
    plt.savefig(path, bbox_inches="tight")
    plt.close()
    print(f"   [plot saved] {path}")


# 1. LOAD DATA
def load_data(path: str) -> pd.DataFrame:
    """First I load the CSV and check what the dataset contains."""
    print("=" * 60)
    print("1. LOAD DATA")
    print("=" * 60)

    df = pd.read_csv(path)

    print(f"Dataset shape: {df.shape[0]} rows, {df.shape[1]} columns\n")

    print("First 5 rows:")
    print(df.head().to_string(), "\n")

    info = pd.DataFrame({
        "Type": df.dtypes.astype(str),
        "Nulls": df.isna().sum(),
        "Unique": df.nunique(),
    })
    print("Data types, nulls and unique values:")
    print(info.to_string(), "\n")

    print("Descriptive statistics (numeric features):")
    print(df.describe().round(2).to_string(), "\n")

    return df


# 2. EXPLORATORY DATA ANALYSIS (EDA)
def run_eda(df: pd.DataFrame) -> None:
    """I explore the data before training to understand its main patterns."""
    print("=" * 60)
    print("2. EXPLORATORY DATA ANALYSIS (EDA)")
    print("=" * 60)

    # I check how many customers left and how many stayed.
    counts = df["Exited"].value_counts().sort_index()
    churn_rate = df["Exited"].mean() * 100
    print(f"Stayed  (0): {counts[0]} customers")
    print(f"Churned (1): {counts[1]} customers")
    print(f"Churn rate: {churn_rate:.1f}% -> class imbalance present\n")

    plt.figure(figsize=(6, 4))
    bars = plt.bar(["Stayed (0)", "Churned (1)"], counts.values,
                   color=["#2ecc71", "#e74c3c"])
    for bar, cnt in zip(bars, counts.values):
        plt.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                 f"{cnt} ({cnt / len(df) * 100:.1f}%)",
                 ha="center", va="bottom")
    plt.title("Class Balance: Stayed vs Churned")
    plt.ylabel("Number of customers")
    save_plot("01_class_balance.png")

    # I plot the distributions to see the range and shape of each feature.
    numeric_cols = ["CreditScore", "Age", "Tenure",
                    "Balance", "NumOfProducts", "EstimatedSalary"]
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    for ax, col in zip(axes.flatten(), numeric_cols):
        sns.histplot(df[col], bins=30, ax=ax, color="#3498db")
        ax.set_title(f"Distribution of {col}")
    save_plot("02_numeric_distributions.png")

    # Exited is 0 or 1, so its mean gives the churn rate for each group.
    cat_cols = ["Geography", "Gender", "HasCrCard", "IsActiveMember"]
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for ax, col in zip(axes.flatten(), cat_cols):
        rate = df.groupby(col)["Exited"].mean().mul(100)
        rate.plot(kind="bar", ax=ax, color="#e67e22", rot=0)
        ax.set_title(f"Churn rate by {col}")
        ax.set_ylabel("Churn rate, %")
        for i, v in enumerate(rate.values):
            ax.text(i, v + 0.5, f"{v:.1f}%", ha="center")
    save_plot("03_churn_rate_by_category.png")

    print("Churn rate by country, %:")
    print((df.groupby("Geography")["Exited"].mean() * 100).round(1).to_string(), "\n")
    print("Churn rate by number of products, %:")
    print((df.groupby("NumOfProducts")["Exited"].mean() * 100).round(1).to_string(), "\n")

    # I compare age and balance between customers who left and those who stayed.
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    sns.boxplot(x="Exited", y="Age", data=df, ax=axes[0],
                palette=["#2ecc71", "#e74c3c"])
    axes[0].set_title("Age vs Churn")
    sns.boxplot(x="Exited", y="Balance", data=df, ax=axes[1],
                palette=["#2ecc71", "#e74c3c"])
    axes[1].set_title("Balance vs Churn")
    save_plot("04_age_balance_vs_churn.png")

    # I use correlations to explore relationships between numeric columns.
    corr_cols = numeric_cols + ["HasCrCard", "IsActiveMember", "Exited"]
    corr = df[corr_cols].corr()
    plt.figure(figsize=(10, 8))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm",
                vmin=-1, vmax=1, square=True, linewidths=0.5)
    plt.title("Correlation Matrix")
    save_plot("05_correlation_matrix.png")

    print("Feature correlations with target variable 'Exited':")
    print(corr["Exited"].drop("Exited").sort_values(ascending=False)
          .round(3).to_string(), "\n")


# 3. DATA PREPROCESSING
def preprocess(df: pd.DataFrame):
    """I prepare the features, split the data and scale the numeric columns."""
    print("=" * 60)
    print("3. DATA PREPROCESSING")
    print("=" * 60)

    # I make a copy so preprocessing does not change the original data.
    data = df.copy()

    # I do not want the model to rely on row numbers, IDs or surnames.
    drop_cols = ["RowNumber", "CustomerId", "Surname"]
    data = data.drop(columns=drop_cols)
    print(f"Dropped columns: {drop_cols}")

    # I replace the two gender values with numbers so the models can use them.
    data["Gender"] = data["Gender"].map({"Female": 0, "Male": 1})

    # Geography has three categories. I use dummy columns for the countries.
    # I keep France as the reference category instead of using all three columns.
    data = pd.get_dummies(data, columns=["Geography"], drop_first=True, dtype=int)
    print(f"Features after encoding: {list(data.columns)}\n")

    # X contains the features and y contains the answer the models learn to predict.
    X = data.drop(columns=["Exited"])
    y = data["Exited"]

    # I keep 80% of the data for training and 20% for testing.
    # Stratify helps keep a similar share of churned customers in both sets.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )
    print(f"Training set: {X_train.shape[0]} samples")
    print(f"Test set:     {X_test.shape[0]} samples")

    # I scale numeric features, mainly for Logistic Regression.
    # I fit the scaler only on training data to avoid leaking test information.
    # Random Forest and XGBoost do not need scaling, but I use the same inputs.
    numeric_cols = ["CreditScore", "Age", "Tenure",
                    "Balance", "NumOfProducts", "EstimatedSalary"]
    scaler = StandardScaler()
    X_train_scaled = X_train.copy()
    X_test_scaled = X_test.copy()
    X_train_scaled[numeric_cols] = scaler.fit_transform(X_train[numeric_cols])
    X_test_scaled[numeric_cols] = scaler.transform(X_test[numeric_cols])
    print("Numeric features scaled (StandardScaler)\n")

    return X_train_scaled, X_test_scaled, y_train, y_test


# 4. TRAIN MODELS
def train_models(X_train, y_train) -> dict:
    """I train three models and compare them later on the same test set.

    Since fewer customers leave than stay, I give more weight to the
    minority class. I want to detect churners, not just get high accuracy.
    """
    print("=" * 60)
    print("4. TRAIN MODELS")
    print("=" * 60)

    # I calculate the ratio of stayed to churned customers for XGBoost.
    scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()
    print(f"scale_pos_weight for XGBoost: {scale_pos_weight:.2f}\n")

    models = {
        "Logistic Regression": LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=RANDOM_STATE,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=300,
            max_depth=10,             # I limit tree depth to reduce overfitting.
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "XGBoost": XGBClassifier(
            n_estimators=300,
            max_depth=4,
            learning_rate=0.1,
            subsample=0.9,            # I use 90% of the rows per boosting iteration.
            colsample_bytree=0.9,     # I use 90% of the features per tree.
            scale_pos_weight=scale_pos_weight,
            eval_metric="logloss",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
    }

    for name, model in models.items():
        model.fit(X_train, y_train)
        print(f"Trained: {name}")
    print()

    return models


# 5. EVALUATE MODELS
def evaluate_models(models: dict, X_test, y_test):
    """I compare the models using several metrics and save the plots."""
    print("=" * 60)
    print("5. EVALUATE MODELS")
    print("=" * 60)

    rows = []
    predictions = {}
    roc_data = {}
    cm_data = {}

    for name, model in models.items():
        # I use class predictions for most metrics and probabilities for ROC-AUC.
        y_pred = model.predict(X_test)
        y_proba = model.predict_proba(X_test)[:, 1]

        rows.append({
            "Model": name,
            "Accuracy": accuracy_score(y_test, y_pred),
            "Precision": precision_score(y_test, y_pred),
            "Recall": recall_score(y_test, y_pred),
            "F1": f1_score(y_test, y_pred),
            "ROC-AUC": roc_auc_score(y_test, y_proba),
        })
        predictions[name] = y_pred
        roc_data[name] = roc_curve(y_test, y_proba)
        cm_data[name] = confusion_matrix(y_test, y_pred)

    results = pd.DataFrame(rows).set_index("Model").round(3)
    print("Metrics summary (test set):")
    print(results.to_string(), "\n")

    results.to_csv(os.path.join(RESULTS_DIR, "model_comparison.csv"))
    print(f"   [table saved] {RESULTS_DIR}/model_comparison.csv")

    # I put the metrics on one chart so it is easier to compare models.
    ax = results.plot(kind="bar", figsize=(11, 6), rot=0, width=0.8)
    ax.set_title("Model Comparison by Metrics")
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1)
    ax.legend(loc="lower right")
    save_plot("06_metrics_comparison.png")

    # I compare how the models separate the two classes at different thresholds.
    plt.figure(figsize=(8, 6))
    for name, (fpr, tpr, _) in roc_data.items():
        auc = results.loc[name, "ROC-AUC"]
        plt.plot(fpr, tpr, label=f"{name} (AUC = {auc:.3f})")
    plt.plot([0, 1], [0, 1], "k--", label="Random guess")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curves")
    plt.legend(loc="lower right")
    save_plot("07_roc_curves.png")

    # I check correct predictions and the two types of classification errors.
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, (name, cm) in zip(axes, cm_data.items()):
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax,
                    xticklabels=["Stayed", "Churned"],
                    yticklabels=["Stayed", "Churned"])
        ax.set_title(name)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
    save_plot("08_confusion_matrices.png")

    return results, predictions


# 6. FEATURE IMPORTANCE
def analyze_feature_importance(models: dict, feature_names) -> pd.Series:
    """I look at feature importance and the Logistic Regression coefficients."""
    print("=" * 60)
    print("6. FEATURE IMPORTANCE")
    print("=" * 60)

    # I sort the importance scores to see which features each tree model uses most.
    rf_imp = pd.Series(models["Random Forest"].feature_importances_,
                       index=feature_names).sort_values()
    xgb_imp = pd.Series(models["XGBoost"].feature_importances_,
                        index=feature_names).sort_values()

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    rf_imp.plot(kind="barh", ax=axes[0], color="#27ae60")
    axes[0].set_title("Feature Importance: Random Forest")
    xgb_imp.plot(kind="barh", ax=axes[1], color="#8e44ad")
    axes[1].set_title("Feature Importance: XGBoost")
    save_plot("09_feature_importance.png")

    print("Top-5 features (Random Forest):")
    print(rf_imp.sort_values(ascending=False).head(5).round(3).to_string(), "\n")
    print("Top-5 features (XGBoost):")
    print(xgb_imp.sort_values(ascending=False).head(5).round(3).to_string(), "\n")

    # I inspect the coefficients to see the direction of each relationship.
    # Positive coefficients increase predicted log-odds of churn, holding
    # the other features fixed. Numeric features were scaled earlier.
    lr = models["Logistic Regression"]
    coef = pd.Series(lr.coef_[0], index=feature_names)
    coef = coef.reindex(coef.abs().sort_values(ascending=False).index)
    print("Logistic Regression coefficients (sign = direction of effect):")
    print(coef.round(3).to_string(), "\n")

    return rf_imp.sort_values(ascending=False)


# 7. CONCLUSIONS
def print_conclusions(results: pd.DataFrame, top_features: pd.Series,
                      predictions: dict, y_test) -> None:
    """I summarize the model scores and the patterns noted in the analysis."""
    print("=" * 60)
    print("7. CONCLUSIONS")
    print("=" * 60)

    best_f1 = results["F1"].idxmax()
    best_auc = results["ROC-AUC"].idxmax()

    print(f"Best model by F1:      {best_f1} "
          f"(F1 = {results.loc[best_f1, 'F1']:.3f})")
    print(f"Best model by ROC-AUC: {best_auc} "
          f"(AUC = {results.loc[best_auc, 'ROC-AUC']:.3f})\n")

    print(f"Detailed report for '{best_f1}':")
    print(classification_report(y_test, predictions[best_f1],
                                target_names=["Stayed", "Churned"]))

    top5 = ", ".join(top_features.head(5).index)
    print(f"Top features (Random Forest): {top5}\n")

    # These are observations recorded in the original project notes.
    # I keep them as a summary, not as statistics recalculated by this function.
    print("What I noticed in this dataset (approximate values):")
    print(" - Customers who left were around 45 years old on average,")
    print("   compared with around 37 for customers who stayed.")
    print(" - Churn was low for customers with two products (about 8%).")
    print("   It was much higher for customers with three or four products.")
    print(" - Inactive customers left more often than active customers.")
    print(" - Churn in Germany (about 32%) was higher than in France or Spain.")
    print(" - Customers who left had higher account balances on average.\n")

    print("I do not rely on accuracy alone because about 80% of customers stay.")
    print("A model that always predicts 'stayed' could already get about 80% accuracy.")
    print("I also compare F1, Recall and ROC-AUC.\n")

    print("I would investigate these customer groups for retention campaigns.")
    print("The patterns show associations, not proof of what causes churn.")


# Run the project step by step
def main():
    df = load_data(DATA_PATH)
    run_eda(df)
    X_train, X_test, y_train, y_test = preprocess(df)
    models = train_models(X_train, y_train)
    results, predictions = evaluate_models(models, X_test, y_test)
    top_features = analyze_feature_importance(models, X_train.columns)
    print_conclusions(results, top_features, predictions, y_test)

    print("\nDone! Plots saved to 'plots/', metrics table saved to 'results/model_comparison.csv'.")


if __name__ == "__main__":
    main()
