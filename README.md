# Bank Customer Churn Prediction

## About the project

In this project, I wanted to understand why customers leave a bank and see how well machine learning can predict customer churn. I used a public dataset from Kaggle with information about 10,000 bank customers from France, Germany and Spain.

My goal was not just to train a model with high accuracy. I also wanted to compare different algorithms, understand their mistakes and find out which customer characteristics are useful for predicting churn.

## Dataset

I used the [Churn Modelling dataset from Kaggle](https://www.kaggle.com/datasets/shrutimechlearn/churn-modelling).

The main columns are:

| Column | Meaning |
|---|---|
| `CreditScore` | Credit score |
| `Geography` | Customer's country |
| `Gender` | Customer's gender |
| `Age` | Customer's age |
| `Tenure` | Number of years with the bank |
| `Balance` | Account balance |
| `NumOfProducts` | Number of bank products used |
| `HasCrCard` | Whether the customer has a credit card |
| `IsActiveMember` | Whether the customer is active |
| `EstimatedSalary` | Estimated salary |
| `Exited` | Target: 1 if the customer left, 0 if they stayed |

I removed `RowNumber`, `CustomerId` and `Surname` before training because I did not want the models to rely on row numbers, customer identifiers or surnames.

## How I worked with the data

### 1. Exploratory data analysis (EDA)

First, I checked the size of the dataset, data types, missing values and basic statistics. Then I looked at how many customers left the bank and compared churn rates across different customer groups.

About 20.4% of customers in this dataset left the bank. This is important because the two classes are not balanced.

![Class balance](plots/01_class_balance.png)

I also compared the distributions of age, balance and other features, and used a correlation matrix to see how the numerical variables are related.

### 2. Data preparation

Before training, I prepared the data in several steps:

- Removed the columns that I decided not to use as features.
- Converted `Gender` to 0 and 1 and used one-hot encoding for `Geography`.
- Separated the features (`X`) from the target variable (`y`).
- Split the data into 80% for training and 20% for testing using `stratify=y` to keep a similar class ratio in both sets.
- Scaled the numerical features using `StandardScaler`. I fitted the scaler only on the training data, then used it to transform the test data so that information from the test set would not affect scaling.

### 3. Model training

I trained three models to compare a simple approach with more complex ones:

| Model | Why I used it |
|---|---|
| Logistic Regression | A simple baseline for binary classification. |
| Random Forest | To capture more complex relationships using multiple decision trees. |
| XGBoost | To compare Random Forest with a gradient boosting model. |

Since fewer customers left than stayed, I used `class_weight='balanced'` for Logistic Regression and Random Forest. For XGBoost, I calculated `scale_pos_weight` from the class counts in the training set. The idea was to give more weight to the minority class instead of focusing only on overall accuracy.

## Results

I evaluated the models on the test set of 2,000 customers using Accuracy, Precision, Recall, F1-score and ROC-AUC.

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 0.714 | 0.387 | **0.700** | 0.499 | 0.777 |
| Random Forest | **0.838** | **0.595** | 0.636 | **0.615** | **0.863** |
| XGBoost | 0.808 | 0.521 | **0.700** | 0.597 | 0.854 |

![Model comparison](plots/06_metrics_comparison.png)

![ROC curves](plots/07_roc_curves.png)

Based on these results, I would choose **Random Forest** for this comparison. It has the highest F1-score (0.615), ROC-AUC (0.863) and accuracy (83.8%). XGBoost detects a larger share of customers who actually leave (recall of 0.700), but its precision is lower. Logistic Regression has the same recall as XGBoost at the reported precision of the metrics, but more of its positive predictions are incorrect.

Accuracy alone is not enough here. If a model always predicts that customers will stay, it can already achieve about 80% accuracy because of the class imbalance. That is why I also looked at recall, F1 and ROC-AUC.

![Confusion matrices](plots/08_confusion_matrices.png)

## What I learned from the data

I used feature importance from Random Forest and XGBoost, and inspected the coefficients of Logistic Regression to understand which features the models relied on.

![Feature importance](plots/09_feature_importance.png)

Some interesting patterns in the dataset were:

- **Age:** customers who left were around 45 years old on average, compared with about 37 for those who stayed.
- **Number of products:** customers with two products had a relatively low churn rate (about 8%). Customers with three or four products had much higher churn rates (about 83–100%).
- **Activity:** inactive customers left more often than active customers (about 27% vs 14%).
- **Country:** the churn rate in Germany was around 32%, compared with about 16% in France and Spain.
- **Balance:** customers who left had higher account balances on average.

These are patterns in the dataset, not proof that any of these characteristics directly causes churn.

## Conclusion

This project helped me understand the main stages of a machine learning task, from exploring the data to evaluating and comparing models. I also learned why choosing the right metric matters, especially when the classes are imbalanced.

From a business perspective, I would investigate churn among older and inactive customers, customers with higher balances and customers with several bank products. These groups may be useful starting points for retention campaigns, but the effectiveness of any campaign would need to be tested.

If I continue this project, I would like to add cross-validation and explore different classification thresholds to see whether I can improve the balance between precision and recall. The current comparison uses a single train/test split.

## Project structure

```text
├── churn_prediction.py
├── data/
│   └── Churn_Modelling.csv
├── plots/
├── results/
│   └── model_comparison.csv
├── requirements.txt
└── README.md
```

## Tools I used

Python, pandas, matplotlib, seaborn, scikit-learn and XGBoost.
