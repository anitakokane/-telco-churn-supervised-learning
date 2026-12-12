# Customer Churn Prediction: Supervised Learning

This project predicts whether a telecom customer will churn (leave the service), using the IBM Telco Customer Churn dataset. I built and compared four classification models (KNN, Naive Bayes, SVM and Decision Tree), handled the class imbalance, and saved the best model as a pipeline.

## Video

Project walkthrough (face + screen): **[https://drive.google.com/file/d/1W-ejeGOEPyVyNuQS5tki7UYaruFi-eKS/view?usp=sharing]**

## Dataset

- IBM Telco Customer Churn dataset: https://www.kaggle.com/datasets/blastchar/telco-customer-churn
- 7,043 customers and 21 columns (demographics, services, contract, billing and churn)
- Target column: `Churn` (Yes = churned, No = retained)
- About 26.5% of customers churned, so the data is imbalanced

## What I did

1. Answered the theory questions on churn, the confusion matrix, class imbalance, the four algorithms and Precision vs Recall.
2. Loaded the data, fixed the `TotalCharges` column (11 blank values from new customers with zero tenure) and explored the data with plots.
3. Preprocessed the data: dropped `customerID`, created `tenure_group`, `num_services` and `AutoPay`, encoded the categorical columns and scaled the numeric columns.
4. Split the data 80/20 and applied SMOTE on the training set only.
5. Built and tuned KNN, Naive Bayes, SVM and Decision Tree, and compared them using Recall, Precision, F1, ROC-AUC and training time.
6. Studied the customers the model missed (False Negatives).
7. Saved the final model in a pipeline with joblib.

## Result

The Decision Tree (max depth 6, `class_weight='balanced'`) gave the highest Recall for the churn class (about 0.84), so I recommend it. It is fast and easy to explain. More details are in `summary_report.md`.

## Files

| File | What it is |
|---|---|
| `Practical_test.ipynb` | The full notebook with all outputs |
| `churn_model.pkl` | The saved pipeline (scaling + Decision Tree) |
| `summary_report.md` | Short report of the project |
| `requirements.txt` | Python libraries needed |
| `README.md` | This file |

## How to run

1. Clone this repository and install the libraries:
   ```
   pip install -r requirements.txt
   ```
2. Download `WA_Fn-UseC_-Telco-Customer-Churn.csv` from the Kaggle link above.
3. Open `CustomerChurn_SupervisedLearning.ipynb` in Jupyter or Google Colab.
4. Change the file path in the data loading cell to where your CSV is saved. The notebook uses `/content/WA_Fn-UseC_-Telco-Customer-Churn.csv`.
5. Run all the cells from top to bottom.

## Using the saved model

```python
import joblib

model = joblib.load("churn_model.pkl")
probability = model.predict_proba(customers)[:, 1]   # churn probability
label = model.predict(customers)                     # 1 = churn, 0 = no churn
```

`customers` must be a DataFrame with the same encoded columns used for training (the same columns as `x_train` in the notebook), with the numeric columns in their original, unscaled values. The scaling is done inside the pipeline.

