# Customer Churn Prediction (CodSoft ML Internship, Task 3)

Predicts whether a bank customer will leave, using customer details and account activity.

## Dataset
`Churn_Modelling.csv`: 10,000 customers, 14 columns, no missing values.
Target column: `Exited` (1 = left, 0 = stayed). About 20% of customers left, so the data is imbalanced.

## Steps
1. Dropped `RowNumber`, `CustomerId` and `Surname`.
2. Encoded `Geography` and `Gender` with `get_dummies`.
3. 80/20 stratified train-test split.
4. Trained and compared three models.

## Results (churn class, test set)

| Model | Precision | Recall | F1 | Accuracy |
|---|---|---|---|---|
| Logistic Regression | 0.39 | 0.70 | 0.50 | 0.71 |
| Random Forest | 0.56 | 0.72 | 0.63 | 0.83 |
| Gradient Boosting | 0.79 | 0.49 | 0.60 | 0.87 |

Random Forest was chosen: it had the best recall and F1 for churned customers.
Gradient Boosting had higher accuracy but missed about half of them.

## Graphs
![Confusion Matrix](confusion_matrix.png)
![Feature Importance](feature_importance.png)

## How to run
```bash
pip install pandas scikit-learn matplotlib
python churn.py
```