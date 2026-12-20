# Spam SMS Detection (CodSoft ML Internship, Task 4)

Classifies SMS messages as spam or legitimate (ham) using TF-IDF and classical ML models.

## Dataset
SMS spam dataset (`spam.csv`): 5,572 messages, of which 4,825 are ham and 747 are spam (imbalanced).
The data was split into 4,457 messages for training and 1,115 for testing.

## Steps
1. Loaded the CSV and kept the label and message columns.
2. Converted message text to numbers with TF-IDF.
3. Trained a baseline model, then compared Naive Bayes, Logistic Regression and SVM.
4. Trained the final SVM model and evaluated it on the test set.
5. Added a small interactive prompt: type a message and the model says spam or ham.

## Results (test set)

| Model | Accuracy | Spam precision | Spam recall |
|---|---|---|---|
| Baseline | 0.97 | 1.00 | 0.77 |
| Final SVM | 0.98 | 0.98 | 0.91 |

The baseline missed 35 of 149 spam messages. The final SVM caught 135 of 149 and wrongly flagged only 3 normal messages.

Confusion matrix of the final SVM (rows: actual ham, spam; columns: predicted ham, spam):

    [[963   3]
     [ 14 135]]

## How to run

    pip install pandas scikit-learn
    python main.py

Keep `spam.csv` in the same folder as `main.py`.
