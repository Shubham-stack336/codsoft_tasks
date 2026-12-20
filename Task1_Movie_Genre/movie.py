import pandas as pd

folder = "Genre Classification Dataset/"

train = pd.read_csv(
    folder + "train_data.txt",
    sep=" ::: ",
    engine="python",
    names=["id", "title", "genre", "description"],
)

from sklearn.feature_extraction.text import TfidfVectorizer

test = pd.read_csv(
    folder + "test_data_solution.txt",
    sep=" ::: ",
    engine="python",
    names=["id", "title", "genre", "description"],
)
print(test.shape)

# Text ko numbers mein badlo
tfidf = TfidfVectorizer(stop_words="english", max_features=50000)
X_train = tfidf.fit_transform(train["description"])
X_test = tfidf.transform(test["description"])

y_train = train["genre"]
y_test = test["genre"]

print(X_train.shape, X_test.shape)

from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import classification_report, accuracy_score, f1_score

nb = MultinomialNB()
nb.fit(X_train, y_train)

nb_pred = nb.predict(X_test)
print("NAIVE BAYES")
print("Accuracy:", accuracy_score(y_test, nb_pred))
print("Macro F1:", f1_score(y_test, nb_pred, average="macro"))
print(classification_report(y_test, nb_pred, zero_division=0))

from sklearn.svm import LinearSVC

svm = LinearSVC(class_weight="balanced", random_state=42)
svm.fit(X_train, y_train)

svm_pred = svm.predict(X_test)
print("LINEAR SVM")
print("Accuracy:", accuracy_score(y_test, svm_pred))
print("Macro F1:", f1_score(y_test, svm_pred, average="macro"))
print(classification_report(y_test, svm_pred, zero_division=0))


import matplotlib.pyplot as plt

# Har genre ka F1 score
report = classification_report(y_test, svm_pred, output_dict=True, zero_division=0)
genres = sorted(set(y_test))
f1_scores = pd.Series({g: report[g]["f1-score"] for g in genres}).sort_values()

f1_scores.plot(kind="barh", figsize=(8, 9))
plt.title("Linear SVM - F1 score per genre")
plt.xlabel("F1 score")
plt.tight_layout()
plt.savefig("genre_f1_scores.png")
plt.show()

# Live demo: apna plot likho
plot = "A group of friends travel to a haunted house where strange murders begin to happen at night."
print("Predicted genre:", svm.predict(tfidf.transform([plot]))[0])