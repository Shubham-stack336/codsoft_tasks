import pandas as pd


df = pd.read_csv("Churn_Modelling.csv")


df = df.drop(columns=["RowNumber", "CustomerId", "Surname"])

print(df.head())
print(df.shape)


df = pd.get_dummies(df, columns=["Geography", "Gender"], drop_first=True)

print(df.head())
print(df.columns)

from sklearn.model_selection import train_test_split


X = df.drop(columns=["Exited"])
y = df["Exited"]


X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(X_train.shape, X_test.shape)

from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report


scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)


lr = LogisticRegression(class_weight="balanced", max_iter=1000)
lr.fit(X_train_scaled, y_train)


lr_pred = lr.predict(X_test_scaled)
print(classification_report(y_test, lr_pred))

from sklearn.ensemble import RandomForestClassifier

rf = RandomForestClassifier(
    n_estimators=200, max_depth=10, class_weight="balanced", random_state=42
)
rf.fit(X_train, y_train)

rf_pred = rf.predict(X_test)
print("RANDOM FOREST")
print(classification_report(y_test, rf_pred))

from sklearn.ensemble import GradientBoostingClassifier

gb = GradientBoostingClassifier(random_state=42)
gb.fit(X_train, y_train)

gb_pred = gb.predict(X_test)
print("GRADIENT BOOSTING")
print(classification_report(y_test, gb_pred))

import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay


ConfusionMatrixDisplay.from_estimator(rf, X_test, y_test)
plt.title("Random Forest - Confusion Matrix")
plt.savefig("confusion_matrix.png")
plt.show()


importance = pd.Series(rf.feature_importances_, index=X.columns).sort_values()
importance.plot(kind="barh")
plt.title("Feature Importance")
plt.tight_layout()
plt.savefig("feature_importance.png")
plt.show()