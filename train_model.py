import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, r2_score, mean_absolute_error
import joblib
import os

os.makedirs("model", exist_ok=True)

FEATURES = ["Sales", "Quantity", "Discount", "Category", "Sub-Category",
            "Segment", "Region", "Ship Mode"]

cat_cols = ["Category", "Sub-Category", "Segment", "Region", "Ship Mode"]
num_cols = ["Sales", "Quantity", "Discount"]

df = pd.read_csv('data/superstore.csv', encoding='cp1252')


df["is_profitable"] = np.where(df["Profit"] > 0, 1, 0)

X = pd.get_dummies(df[FEATURES], columns=cat_cols)
y_cls = df["is_profitable"]
y_reg = df["Profit"]

X_train, X_test, y_cls_train, y_cls_test = train_test_split(
    X, y_cls, test_size=0.2, random_state=42, stratify=y_cls)
_, _, y_reg_train, y_reg_test = train_test_split(
    X, y_reg, test_size=0.2, random_state=42)

clf = RandomForestClassifier(n_estimators=200, max_depth=15, random_state=42)
clf.fit(X_train, y_cls_train)

reg = RandomForestRegressor(n_estimators=200, max_depth=15, random_state=42)
reg.fit(X_train, y_reg_train)

print("=" * 50)
print("CLASSIFICATION (Profit vs Loss)")
print("=" * 50)
print(classification_report(y_cls_test, clf.predict(X_test),
                            target_names=["Loss", "Profit"]))

print("=" * 50)
print("REGRESSION (Profit Amount)")
print("=" * 50)
preds = reg.predict(X_test)
print(f"R²:      {r2_score(y_reg_test, preds):.4f}")
print(f"MAE:     ${mean_absolute_error(y_reg_test, preds):.2f}")

importances = pd.Series(clf.feature_importances_, index=X.columns)
print("\nTop 10 Feature Importances:")
print(importances.sort_values(ascending=False).head(10))

joblib.dump(clf, "model/classifier.pkl")
joblib.dump(reg, "model/regressor.pkl")
joblib.dump(X.columns.tolist(), "model/feature_names.pkl")

print("\n✅ Models saved to model/")   