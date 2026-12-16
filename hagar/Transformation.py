import pandas as pd

X = pd.read_csv("student_portuguese_selected.csv")
g3 = pd.read_csv("student_portuguese_G3.csv")["G3_por"]

print("X:", X.shape)
print("g3:", g3.shape)
y = (g3 >= 10).astype(int)
print(y.value_counts())
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42)

print(X_train.shape, X_test.shape)

cat_cols = X.select_dtypes(include="object").columns.tolist()
num_cols = [c for c in X.columns if c not in cat_cols]
print("cat:", len(cat_cols))
print("num:", len(num_cols))

X_train = pd.get_dummies(X_train, columns=cat_cols, drop_first=True, dtype=int)
X_test = pd.get_dummies(X_test, columns=cat_cols, drop_first=True, dtype=int)
X_test = X_test.reindex(columns=X_train.columns, fill_value=0)

print(X_train.shape, X_test.shape)
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()
X_train[num_cols] = scaler.fit_transform(X_train[num_cols])
X_test[num_cols] = scaler.transform(X_test[num_cols])

print(X_train[num_cols].mean().round(2).head())
print(X_train.shape, X_test.shape)
X_train.to_csv("X_train.csv", index=False)
X_test.to_csv("X_test.csv", index=False)
y_train.to_csv("y_train.csv", index=False)
y_test.to_csv("y_test.csv", index=False)

import os
print(sorted(f for f in os.listdir() if f.endswith(".csv"))) 