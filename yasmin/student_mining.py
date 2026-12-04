import pandas as pd
import matplotlib.pyplot as plt
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import cross_val_score
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay

# 1. تحميل
Xtr = pd.read_csv("X_train.csv")
Xte = pd.read_csv("X_test.csv")
ytr = pd.read_csv("y_train.csv").squeeze()
yte = pd.read_csv("y_test.csv").squeeze()

# 2. Dummy
dummy = DummyClassifier(strategy="most_frequent").fit(Xtr, ytr)
dummy_report = classification_report(yte, dummy.predict(Xte), zero_division=0)

# 3. مقارنة الموديلات
models = {
    "Dummy":  DummyClassifier(strategy="most_frequent"),
    "LogReg": LogisticRegression(class_weight="balanced", max_iter=1000),
    "Tree":   DecisionTreeClassifier(class_weight="balanced", max_depth=4, random_state=42),
    "RF":     RandomForestClassifier(class_weight="balanced", random_state=42),
    "KNN":    KNeighborsClassifier(),
}
scores = {}
for name, m in models.items():
    scores[name] = cross_val_score(m, Xtr, ytr, cv=5, scoring="f1_macro").mean()
scores = pd.Series(scores).round(3)

# 4. تدريب الأحسن وتقييمه على Test
model = LogisticRegression(class_weight="balanced", max_iter=1000).fit(Xtr, ytr)
pred = model.predict(Xte)
cm = confusion_matrix(yte, pred)
report = classification_report(yte, pred)

# 5. أهم العوامل
coef = pd.Series(model.coef_[0], index=Xtr.columns).sort_values()

# ========== طباعة في الشاشة + حفظ في ملفات ==========
text = (
    "=== Dummy ===\n" + dummy_report +
    "\n=== F1 macro (Cross-Validation) ===\n" + scores.to_string() +
    "\n\n=== Confusion Matrix (Test) ===\n" + str(cm) +
    "\n\n=== Classification Report (Test) ===\n" + report +
    "\n=== Coefficients ===\n" + coef.round(3).to_string()
)
print(text)

with open("results.txt", "w", encoding="utf-8") as f:
    f.write(text)

scores.to_csv("model_comparison.csv", header=["F1_macro"])   # عدّلت: اسم للعمود
coef.to_csv("coefficients.csv", header=["coefficient"])      # عدّلت: اسم للعمود

# ========== الرسومات (كل رسمة في Figure لوحدها) ==========
fig, ax = plt.subplots()                                      # عدّلت
ConfusionMatrixDisplay(cm, display_labels=["Fail", "Pass"]).plot(ax=ax)
fig.savefig("confusion_matrix.png", dpi=200, bbox_inches="tight")
plt.close(fig)

fig, ax = plt.subplots(figsize=(7, 6))                        # عدّلت
pd.concat([coef.head(8), coef.tail(8)]).plot.barh(ax=ax)
ax.set_title("Top factors")
fig.savefig("top_factors.png", dpi=200, bbox_inches="tight")
plt.close(fig)