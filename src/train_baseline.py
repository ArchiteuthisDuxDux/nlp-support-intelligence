from datasets import load_dataset

from sklearn.feature_extraction.text import TfidfVectorizer

from sklearn.linear_model import LogisticRegression

from sklearn.metrics import accuracy_score, f1_score



dataset = load_dataset("PolyAI/banking77")


X_train = dataset["train"]["text"]
y_train = dataset["train"]["label"]

X_test = dataset["test"]["text"]
y_test = dataset["test"]["label"]


vectorizer = TfidfVectorizer(
    ngram_range = (1, 2),
    min_df = 2,
    max_features = 50_000,
    sublinear_tf = True,
)

X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)


model = LogisticRegression(
    max_iter = 2000,
    class_weight = "balanced",
)

model.fit(X_train_tfidf, y_train)

y_pred = model.predict(X_test_tfidf)


accuracy = accuracy_score(y_test, y_pred)
macro_f1 = f1_score(y_test, y_pred, average = "macro")
weighted_f1 = f1_score(y_test, y_pred, average = "weighted")


print(f"accuracy: {accuracy:.4f}")
print(f"F1 macro: {macro_f1:.4f}")
print(f"F1 weighted: {weighted_f1:.4f}")


from sklearn.metrics import classification_report

label_names = dataset["train"].features["label"].names

report = classification_report(
    y_test,
    y_pred,
    target_names = label_names,
    output_dict = True,
    zero_division = 0,
)

import pandas as pd

report_df = pd.DataFrame(report).T
class_report = report_df.iloc[:77].copy()

class_report = class_report.sort_values(
    "f1-score",
    ascending = True
)

print(
    class_report[
        ["precision", "recall", "f1-score", "support"]
    ].head(15)
)


from sklearn.metrics import confusion_matrix
import numpy as np

worst_classes = class_report.head(10).index.tolist()

worst_ids = [label_names.index(name) for name in worst_classes]

cm = confusion_matrix(
    y_test,
    y_pred,
    labels = worst_ids
)

print("\nworst classes: ")
for i, name in enumerate(worst_classes):
    print(i, name)

print("\nConfusion matrix: ")
print(cm)

for class_name in worst_classes:
    class_id = label_names.index(class_name)

    mask = np.array(y_test) == class_id
    
    true_subset = np.array(y_test)[mask]
    pred_subset = np.array(y_pred)[mask]

    wrong_preds = pred_subset[pred_subset != class_id]

    if len(wrong_preds) == 0:
        continue

    values, counts = np.unique(wrong_preds, return_counts = True)

    order = np.argsort(counts)[::-1]

    print(f"\n{class_name}")

    for idx in order[:5]:
        pred_id = values[idx]
        count = counts[idx]

        print(
            f"-> {label_names[pred_id]}: {count}"
        )


from sklearn.svm import LinearSVC

svm_model = LinearSVC(
    class_weight = "balanced"
)

svm_model.fit(X_train_tfidf, y_train)

svm_pred = svm_model.predict(X_test_tfidf)

svm_accuracy = accuracy_score(y_test, svm_pred)
svm_macro_f1 = f1_score(y_test, svm_pred, average = "macro")
svm_weighted_f1 = f1_score(y_test, svm_pred, average = "weighted")

print("\nLinearSVC")

print(f"\nAccuracy: {svm_accuracy:.4}")
print(f"Macro F1: {svm_macro_f1:.4}")
print(f"Wighted F1: {svm_weighted_f1:.4}")


results = pd.DataFrame([
    {
        "model": "TF-IDF + LogisticRegression",
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
    },
    {
        "model": "TF-IDF + LinearSVC",
        "accuracy": svm_accuracy,
        "macro_f1": svm_macro_f1,
        "weighted_f1": svm_weighted_f1,
    }
])

print(results)

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORTS_DIR = ROOT / "reports"

REPORTS_DIR.mkdir(exist_ok=True)

results.to_csv(
    REPORTS_DIR / "baseline_results.csv",
    index=False
)