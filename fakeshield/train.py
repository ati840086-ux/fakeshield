"""Train the Random Forest and save the model + metrics.

Run:  python -m fakeshield.train
"""
import json
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, confusion_matrix
from sklearn.model_selection import train_test_split

from .features import FEATURES, add_ratio

# Decision threshold on P(fake). Raised above 0.5 to reduce false alarms on
# genuine private accounts (user-testing feedback, Week 12-14).
THRESHOLD = 0.60


def main(csv="data/profiles.csv", out="models/fakeshield.joblib"):
    df = add_ratio(pd.read_csv(csv))
    X, y = df[FEATURES], df["is_fake"]
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

    model = RandomForestClassifier(n_estimators=300, max_depth=10, random_state=42, n_jobs=-1)
    model.fit(Xtr, ytr)

    pred = (model.predict_proba(Xte)[:, 1] >= THRESHOLD).astype(int)
    metrics = {
        "accuracy": accuracy_score(yte, pred),
        "precision": precision_score(yte, pred),
        "recall": recall_score(yte, pred),
        "confusion_matrix": confusion_matrix(yte, pred).tolist(),
        "threshold": THRESHOLD,
        "n_train": len(Xtr), "n_test": len(Xte),
    }
    medians = df[df.is_fake == 0][FEATURES].median().to_dict()
    joblib.dump({"model": model, "medians": medians, "threshold": THRESHOLD}, out)
    with open("models/metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
