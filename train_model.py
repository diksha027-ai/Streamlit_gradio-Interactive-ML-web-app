from __future__ import annotations

import json
import platform
from pathlib import Path

import joblib
import pandas as pd
import seaborn as sns
import sklearn
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

FEATURES = ["pclass", "sex", "age", "fare"]


def main() -> None:
    # Keep only the target and the four inputs used by the web app.
    passengers = sns.load_dataset("titanic")[
        ["survived", "pclass", "sex", "age", "fare"]
    ].dropna().copy()
    passengers["sex"] = passengers["sex"].map({"female": 1, "male": 0})

    X = passengers[FEATURES]
    y = passengers["survived"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = DecisionTreeClassifier(max_depth=4, random_state=42)
    model.fit(X_train, y_train)
    accuracy = accuracy_score(y_test, model.predict(X_test))

    # Save both files beside this script so local and cloud paths match.
    folder = Path(__file__).resolve().parent
    joblib.dump(model, folder / "model.joblib")
    info = {
        "features": FEATURES,
        "rows_used": len(passengers),
        "training_rows": len(X_train),
        "test_rows": len(X_test),
        "test_accuracy": float(accuracy),
        "max_depth": model.max_depth,
        "scikit_learn_version": sklearn.__version__,
        "python_version": platform.python_version(),
    }
    (folder / "model_info.json").write_text(
        json.dumps(info, indent=2) + "\n", encoding="utf-8"
    )

    print(f"Rows: {len(passengers)} (train {len(X_train)}, test {len(X_test)})")
    print(f"Test accuracy: {accuracy:.1%}")
    print(f"Saved model.joblib and model_info.json using scikit-learn {sklearn.__version__}.")


if __name__ == "__main__":
    main()
