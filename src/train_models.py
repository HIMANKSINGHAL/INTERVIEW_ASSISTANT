"""
train_models.py
-----------------
Trains SEVERAL ML algorithms on the same feature set to predict the answer
quality label (Poor / Average / Good / Excellent), compares their accuracy,
F1-score, and picks the best one to use in the deployed app.

Algorithms compared:
  - Logistic Regression
  - Random Forest
  - Support Vector Machine (SVM)
  - Naive Bayes
  - K-Nearest Neighbors
  - XGBoost

Outputs:
  - models/model_comparison.csv   (accuracy/F1 table for the app + report)
  - models/best_model.pkl         (the winning trained model)
  - models/label_encoder.pkl      (to decode predictions back to text labels)
"""

import pandas as pd
import numpy as np
import pickle
import time

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from xgboost import XGBClassifier

FEATURE_COLS = ["tfidf_cosine_sim", "jaccard_sim", "keyword_overlap", "length_ratio", "word_count"]


def load_data():
    df = pd.read_csv("/home/claude/exam_project/data/features.csv")
    X = df[FEATURE_COLS].values
    y = df["label"].values
    return X, y


def get_models():
    return {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=200, random_state=42),
        "SVM": SVC(kernel="rbf", probability=True, random_state=42),
        "Naive Bayes": GaussianNB(),
        "KNN": KNeighborsClassifier(n_neighbors=7),
        "XGBoost": XGBClassifier(
            n_estimators=200, max_depth=5, learning_rate=0.1,
            eval_metric="mlogloss", random_state=42
        ),
    }


def train_and_compare():
    X, y = load_data()

    le = LabelEncoder()
    y_enc = le.fit_transform(y)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y_enc, test_size=0.2, random_state=42, stratify=y_enc
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    results = []
    trained_models = {}

    for name, model in get_models().items():
        start = time.time()
        model.fit(X_train_scaled, y_train)
        train_time = time.time() - start

        preds = model.predict(X_test_scaled)

        acc = accuracy_score(y_test, preds)
        f1 = f1_score(y_test, preds, average="weighted")
        precision = precision_score(y_test, preds, average="weighted", zero_division=0)
        recall = recall_score(y_test, preds, average="weighted")

        results.append({
            "Model": name,
            "Accuracy": round(acc * 100, 2),
            "F1_Score": round(f1 * 100, 2),
            "Precision": round(precision * 100, 2),
            "Recall": round(recall * 100, 2),
            "Train_Time_sec": round(train_time, 3),
        })
        trained_models[name] = model
        print(f"{name:22s} | Accuracy: {acc*100:6.2f}%  | F1: {f1*100:6.2f}%  | Time: {train_time:.3f}s")

    results_df = pd.DataFrame(results).sort_values("Accuracy", ascending=False).reset_index(drop=True)

    best_model_name = results_df.iloc[0]["Model"]
    best_model = trained_models[best_model_name]

    print("\n" + "=" * 55)
    print(f"BEST MODEL: {best_model_name} ({results_df.iloc[0]['Accuracy']}% accuracy)")
    print("=" * 55)

    # Save everything needed for deployment
    results_df.to_csv("/home/claude/exam_project/models/model_comparison.csv", index=False)

    with open("/home/claude/exam_project/models/best_model.pkl", "wb") as f:
        pickle.dump(best_model, f)
    with open("/home/claude/exam_project/models/label_encoder.pkl", "wb") as f:
        pickle.dump(le, f)
    with open("/home/claude/exam_project/models/scaler.pkl", "wb") as f:
        pickle.dump(scaler, f)
    with open("/home/claude/exam_project/models/best_model_name.txt", "w") as f:
        f.write(best_model_name)

    return results_df, best_model_name


if __name__ == "__main__":
    results_df, best_model_name = train_and_compare()
    print("\nFull comparison table:")
    print(results_df.to_string(index=False))
