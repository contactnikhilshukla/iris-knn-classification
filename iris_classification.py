"""
DecodeLabs | Artificial Intelligence | Project 2
Data Classification Using AI  (Iris + K-Nearest Neighbors)

Pipeline (IPO framework):
    INPUT    -> load Iris dataset, explore it, scale features
    PROCESS  -> shuffled 80/20 train-test split, tune K, train KNN
    OUTPUT   -> accuracy, confusion matrix, precision / recall / F1,
                plus a prediction on brand-new flowers

Run:
    pip install scikit-learn matplotlib pandas
    python iris_classification.py
"""

import matplotlib

matplotlib.use("Agg")  # save plots to files; works without a display
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

RANDOM_STATE = 42


# ---------------------------------------------------------------------------
# PHASE 1: INPUT - load and understand the dataset
# ---------------------------------------------------------------------------
def load_and_explore():
    iris = load_iris(as_frame=True)
    df = iris.frame.copy()
    df["species"] = df["target"].map(dict(enumerate(iris.target_names)))

    print("=" * 60)
    print("PHASE 1: INPUT - DATASET OVERVIEW")
    print("=" * 60)
    print(f"Samples   : {df.shape[0]}")
    print(f"Features  : {len(iris.feature_names)} -> {iris.feature_names}")
    print(f"Classes   : {[str(n) for n in iris.target_names]}")
    print(f"Missing   : {int(df.isna().sum().sum())} values")
    print("\nFirst 5 rows:")
    print(df.head().to_string(index=False))
    print("\nClass balance:")
    print(df["species"].value_counts().to_string())
    print("\nFeature statistics:")
    print(df[iris.feature_names].describe().round(2).to_string())
    return iris, df


# ---------------------------------------------------------------------------
# PHASE 2: PROCESS - split, scale, tune K, train
# ---------------------------------------------------------------------------
def split_and_scale(iris):
    X, y = iris.data.values, iris.target.values

    # shuffle=True removes order bias; stratify keeps class ratios equal
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, shuffle=True, stratify=y, random_state=RANDOM_STATE
    )

    # Fit the scaler on TRAIN only, then apply to test (prevents data leakage)
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    print("\n" + "=" * 60)
    print("PHASE 2: PROCESS - SPLIT & SCALE")
    print("=" * 60)
    print(f"Training set : {len(X_train)} samples (80%)")
    print(f"Testing set  : {len(X_test)} samples (20%)")
    print(f"Scaled train mean ~ {X_train_s.mean():.2f}, std ~ {X_train_s.std():.2f}")
    return X_train_s, X_test_s, y_train, y_test, scaler


def tune_k(X_train, y_train, k_range=range(1, 26)):
    """Pick K using 5-fold cross-validation on the TRAINING data only,
    so the test set stays locked until final validation."""
    errors = []
    for k in k_range:
        scores = cross_val_score(
            KNeighborsClassifier(n_neighbors=k), X_train, y_train, cv=5
        )
        errors.append(1 - scores.mean())

    best_error = min(errors)
    # ties -> pick the larger (smoother) K
    best_k = max(k for k, e in zip(k_range, errors) if abs(e - best_error) < 1e-12)

    plt.figure(figsize=(7, 4))
    plt.plot(list(k_range), errors, marker="o", color="#0b3d6e")
    plt.axvline(best_k, color="#e8591a", linestyle="--", label=f"Chosen K = {best_k}")
    plt.xlabel("K value")
    plt.ylabel("Cross-validated error rate")
    plt.title("Choosing K (the elbow)")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig("k_tuning.png", dpi=150)
    plt.close()

    print(f"\nBest K found: {best_k} (CV error {best_error:.3f}) -> saved k_tuning.png")
    return best_k


def train_model(X_train, y_train, k):
    model = KNeighborsClassifier(n_neighbors=k)  # INSTANTIATE
    model.fit(X_train, y_train)                  # FIT
    return model


# ---------------------------------------------------------------------------
# PHASE 3: OUTPUT - validate the model
# ---------------------------------------------------------------------------
def evaluate(model, X_test, y_test, class_names):
    predictions = model.predict(X_test)          # PREDICT

    print("\n" + "=" * 60)
    print("PHASE 3: OUTPUT - MODEL VALIDATION")
    print("=" * 60)
    print(f"Accuracy       : {accuracy_score(y_test, predictions):.2%}")
    print(f"F1 (macro avg) : {f1_score(y_test, predictions, average='macro'):.3f}")

    print("\nConfusion Matrix (rows = actual, columns = predicted):")
    cm = confusion_matrix(y_test, predictions)
    print(pd.DataFrame(cm, index=class_names, columns=class_names).to_string())

    print("\nClassification Report (precision / recall / F1):")
    print(classification_report(y_test, predictions, target_names=class_names))

    ConfusionMatrixDisplay(cm, display_labels=class_names).plot(cmap="Blues")
    plt.title("Confusion Matrix - KNN on Iris")
    plt.tight_layout()
    plt.savefig("confusion_matrix.png", dpi=150)
    plt.close()
    print("Saved confusion_matrix.png")


def predict_new_flowers(model, scaler, class_names):
    """Test the model on completely new, unseen measurements (cm)."""
    new_flowers = pd.DataFrame(
        [
            [5.0, 3.4, 1.5, 0.2],  # looks like setosa
            [6.0, 2.8, 4.3, 1.3],  # looks like versicolor
            [6.9, 3.1, 5.8, 2.1],  # looks like virginica
        ],
        columns=[
            "sepal length (cm)",
            "sepal width (cm)",
            "petal length (cm)",
            "petal width (cm)",
        ],
    )
    preds = model.predict(scaler.transform(new_flowers.values))

    print("\n" + "=" * 60)
    print("BONUS: PREDICTIONS ON NEW, UNSEEN FLOWERS")
    print("=" * 60)
    for row, pred in zip(new_flowers.values, preds):
        print(f"{row.tolist()} -> {class_names[pred]}")


def main():
    iris, _ = load_and_explore()
    X_train, X_test, y_train, y_test, scaler = split_and_scale(iris)
    best_k = tune_k(X_train, y_train)
    model = train_model(X_train, y_train, best_k)
    evaluate(model, X_test, y_test, list(iris.target_names))
    predict_new_flowers(model, scaler, list(iris.target_names))


if __name__ == "__main__":
    main()
