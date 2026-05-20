import numpy as np
import pandas as pd
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)


# ─────────────────────────────────────────────
# 1. KNN — K-Nearest Neighbor
# ─────────────────────────────────────────────

def train_knn(X_train, y_train, k=5):
    """
    Trains a K-Nearest Neighbor classifier.
    - k: number of neighbors (adjustable via UI slider)
    Returns the trained model.
    """
    model = KNeighborsClassifier(n_neighbors=k, metric="euclidean")
    model.fit(X_train, y_train)
    return model


# ─────────────────────────────────────────────
# 2. SVM — Support Vector Machine
# ─────────────────────────────────────────────

def train_svm(X_train, y_train):
    """
    Trains a Support Vector Machine classifier.
    - kernel: RBF (Radial Basis Function) — works well for non-linear data
    - probability=True: needed to support predict_proba if ever used
    Returns the trained model.
    """
    model = SVC(kernel="rbf", C=1.0, gamma="scale", probability=True, random_state=42)
    model.fit(X_train, y_train)
    return model


# ─────────────────────────────────────────────
# 3. ANN — Artificial Neural Network
# ─────────────────────────────────────────────

def train_ann(X_train, y_train):
    """
    Trains a Multi-Layer Perceptron (ANN) classifier.
    Architecture:
    - Input layer: automatically sized to number of features
    - Hidden layer 1: 64 neurons
    - Hidden layer 2: 32 neurons
    - Output layer: automatically sized to number of classes
    - Activation: ReLU
    - Optimizer: Adam
    - Max iterations: 500 (increased to ensure convergence)
    Returns the trained model.
    """
    model = MLPClassifier(
        hidden_layer_sizes=(64, 32),
        activation="relu",
        solver="adam",
        max_iter=500,
        random_state=42,
        early_stopping=True,       # stops early if validation score stops improving
        validation_fraction=0.1,   # uses 10% of training data for early stopping
        n_iter_no_change=15,       # patience: 15 iterations with no improvement
    )
    model.fit(X_train, y_train)
    return model


# ─────────────────────────────────────────────
# 4. EVALUATE MODEL
# ─────────────────────────────────────────────

def evaluate_model(model, X_test, y_test, model_name="Model"):
    """
    Evaluates a trained model on test data.
    Returns a dictionary containing:
    - accuracy, precision, recall, f1 (all weighted averages)
    - confusion matrix (as numpy array)
    - classification report (as string)
    - model name
    - predictions array
    """
    y_pred = model.predict(X_test)

    results = {
        "model_name": model_name,
        "accuracy": round(accuracy_score(y_test, y_pred) * 100, 2),
        "precision": round(precision_score(y_test, y_pred, average="weighted", zero_division=0) * 100, 2),
        "recall": round(recall_score(y_test, y_pred, average="weighted", zero_division=0) * 100, 2),
        "f1_score": round(f1_score(y_test, y_pred, average="weighted", zero_division=0) * 100, 2),
        "confusion_matrix": confusion_matrix(y_test, y_pred),
        "classification_report": classification_report(y_test, y_pred, zero_division=0),
        "y_pred": y_pred,
        "y_test": y_test,
    }

    return results


# ─────────────────────────────────────────────
# 5. TRAIN AND EVALUATE ALL MODELS
# ─────────────────────────────────────────────

def train_all_models(X_train, X_test, y_train, y_test, k=5):
    """
    Trains and evaluates KNN, SVM, and ANN on the same dataset.
    Returns:
    - trained_models: dict of model name → fitted model object
    - all_results: dict of model name → evaluation metrics dict
    """
    trained_models = {}
    all_results = {}

    # ── KNN ──
    knn_model = train_knn(X_train, y_train, k=k)
    trained_models["KNN"] = knn_model
    all_results["KNN"] = evaluate_model(knn_model, X_test, y_test, model_name="KNN")

    # ── SVM ──
    svm_model = train_svm(X_train, y_train)
    trained_models["SVM"] = svm_model
    all_results["SVM"] = evaluate_model(svm_model, X_test, y_test, model_name="SVM")

    # ── ANN ──
    ann_model = train_ann(X_train, y_train)
    trained_models["ANN"] = ann_model
    all_results["ANN"] = evaluate_model(ann_model, X_test, y_test, model_name="ANN")

    return trained_models, all_results


# ─────────────────────────────────────────────
# 6. COMPARISON SUMMARY TABLE
# ─────────────────────────────────────────────

def get_comparison_df(all_results):
    """
    Builds a clean Pandas DataFrame comparing all 3 models
    across Accuracy, Precision, Recall, and F1-Score.
    Used for displaying the comparison table and bar chart in the UI.
    """
    rows = []
    for model_name, metrics in all_results.items():
        rows.append({
            "Model": model_name,
            "Accuracy (%)": metrics["accuracy"],
            "Precision (%)": metrics["precision"],
            "Recall (%)": metrics["recall"],
            "F1-Score (%)": metrics["f1_score"],
        })

    comparison_df = pd.DataFrame(rows).set_index("Model")
    return comparison_df


# ─────────────────────────────────────────────
# 7. BEST MODEL SELECTOR
# ─────────────────────────────────────────────

def get_best_model(all_results):
    """
    Identifies the best performing model based on F1-Score.
    Returns the name and metrics of the best model.
    """
    best_name = max(all_results, key=lambda m: all_results[m]["f1_score"])
    best_metrics = all_results[best_name]
    return best_name, best_metrics