from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.neural_network import MLPClassifier
from sklearn.tree import DecisionTreeClassifier


def make_decision_tree(random_state=42, max_depth=3):
    return DecisionTreeClassifier(max_depth=max_depth, random_state=random_state)


def make_mlp(random_state=42):
    return MLPClassifier(
        hidden_layer_sizes=(16, 8),
        activation="relu",
        solver="adam",
        alpha=1e-4,
        learning_rate_init=0.01,
        max_iter=1000,
        random_state=random_state,
    )


def evaluate_model(model, X_test, y_test, target_names):
    y_pred = model.predict(X_test)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_test, y_pred, average="weighted", zero_division=0
    )
    return {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision_weighted": float(precision),
        "recall_weighted": float(recall),
        "f1_weighted": float(f1),
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
        "report": classification_report(y_test, y_pred, target_names=target_names, digits=4),
        "y_pred": y_pred,
    }
