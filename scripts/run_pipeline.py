import json
import sys
from pathlib import Path

import joblib
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import load_iris_data, split_and_scale
from src.models import evaluate_model, make_decision_tree, make_mlp
from src.visualization import (
    save_confusion_matrix,
    save_eda_pairplot,
    save_loss_curve,
    save_model_comparison,
    save_tree_plot,
)

MODELS_DIR = ROOT / "models"
OUTPUTS_DIR = ROOT / "outputs"


def main():
    MODELS_DIR.mkdir(exist_ok=True)
    OUTPUTS_DIR.mkdir(exist_ok=True)

    X, y, feature_names, target_names, df = load_iris_data()
    save_eda_pairplot(df, OUTPUTS_DIR / "eda_pairplot.png")

    (
        X_train,
        X_test,
        y_train,
        y_test,
        X_train_scaled,
        X_test_scaled,
        scaler,
    ) = split_and_scale(X, y)

    dt = make_decision_tree()
    dt.fit(X_train, y_train)
    dt_metrics = evaluate_model(dt, X_test, y_test, target_names)
    dt_cv = cross_val_score(make_decision_tree(), X_train, y_train, cv=5)

    mlp = make_mlp()
    mlp.fit(X_train_scaled, y_train)
    mlp_metrics = evaluate_model(mlp, X_test_scaled, y_test, target_names)
    mlp_cv = cross_val_score(
        make_pipeline(StandardScaler(), make_mlp()), X_train, y_train, cv=5
    )

    joblib.dump(
        {"model": dt, "feature_names": feature_names, "target_names": target_names},
        MODELS_DIR / "decision_tree.joblib",
    )
    joblib.dump(
        {
            "model": mlp,
            "scaler": scaler,
            "feature_names": feature_names,
            "target_names": target_names,
        },
        MODELS_DIR / "mlp.joblib",
    )

    save_tree_plot(dt, feature_names, target_names, OUTPUTS_DIR / "decision_tree.png")
    save_confusion_matrix(
        dt_metrics["confusion_matrix"],
        target_names,
        "Decision Tree Confusion Matrix",
        OUTPUTS_DIR / "confusion_matrix_dt.png",
    )
    save_confusion_matrix(
        mlp_metrics["confusion_matrix"],
        target_names,
        "MLP Confusion Matrix",
        OUTPUTS_DIR / "confusion_matrix_mlp.png",
    )
    save_loss_curve(mlp.loss_curve_, OUTPUTS_DIR / "mlp_loss_curve.png")

    summary = {}
    for name, metrics in [("decision_tree", dt_metrics), ("mlp", mlp_metrics)]:
        summary[name] = {
            k: v
            for k, v in metrics.items()
            if k not in ("y_pred", "report")
        }

    summary["decision_tree"]["cv_accuracy_mean"] = float(dt_cv.mean())
    summary["decision_tree"]["cv_accuracy_std"] = float(dt_cv.std())
    summary["decision_tree"]["feature_importances"] = {
        feature: float(imp)
        for feature, imp in zip(feature_names, dt.feature_importances_)
    }
    summary["mlp"]["cv_accuracy_mean"] = float(mlp_cv.mean())
    summary["mlp"]["cv_accuracy_std"] = float(mlp_cv.std())
    summary["mlp"]["n_iter"] = int(mlp.n_iter_)
    summary["mlp"]["final_loss"] = float(mlp.loss_curve_[-1])

    (OUTPUTS_DIR / "metrics.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False)
    )
    report_text = (
        f"Decision Tree\n{'=' * 60}\n{dt_metrics['report']}\n"
        f"MLP\n{'=' * 60}\n{mlp_metrics['report']}"
    )
    (OUTPUTS_DIR / "classification_report.txt").write_text(report_text)

    save_model_comparison(summary, OUTPUTS_DIR / "model_comparison.png")

    for name, result in summary.items():
        print(
            f"[{name}] test_accuracy={result['accuracy']:.4f} "
            f"f1={result['f1_weighted']:.4f} "
            f"cv_accuracy={result['cv_accuracy_mean']:.4f} +/- {result['cv_accuracy_std']:.4f}"
        )
    print(f"n_iter={mlp.n_iter_} final_loss={mlp.loss_curve_[-1]:.4f}")
    print(f"outputs saved to {OUTPUTS_DIR}")


if __name__ == "__main__":
    main()
