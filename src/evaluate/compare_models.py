"""Evaluate all trained spam classification models with 5-Fold CV, build Soft Voting Ensemble,
select the best model strictly via CV (no test snooping), and evaluate generalization on Test.
"""

from __future__ import annotations

import json
import pickle
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import VotingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline

PROJECT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_DIR / "data" / "processed"
MODELS_DIR = PROJECT_DIR / "models"
RESULTS_DIR = PROJECT_DIR / "results"
FIGURES_DIR = PROJECT_DIR / "reports" / "figures"

TFIDF_PARAMS = dict(stop_words="english", max_features=20000, ngram_range=(1, 2))

MODEL_SPECS = [
    {
        "key": "voting_ensemble",
        "name": "Soft Voting Ensemble (LR+SVM+NB)",
        "filename": "voting_ensemble.pkl",
        "cv_n_jobs": 1,
    },
    {
        "key": "logistic_regression",
        "name": "Logistic Regression",
        "filename": "logistic_regression_spam_pipeline.pkl",
        "cv_n_jobs": 1,
    },
    {
        "key": "svm",
        "name": "SVM (LinearSVC + Calibrated)",
        "filename": "svm_spam_pipeline.pkl",
        "cv_n_jobs": 1,
    },
    {
        "key": "naive_bayes",
        "name": "Multinomial Naive Bayes",
        "filename": "naive_bayes.pkl",
        "cv_n_jobs": 1,
    },
    {
        "key": "decision_tree",
        "name": "Decision Tree",
        "filename": "decision_tree.pkl",
        "cv_n_jobs": 1,
    },
    {
        "key": "random_forest",
        "name": "Random Forest",
        "filename": "random_forest.pkl",
        "cv_n_jobs": 1,
    },
]


def load_train_data() -> tuple[pd.Series, pd.Series]:
    train_path = DATA_DIR / "train.csv"
    if not train_path.is_file():
        raise FileNotFoundError(f"Train dataset not found: {train_path}")
    df = pd.read_csv(train_path)
    X_train = df["text"].fillna("").astype(str)
    y_train = df["label"].astype(int)
    return X_train, y_train


def load_test_data() -> tuple[pd.Series, pd.Series]:
    test_path = DATA_DIR / "test.csv"
    if not test_path.is_file():
        raise FileNotFoundError(f"Test dataset not found: {test_path}")
    df = pd.read_csv(test_path)
    X_test = df["text"].fillna("").astype(str)
    y_test = df["label"].astype(int)
    return X_test, y_test


def get_spam_scores(model, X: pd.Series) -> np.ndarray:
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    if hasattr(model, "decision_function"):
        return model.decision_function(X)
    return model.predict(X).astype(float)


def _extract_classifier(pipeline):
    if hasattr(pipeline, "named_steps"):
        for step_name in ("clf", "naive_bayes", "tree", "forest"):
            if step_name in pipeline.named_steps:
                return pipeline.named_steps[step_name]
        return list(pipeline.named_steps.values())[-1]
    return pipeline


def build_and_save_voting_ensemble(X_train: pd.Series, y_train: pd.Series) -> tuple[Pipeline, float]:
    """Build a compact Soft Voting Ensemble sharing one TF-IDF vectorizer across LR, SVM, and NB."""
    required = {
        "lr": MODELS_DIR / "logistic_regression_spam_pipeline.pkl",
        "svm": MODELS_DIR / "svm_spam_pipeline.pkl",
        "nb": MODELS_DIR / "naive_bayes.pkl",
    }
    estimators = []
    for name, path in required.items():
        if not path.is_file():
            raise FileNotFoundError(f"Base model required for Voting Ensemble not found: {path}")
        with path.open("rb") as f:
            pipe = pickle.load(f)
        estimators.append((name, clone(_extract_classifier(pipe))))

    ensemble_pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(**TFIDF_PARAMS)),
        ("clf", VotingClassifier(estimators=estimators, voting="soft", weights=[2, 2, 1])),
    ])

    t0 = time.perf_counter()
    ensemble_pipeline.fit(X_train, y_train)
    train_time_s = time.perf_counter() - t0

    out_path = MODELS_DIR / "voting_ensemble.pkl"
    with out_path.open("wb") as f:
        pickle.dump(ensemble_pipeline, f, protocol=pickle.HIGHEST_PROTOCOL)

    return ensemble_pipeline, train_time_s


def evaluate_all_models() -> dict:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    X_train, y_train = load_train_data()
    X_test, y_test = load_test_data()
    sample_1000 = X_test.iloc[: min(1000, len(X_test))]

    # 1. Build & save Soft Voting Ensemble on Train set
    print("Building Soft Voting Ensemble (LR + Calibrated SVM + Multinomial NB)...")
    _, ensemble_train_time_s = build_and_save_voting_ensemble(X_train, y_train)
    print(f"Soft Voting Ensemble trained in {ensemble_train_time_s:.2f}s.")

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    # Precompute TF-IDF strictly inside each CV fold once (zero data leakage, 6x faster)
    print("Precomputing 5-Fold TF-IDF matrices strictly inside each fold (zero leakage)...")
    t_pre = time.perf_counter()
    cv_folds: list[tuple] = []
    for fold_idx, (tr_idx, va_idx) in enumerate(cv.split(X_train, y_train), start=1):
        vec = TfidfVectorizer(**TFIDF_PARAMS)
        X_tr_f = vec.fit_transform(X_train.iloc[tr_idx])
        X_va_f = vec.transform(X_train.iloc[va_idx])
        cv_folds.append((X_tr_f, y_train.iloc[tr_idx].values, X_va_f, y_train.iloc[va_idx].values))
        print(f"  Fold {fold_idx}/5 vectorized ({X_tr_f.shape[0]:,} train / {X_va_f.shape[0]:,} val)")
    print(f"5-Fold TF-IDF precomputation done in {time.perf_counter() - t_pre:.1f}s.")

    # Precompute full-train TF-IDF once for fair classifier train-time measurement
    t_vec_full = time.perf_counter()
    full_vec = TfidfVectorizer(**TFIDF_PARAMS)
    X_train_full_vec = full_vec.fit_transform(X_train)
    vec_full_time_s = time.perf_counter() - t_vec_full

    records: list[dict] = []
    roc_curves: dict[str, tuple[np.ndarray, np.ndarray, float]] = {}

    for spec in MODEL_SPECS:
        model_path = MODELS_DIR / spec["filename"]
        if not model_path.is_file():
            raise FileNotFoundError(f"Trained model not found: {model_path}")

        with model_path.open("rb") as f:
            model = pickle.load(f)

        base_clf = _extract_classifier(model)
        print(f"Running 5-Fold Stratified CV for {spec['name']}...")
        fold_accs, fold_f1s, fold_aucs = [], [], []
        for X_tr_f, y_tr_f, X_va_f, y_va_f in cv_folds:
            clf_fold = clone(base_clf)
            clf_fold.fit(X_tr_f, y_tr_f)
            y_va_pred = clf_fold.predict(X_va_f)
            y_va_score = get_spam_scores(clf_fold, X_va_f)
            fold_accs.append(float(accuracy_score(y_va_f, y_va_pred)))
            fold_f1s.append(float(f1_score(y_va_f, y_va_pred, zero_division=0)))
            fold_aucs.append(float(roc_auc_score(y_va_f, y_va_score)))

        cv_acc_mean = float(np.mean(fold_accs))
        cv_acc_std = float(np.std(fold_accs))
        cv_f1_mean = float(np.mean(fold_f1s))
        cv_f1_std = float(np.std(fold_f1s))
        cv_auc_mean = float(np.mean(fold_aucs))
        cv_auc_std = float(np.std(fold_aucs))

        # Measure end-to-end Train Time (TF-IDF vectorization + classifier fit on full Train)
        if spec["key"] == "voting_ensemble":
            train_time_s = ensemble_train_time_s
        else:
            t_fit = time.perf_counter()
            clone(base_clf).fit(X_train_full_vec, y_train)
            train_time_s = vec_full_time_s + (time.perf_counter() - t_fit)

        # Final generalization evaluation on held-out Test set
        t0 = time.perf_counter()
        y_pred = model.predict(X_test)
        y_score = get_spam_scores(model, X_test)
        total_eval_time = time.perf_counter() - t0

        t_inf = time.perf_counter()
        _ = model.predict(sample_1000)
        inf_ms_per_1000 = (time.perf_counter() - t_inf) * 1000.0

        acc = float(accuracy_score(y_test, y_pred))
        prec = float(precision_score(y_test, y_pred, zero_division=0))
        rec = float(recall_score(y_test, y_pred, zero_division=0))
        f1 = float(f1_score(y_test, y_pred, zero_division=0))
        auc = float(roc_auc_score(y_test, y_score))
        cm = confusion_matrix(y_test, y_pred, labels=[0, 1]).tolist()

        fpr, tpr, _ = roc_curve(y_test, y_score)
        roc_curves[spec["name"]] = (fpr, tpr, auc)

        records.append(
            {
                "key": spec["key"],
                "model_name": spec["name"],
                "model_file": spec["filename"],
                "cv_f1_mean": round(cv_f1_mean, 6),
                "cv_f1_std": round(cv_f1_std, 6),
                "cv_accuracy_mean": round(cv_acc_mean, 6),
                "cv_accuracy_std": round(cv_acc_std, 6),
                "cv_roc_auc_mean": round(cv_auc_mean, 6),
                "cv_roc_auc_std": round(cv_auc_std, 6),
                "train_time_s": round(train_time_s, 2),
                "accuracy": round(acc, 6),
                "precision_spam": round(prec, 6),
                "recall_spam": round(rec, 6),
                "f1_spam": round(f1, 6),
                "roc_auc": round(auc, 6),
                "tn": int(cm[0][0]),
                "fp": int(cm[0][1]),
                "fn": int(cm[1][0]),
                "tp": int(cm[1][1]),
                "errors": int(cm[0][1] + cm[1][0]),
                "inference_ms_per_1000": round(inf_ms_per_1000, 2),
                "eval_time_s": round(total_eval_time, 2),
                "model_size_mb": round(model_path.stat().st_size / (1024 * 1024), 3),
            }
        )

    # Strictly select best model via 5-Fold CV on Train set (no test snooping)
    records.sort(
        key=lambda r: (r["cv_f1_mean"], r["cv_roc_auc_mean"], r["cv_accuracy_mean"]),
        reverse=True,
    )
    for rank, rec in enumerate(records, start=1):
        rec["rank"] = rank
        rec["is_best"] = rank == 1

    best = records[0]
    best_src = MODELS_DIR / best["model_file"]
    best_dst = MODELS_DIR / "best_model.pkl"
    shutil.copy2(best_src, best_dst)

    # Save CSV and JSON results
    df_results = pd.DataFrame(records)
    csv_out = RESULTS_DIR / "model_comparison.csv"
    json_out = RESULTS_DIR / "model_comparison.json"
    df_results.to_csv(csv_out, index=False, encoding="utf-8-sig")
    with json_out.open("w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=2)

    # Save metadata for the API
    metadata = {
        "best_model_key": best["key"],
        "best_model_name": best["model_name"],
        "source_model_file": best["model_file"],
        "best_model_path": "models/best_model.pkl",
        "selection_criterion": "Highest 5-Fold CV F1-Score on Train set (tie-breaker: CV ROC-AUC, CV Accuracy)",
        "train_samples": int(len(y_train)),
        "test_samples": int(len(y_test)),
        "selected_at": datetime.now(timezone.utc).isoformat(),
        "best_metrics": best,
        "comparison": records,
    }
    meta_out = MODELS_DIR / "model_metadata.json"
    with meta_out.open("w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)

    # Generate comparison chart
    plot_comparison(df_results, roc_curves, FIGURES_DIR / "model_comparison.png")

    print("\n=== MODEL COMPARISON SUMMARY (RANKED BY 5-FOLD CV F1) ===")
    print(
        df_results[
            [
                "rank",
                "model_name",
                "cv_f1_mean",
                "cv_f1_std",
                "f1_spam",
                "accuracy",
                "roc_auc",
                "train_time_s",
                "model_size_mb",
            ]
        ].to_string(index=False)
    )
    print(
        f"\nSelected main model: {best['model_name']} "
        f"(5-Fold CV F1: {best['cv_f1_mean']*100:.2f}% ± {best['cv_f1_std']*100:.2f}% | "
        f"Test Acc: {best['accuracy']*100:.2f}%)"
    )
    print(f"Copied to: {best_dst}")
    print(f"Metadata : {meta_out}")
    print(f"CSV      : {csv_out}")
    return metadata


def plot_comparison(
    df: pd.DataFrame,
    roc_curves: dict[str, tuple[np.ndarray, np.ndarray, float]],
    out_path: Path,
) -> None:
    colors = ["#2563eb", "#16a34a", "#f97316", "#a855f7", "#eab308", "#06b6d4"]

    x = np.arange(len(df))
    width = 0.36
    cv_f1 = df["cv_f1_mean"].values * 100
    cv_std = df["cv_f1_std"].values * 100
    test_f1 = df["f1_spam"].values * 100
    short_names = [
        n.replace("Soft Voting Ensemble (LR+SVM+NB)", "Voting\nEnsemble")
        .replace("SVM (LinearSVC + Calibrated)", "SVM\n(Calibrated)")
        .replace("Multinomial Naive Bayes", "Naive\nBayes")
        .replace("Logistic Regression", "Logistic\nRegression")
        .replace("Decision Tree", "Decision\nTree")
        .replace("Random Forest", "Random\nForest")
        for n in df["model_name"]
    ]

    min_pct = float(min(cv_f1.min(), test_f1.min()))
    y_bottom = max(0.0, min(90.0, np.floor(min_pct / 5.0) * 5.0 - 2.0))

    # Figure 1 (compact 2-panel for A4 report): 5-Fold CV F1 vs Test F1 + ROC Curves
    fig, axes = plt.subplots(1, 2, figsize=(14.0, 5.2))

    bars1 = axes[0].bar(
        x - width / 2,
        cv_f1,
        width,
        yerr=cv_std,
        capsize=4,
        label="5-Fold CV F1 (Train)",
        color="#2563eb",
        alpha=0.9,
    )
    bars2 = axes[0].bar(
        x + width / 2,
        test_f1,
        width,
        label="Test F1 (Held-out)",
        color="#16a34a",
        alpha=0.9,
    )
    for bar, val in zip(bars1, cv_f1):
        axes[0].text(
            bar.get_x() + bar.get_width() / 2,
            val + 0.35,
            f"{val:.2f}%",
            ha="center",
            va="bottom",
            fontsize=8,
            rotation=90,
        )
    for bar, val in zip(bars2, test_f1):
        axes[0].text(
            bar.get_x() + bar.get_width() / 2,
            val + 0.35,
            f"{val:.2f}%",
            ha="center",
            va="bottom",
            fontsize=8,
            rotation=90,
        )

    axes[0].set_ylim(y_bottom, 103.5)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(short_names, fontsize=9)
    axes[0].set_ylabel("F1-Score (%)", fontsize=10)
    axes[0].set_title("5-Fold CV F1 (mean ± std) vs Test F1", fontsize=11.5)
    axes[0].legend(loc="lower left", fontsize=9)
    axes[0].grid(axis="y", linestyle="--", alpha=0.5)

    for i, row in df.iterrows():
        name = row["model_name"]
        fpr, tpr, auc = roc_curves[name]
        axes[1].plot(
            fpr,
            tpr,
            lw=2,
            color=colors[i % len(colors)],
            label=f"{name} (AUC = {auc:.4f})",
        )
    axes[1].plot([0, 1], [0, 1], "k--", lw=1, label="Random Guess")
    axes[1].set_xlim([0.0, 1.0])
    axes[1].set_ylim([0.0, 1.02])
    axes[1].set_xlabel("False Positive Rate", fontsize=10)
    axes[1].set_ylabel("True Positive Rate", fontsize=10)
    axes[1].set_title("Đường cong ROC trên tập Test", fontsize=11.5)
    axes[1].legend(loc="lower right", fontsize=8.5)
    axes[1].grid(True, linestyle="--", alpha=0.5)

    plt.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    # Figure 2 (separate figure): Trade-off Test F1 vs Inference Latency & Model Size
    tradeoff_path = out_path.with_name("model_tradeoff.png")
    fig2, ax = plt.subplots(figsize=(8.2, 5.0))
    for i, (_, row) in enumerate(df.iterrows()):
        bubble = max(90.0, float(row["model_size_mb"]) * 55.0)
        ax.scatter(
            row["inference_ms_per_1000"],
            row["f1_spam"] * 100,
            s=bubble,
            color=colors[i % len(colors)],
            alpha=0.82,
            edgecolors="#1e293b",
            linewidth=1.0,
            label=f"{row['model_name']} ({row['model_size_mb']:.2f} MB)",
        )
    ax.set_xlabel("Thời gian suy luận (ms / 1,000 email)", fontsize=10)
    ax.set_ylabel("Test F1-Score (%)", fontsize=10)
    ax.set_ylim(y_bottom, 100.8)
    ax.set_title("Đánh đổi Hiệu năng vs Tốc độ suy luận & Dung lượng mô hình", fontsize=11.5)
    ax.legend(loc="lower left", fontsize=8.5)
    ax.grid(True, linestyle="--", alpha=0.5)

    plt.tight_layout()
    fig2.savefig(tradeoff_path, dpi=150, bbox_inches="tight")
    plt.close(fig2)


if __name__ == "__main__":
    evaluate_all_models()
