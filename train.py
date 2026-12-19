"""Train a model that predicts frequent poor mental health in US high-school students
from the 2023 YRBS survey. Usage: python train.py path/to/student_health_yrbs2023.csv
"""
import json
import sys
from pathlib import Path

import joblib
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.calibration import calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score,
                             roc_curve)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 42
OUT = Path(__file__).parent / "outputs"
OUT.mkdir(exist_ok=True)

TARGET_COL = "qn84_poor_mental_health_most_of_the_time_or_always"  # 1 = yes, 2 = no

# Predictors. Anything derived from the target (q84 + its label) is deliberately excluded.
NUMERIC = {
    "q80_social_media_frequency": "Social media use (1=never ... 8=more than once an hour)",
    "q85_school_night_sleep_hours": "School-night sleep (1=<=4h ... 7=10+h)",
    "q87_self_reported_grades": "Grades (1=mostly A ... 7=not sure)",
    "q1_age": "Age bracket (1=<=11 ... 7=18+)",
    "q3_grade_level": "Grade level (1=9th ... 4=12th)",
    "q76_days_active_60_minutes": "Days active 60+ min",
    "q77_pe_class_days": "PE class days",
    "q78_sports_teams": "Sports teams",
    "q97_muscle_strengthening_days": "Muscle-strengthening days",
    "q75_breakfast_days": "Breakfast days",
    "q69_fruit_frequency": "Fruit frequency",
    "q70_green_salad_frequency": "Green salad frequency",
    "q74_soda_frequency": "Soda frequency",
    "q96_plain_water_frequency": "Plain water frequency",
    "q103_feel_close_to_people_at_school": "Feels close to people at school (1=agree ... 5=disagree)",
}
CATEGORICAL = {
    "q2_sex": "Sex (1=female, 2=male)",
    "q4_hispanic_or_latino": "Hispanic/Latino (1=yes, 2=no)",
    "race_ethnicity": "Race/ethnicity code",
    "q24_bullied_at_school": "Bullied at school (1=yes, 2=no)",
    "q25_electronically_bullied": "Electronically bullied (1=yes, 2=no)",
    "q86_usual_sleeping_place": "Usual sleeping place code",
}
FEATURES = list(NUMERIC) + list(CATEGORICAL)
CAT = list(CATEGORICAL)
NUM = list(NUMERIC)


def load(path):
    df = pd.read_csv(path)
    df = df[df[TARGET_COL].notna()].copy()
    y = (df[TARGET_COL] == 1).astype(int)
    X = df[FEATURES].copy()
    w = df["survey_weight"].copy()
    return X, y, w


def make_pipelines():
    # Logistic regression needs imputation + scaling; missing flags keep "not asked" information.
    lr_pre = ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median", add_indicator=True)),
                          ("sc", StandardScaler())]), NUM),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent", add_indicator=True)),
                          ("oh", OneHotEncoder(handle_unknown="ignore"))]), CAT),
    ])
    lr = Pipeline([("pre", lr_pre), ("clf", LogisticRegression(max_iter=2000, C=0.5))])

    rf_pre = ColumnTransformer([
        ("num", SimpleImputer(strategy="median", add_indicator=True), NUM),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent", add_indicator=True)),
                          ("oh", OneHotEncoder(handle_unknown="ignore"))]), CAT),
    ])
    rf = Pipeline([("pre", rf_pre), ("clf", RandomForestClassifier(
        n_estimators=400, min_samples_leaf=15, max_features="sqrt", n_jobs=-1, random_state=SEED))])

    # HistGradientBoosting handles NaN natively; categories are passed as ordinal codes flagged categorical.
    hgb_pre = ColumnTransformer([
        ("num", "passthrough", NUM),
        ("cat", "passthrough", CAT),
    ])
    hgb = Pipeline([("pre", hgb_pre), ("clf", HistGradientBoostingClassifier(
        learning_rate=0.05, max_iter=300, max_leaf_nodes=15, min_samples_leaf=40,
        l2_regularization=1.0, categorical_features=list(range(len(NUM), len(NUM) + len(CAT))),
        early_stopping=True, validation_fraction=0.15, random_state=SEED))])
    return {"Logistic Regression": lr, "Random Forest": rf, "Gradient Boosting": hgb}


def prepare_cat_for_hgb(X):
    X = X.copy()
    for c in CAT:  # HGB categorical features must be non-negative ints (or NaN)
        X[c] = X[c].astype(float)
    return X


def best_threshold(y, p):
    ts = np.linspace(0.05, 0.9, 171)
    f1s = [f1_score(y, p >= t) for t in ts]
    return float(ts[int(np.argmax(f1s))])


def metrics_at(y, p, w, t):
    pred = (p >= t).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred).ravel()
    return {
        "roc_auc": roc_auc_score(y, p),
        "roc_auc_survey_weighted": roc_auc_score(y, p, sample_weight=w),
        "pr_auc": average_precision_score(y, p),
        "brier": brier_score_loss(y, p),
        "threshold": t,
        "precision": precision_score(y, pred),
        "recall": recall_score(y, pred),
        "f1": f1_score(y, pred),
        "specificity": tn / (tn + fp),
        "confusion": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def main(csv):
    X, y, w = load(csv)
    print(f"Labeled rows: {len(X)}  positive rate: {y.mean():.3f}")
    X_tr, X_te, y_tr, y_te, w_tr, w_te = train_test_split(
        X, y, w, test_size=0.2, stratify=y, random_state=SEED)

    pipes = make_pipelines()
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    results, fitted, oof = {}, {}, {}
    for name, pipe in pipes.items():
        Xtr = prepare_cat_for_hgb(X_tr) if name == "Gradient Boosting" else X_tr
        Xte = prepare_cat_for_hgb(X_te) if name == "Gradient Boosting" else X_te
        # out-of-fold predictions on the training set -> threshold chosen without touching the test set
        p_oof = cross_val_predict(pipe, Xtr, y_tr, cv=cv, method="predict_proba")[:, 1]
        thr = best_threshold(y_tr, p_oof)
        pipe.fit(Xtr, y_tr)
        p_te = pipe.predict_proba(Xte)[:, 1]
        results[name] = {"cv_roc_auc": roc_auc_score(y_tr, p_oof),
                         "test": metrics_at(y_te, p_te, w_te, thr)}
        fitted[name], oof[name] = (pipe, thr, p_te), p_oof
        t = results[name]["test"]
        print(f"{name:20s} CV AUC {results[name]['cv_roc_auc']:.3f} | test AUC {t['roc_auc']:.3f} "
              f"PR-AUC {t['pr_auc']:.3f} F1 {t['f1']:.3f} (thr {thr:.2f})")

    # Baseline for context
    base_pr = float(y_te.mean())
    best = max(results, key=lambda n: results[n]["cv_roc_auc"])
    print("Best by CV AUC:", best)
    pipe, thr, p_best = fitted[best]

    # Permutation importance on the held-out test set (model-agnostic)
    Xte = prepare_cat_for_hgb(X_te) if best == "Gradient Boosting" else X_te
    pi = permutation_importance(pipe, Xte, y_te, scoring="roc_auc", n_repeats=15,
                                random_state=SEED, n_jobs=-1)
    imp = pd.DataFrame({"feature": FEATURES, "importance": pi.importances_mean,
                        "std": pi.importances_std}).sort_values("importance", ascending=False)
    imp["description"] = imp["feature"].map({**NUMERIC, **CATEGORICAL})
    imp.to_csv(OUT / "feature_importance.csv", index=False)
    print(imp.head(8).to_string(index=False))

    # Refit best model on ALL labeled data for the shipped model
    Xall = prepare_cat_for_hgb(X) if best == "Gradient Boosting" else X
    final = make_pipelines()[best]
    final.fit(Xall, y)
    joblib.dump({"model": final, "threshold": thr, "features": FEATURES, "model_name": best,
                 "numeric": NUMERIC, "categorical": CATEGORICAL}, OUT / "model.joblib")

    # ---- plots ----
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.6))
    for name, (_, _, p) in fitted.items():
        fpr, tpr, _ = roc_curve(y_te, p)
        ax[0].plot(fpr, tpr, label=f"{name} ({results[name]['test']['roc_auc']:.3f})")
    ax[0].plot([0, 1], [0, 1], "k--", lw=0.8)
    ax[0].set(title="ROC curves (test set)", xlabel="False positive rate", ylabel="True positive rate")
    ax[0].legend(loc="lower right")
    top = imp.head(10)[::-1]
    ax[1].barh(top["feature"].str.replace(r"^q\d+_", "", regex=True), top["importance"],
               xerr=top["std"], color="#3b6ea5")
    ax[1].set(title="Permutation importance (drop in AUC)", xlabel="AUC decrease")
    frac, mean_p = calibration_curve(y_te, p_best, n_bins=10, strategy="quantile")
    ax[2].plot(mean_p, frac, "o-", label=best)
    ax[2].plot([0, 1], [0, 1], "k--", lw=0.8)
    ax[2].set(title="Calibration (test set)", xlabel="Predicted probability", ylabel="Observed rate")
    ax[2].legend()
    plt.tight_layout()
    plt.savefig(OUT / "evaluation.png", dpi=140)

    summary = {"n_labeled": int(len(X)), "positive_rate": float(y.mean()),
               "test_positive_rate": base_pr, "best_model": best, "models": results}
    (OUT / "metrics.json").write_text(json.dumps(summary, indent=2))
    print("Saved outputs to", OUT)


if __name__ == "__main__":
    main(sys.argv[1])
