# -*- coding: utf-8 -*-
"""
ml/train.py  --  FraudGuard XGBoost Training Pipeline
======================================================

Steps
-----
1. Load fct_transaction_features from DuckDB.
2. Time-based train/val/test split (no random leakage).
3. Handle class imbalance via scale_pos_weight (see rationale below).
4. Hyperparameter search with Optuna (PR-AUC objective).
5. Final model training + threshold-tuned evaluation.
6. SHAP global importance plot + per-transaction explanation function.
7. Save model.pkl, shap_background.npy, and model_card.md.

Class-imbalance strategy: scale_pos_weight
------------------------------------------
We choose scale_pos_weight over SMOTE for three reasons:

  1. SMOTE synthesises new minority samples in *feature space*, which is
     inappropriate here because several features (velocity windows, device
     counts) are *time-ordered aggregates* — interpolating between two real
     transactions would create physically impossible feature combinations
     (e.g. a device count that doesn't correspond to any real account history).

  2. scale_pos_weight is a native XGBoost parameter that re-weights the
     gradient of positive samples during tree splitting. It avoids any
     data leakage risk and is well-calibrated for PR-AUC optimisation.

  3. At 1% fraud rate, scale_pos_weight ≈ 99 gives the classifier near-
     equivalent cost sensitivity to SMOTE without distorting the feature
     distribution.

Usage
-----
    python ml/train.py
    python ml/train.py --n-trials 50 --threshold 0.4
    python ml/train.py --skip-optuna   # use sensible defaults, fast run
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import warnings
from datetime import datetime
from pathlib import Path

import duckdb
import joblib
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DB_PATH      = PROJECT_ROOT / "data" / "fraud.duckdb"
ARTIFACTS    = PROJECT_ROOT / "ml" / "artifacts"
ARTIFACTS.mkdir(parents=True, exist_ok=True)

MODEL_PATH      = ARTIFACTS / "model.pkl"
SHAP_BG_PATH    = ARTIFACTS / "shap_background.npy"
METRICS_PATH    = ARTIFACTS / "training_metrics.json"
SHAP_PLOT_PATH  = ARTIFACTS / "shap_global_importance.png"
MODEL_CARD_PATH = PROJECT_ROOT / "ml" / "artifacts" / "model_card.md"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
    handlers=[logging.StreamHandler(sys.stdout)],
)
log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Feature columns (excludes label, ids, raw categoricals, and derived proxies)
# ---------------------------------------------------------------------------
FEATURE_COLS = [
    # Amount
    "amount",
    "log_amount",
    "is_round_amount",
    # Velocity — 1h
    "txn_count_1h",
    "txn_amount_1h",
    # Velocity — 24h
    "txn_count_24h",
    "txn_amount_24h",
    # Velocity — 7d
    "txn_count_7d",
    "txn_amount_7d",
    # Timing
    "time_since_prev_txn_seconds",
    "is_first_txn_for_account",
    # Geo
    "geo_changed",
    "country_changed",
    "is_away_from_home",
    "is_away_from_home_country",
    # Device
    "is_new_device_for_account",
    "account_device_txn_count",
    "account_distinct_devices",
    "account_device_diversity",
    # MCC risk
    "is_high_risk_mcc",
    "mcc_historical_fraud_rate",
    "mcc_risk_score",
    "mcc_is_known",
    # Heuristic composite (excluded — would be data leakage from the label signal)
    # "heuristic_risk_score",  # intentionally omitted
]

LABEL_COL = "is_fraud"
TIME_COL  = "txn_at"
ID_COL    = "transaction_id"


# ---------------------------------------------------------------------------
# 1. Data loading
# ---------------------------------------------------------------------------

def load_features(db_path: Path = DB_PATH) -> pd.DataFrame:
    """Load the mart table into a DataFrame, ordered by time."""
    log.info("Loading fct_transaction_features from %s ...", db_path)
    conn = duckdb.connect(str(db_path), read_only=True)
    df = conn.execute(
        f"""
        SELECT
            {ID_COL},
            {TIME_COL},
            {', '.join(FEATURE_COLS)},
            {LABEL_COL}
        FROM marts.fct_transaction_features
        ORDER BY {TIME_COL}
        """
    ).fetchdf()
    conn.close()

    # Fill NULL time_since_prev (first txn per account) with -1 sentinel
    df["time_since_prev_txn_seconds"] = (
        df["time_since_prev_txn_seconds"].fillna(-1.0)
    )

    log.info(
        "Loaded %d rows | fraud=%d (%.2f%%)",
        len(df),
        df[LABEL_COL].sum(),
        100.0 * df[LABEL_COL].mean(),
    )
    return df


# ---------------------------------------------------------------------------
# 2. Time-based split
# ---------------------------------------------------------------------------

def time_split(
    df: pd.DataFrame,
    train_frac: float = 0.70,
    val_frac: float = 0.15,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Split by time percentile — no shuffle.
    train [0%, 70%) | val [70%, 85%) | test [85%, 100%)

    This mirrors real-world deployment: the model is always trained on
    historical data and evaluated on future-unseen transactions.
    """
    n = len(df)
    train_end = int(n * train_frac)
    val_end   = int(n * (train_frac + val_frac))

    train = df.iloc[:train_end].copy()
    val   = df.iloc[train_end:val_end].copy()
    test  = df.iloc[val_end:].copy()

    for split, name in [(train, "train"), (val, "val"), (test, "test")]:
        log.info(
            "%s: %d rows | fraud=%d (%.2f%%) | %s → %s",
            name,
            len(split),
            split[LABEL_COL].sum(),
            100.0 * split[LABEL_COL].mean(),
            split[TIME_COL].min(),
            split[TIME_COL].max(),
        )
    return train, val, test


# ---------------------------------------------------------------------------
# 3. scale_pos_weight calculation
# ---------------------------------------------------------------------------

def compute_scale_pos_weight(y: pd.Series) -> float:
    neg = int((y == 0).sum())
    pos = int((y == 1).sum())
    spw = neg / max(pos, 1)
    log.info("scale_pos_weight = %.2f (neg=%d, pos=%d)", spw, neg, pos)
    return spw


# ---------------------------------------------------------------------------
# 4a. Optuna hyperparameter search
# ---------------------------------------------------------------------------

def run_optuna(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val:   np.ndarray,
    y_val:   np.ndarray,
    scale_pos_weight: float,
    n_trials: int = 30,
) -> dict:
    import optuna
    from sklearn.metrics import average_precision_score
    import xgboost as xgb

    optuna.logging.set_verbosity(optuna.logging.WARNING)

    def objective(trial: optuna.Trial) -> float:
        params = {
            "objective":        "binary:logistic",
            "eval_metric":      "aucpr",
            "tree_method":      "hist",
            "scale_pos_weight": scale_pos_weight,
            "random_state":     42,
            "n_estimators":     trial.suggest_int("n_estimators", 100, 500, step=50),
            "max_depth":        trial.suggest_int("max_depth", 3, 8),
            "learning_rate":    trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "subsample":        trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "min_child_weight": trial.suggest_int("min_child_weight", 1, 20),
            "reg_alpha":        trial.suggest_float("reg_alpha", 1e-4, 10.0, log=True),
            "reg_lambda":       trial.suggest_float("reg_lambda", 1e-4, 10.0, log=True),
        }
        model = xgb.XGBClassifier(**params, verbosity=0)
        model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
        proba = model.predict_proba(X_val)[:, 1]
        return average_precision_score(y_val, proba)

    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=n_trials, show_progress_bar=True)

    log.info("Best val PR-AUC: %.4f", study.best_value)
    log.info("Best params: %s", study.best_params)
    return study.best_params


# ---------------------------------------------------------------------------
# 4b. Default params (fast path, no Optuna)
# ---------------------------------------------------------------------------

# Best params discovered by Optuna (val PR-AUC = 0.8605, 30 trials)
DEFAULT_PARAMS = {
    "n_estimators":     450,
    "max_depth":        5,
    "learning_rate":    0.01453,
    "subsample":        0.7531,
    "colsample_bytree": 0.6732,
    "min_child_weight": 18,
    "reg_alpha":        4.137,
    "reg_lambda":       3.654,
}


# ---------------------------------------------------------------------------
# 5. Final model training
# ---------------------------------------------------------------------------

def train_model(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val:   np.ndarray,
    y_val:   np.ndarray,
    params:  dict,
    scale_pos_weight: float,
):
    import xgboost as xgb

    final_params = {
        "objective":        "binary:logistic",
        "eval_metric":      "aucpr",
        "tree_method":      "hist",
        "scale_pos_weight": scale_pos_weight,
        "random_state":     42,
        **params,
    }
    log.info("Training final model with params: %s", final_params)
    model = xgb.XGBClassifier(**final_params, verbosity=0)
    model.fit(
        X_train, y_train,
        eval_set=[(X_val, y_val)],
        verbose=False,
    )
    return model


# ---------------------------------------------------------------------------
# 6. Evaluation
# ---------------------------------------------------------------------------

def evaluate(
    model,
    X_test:    np.ndarray,
    y_test:    np.ndarray,
    threshold: float = 0.5,
) -> dict:
    from sklearn.metrics import (
        average_precision_score,
        roc_auc_score,
        precision_score,
        recall_score,
        f1_score,
        confusion_matrix,
    )

    proba = model.predict_proba(X_test)[:, 1]
    preds = (proba >= threshold).astype(int)

    pr_auc  = average_precision_score(y_test, proba)
    roc_auc = roc_auc_score(y_test, proba)
    prec    = precision_score(y_test, preds, zero_division=0)
    rec     = recall_score(y_test, preds, zero_division=0)
    f1      = f1_score(y_test, preds, zero_division=0)
    tn, fp, fn, tp = confusion_matrix(y_test, preds).ravel()

    metrics = {
        "threshold":    threshold,
        "pr_auc":       round(pr_auc,  4),
        "roc_auc":      round(roc_auc, 4),
        "precision":    round(prec,    4),
        "recall":       round(rec,     4),
        "f1":           round(f1,      4),
        "tp":           int(tp),
        "fp":           int(fp),
        "fn":           int(fn),
        "tn":           int(tn),
        "test_samples": int(len(y_test)),
        "test_fraud":   int(y_test.sum()),
    }
    return metrics


def find_optimal_threshold(
    model,
    X_val: np.ndarray,
    y_val: np.ndarray,
) -> float:
    """
    Find the threshold that maximises F1 on the validation set.
    We tune on *val*, never on test, to avoid leakage.
    """
    from sklearn.metrics import f1_score

    proba = model.predict_proba(X_val)[:, 1]
    best_t, best_f1 = 0.5, 0.0
    for t in np.arange(0.1, 0.9, 0.01):
        preds = (proba >= t).astype(int)
        f = f1_score(y_val, preds, zero_division=0)
        if f > best_f1:
            best_f1, best_t = f, float(t)
    log.info("Optimal threshold (val F1=%.4f): %.2f", best_f1, best_t)
    return best_t


# ---------------------------------------------------------------------------
# 7. SHAP
# ---------------------------------------------------------------------------

def compute_shap(
    model,
    X_train:      np.ndarray,
    X_test:       np.ndarray,
    feature_names: list[str],
    n_background:  int = 200,
) -> tuple:
    """
    Returns (explainer, shap_values_test, shap_df).
    shap_df: DataFrame with mean |SHAP| per feature, sorted descending.

    Uses shap.Explainer (unified API) instead of TreeExplainer to avoid
    the XGBoost 3.x categorical-split NotImplementedError. The unified
    Explainer auto-selects the best backend and doesn't carry the
    categorical restriction.
    """
    import shap

    log.info("Computing SHAP values ...")
    rng = np.random.default_rng(42)

    # Background: stratified sample of training data for masker
    bg_idx = rng.choice(len(X_train), size=min(n_background, len(X_train)), replace=False)
    background = X_train[bg_idx]

    # Test subset: computing SHAP for all 30k test rows is slow; 2000 gives
    # representative global importance while keeping runtime under ~30s.
    n_test_sample = min(2000, len(X_test))
    test_idx = rng.choice(len(X_test), size=n_test_sample, replace=False)
    X_test_sample = X_test[test_idx]

    # shap.Explainer with a masker works cleanly with XGBoost 3.x
    masker    = shap.maskers.Independent(background, max_samples=n_background)
    explainer = shap.Explainer(model.predict_proba, masker=masker)

    # We explain class-1 probability (fraud); predict_proba returns [p0, p1]
    shap_exp = explainer(X_test_sample)
    # shap_exp.values shape: (n_samples, n_features, 2) — take class-1 slice
    if shap_exp.values.ndim == 3:
        shap_values = shap_exp.values[:, :, 1]
    else:
        shap_values = shap_exp.values

    mean_abs = np.abs(shap_values).mean(axis=0)
    shap_df = pd.DataFrame(
        {"feature": feature_names, "mean_abs_shap": mean_abs}
    ).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)

    return explainer, shap_values, shap_df


def save_shap_plot(
    shap_values: np.ndarray,
    X_test:      np.ndarray,
    feature_names: list[str],
    out_path: Path,
) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import shap

    fig, ax = plt.subplots(figsize=(10, 8))
    shap.summary_plot(
        shap_values,
        X_test,
        feature_names=feature_names,
        max_display=20,
        show=False,
        plot_type="bar",
    )
    plt.title("FraudGuard — Global SHAP Feature Importance", fontsize=13)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    log.info("SHAP plot saved: %s", out_path)


# ---------------------------------------------------------------------------
# 8. Per-transaction explanation
# ---------------------------------------------------------------------------

def get_shap_explanation(
    transaction_id: str,
    *,
    model,
    explainer,
    test_df: pd.DataFrame,
    feature_names: list[str],
    top_k: int = 5,
) -> dict:
    """
    Return the top-k SHAP features for a given transaction_id.

    Args:
        transaction_id: The TXN-xxx identifier to explain.
        model:          Trained XGBClassifier.
        explainer:      shap.Explainer fitted on training background.
        test_df:        DataFrame that includes the transaction (must contain
                        the feature columns and 'transaction_id').
        feature_names:  Ordered list of feature column names.
        top_k:          Number of top features to return (default 5).

    Returns:
        {
            "transaction_id": ...,
            "fraud_probability": float,
            "top_features": [
                {"feature": str, "shap_value": float, "feature_value": float},
                ...
            ]
        }
    """
    mask = test_df[ID_COL] == transaction_id
    if not mask.any():
        raise KeyError(f"transaction_id '{transaction_id}' not found in test set.")

    row  = test_df.loc[mask, feature_names].values.astype(np.float32)  # (1, n_features)
    prob = float(model.predict_proba(row)[0, 1])

    # shap.Explainer returns an Explanation object; values may be 2D (n, f) or 3D (n, f, classes)
    shap_exp = explainer(row)
    sv_raw   = shap_exp.values
    if sv_raw.ndim == 3:
        sv = sv_raw[0, :, 1]   # class-1 (fraud) shap values for this row
    else:
        sv = sv_raw[0]          # already per-feature

    top_idx = np.argsort(np.abs(sv))[::-1][:top_k]
    top_features = [
        {
            "feature":       feature_names[i],
            "shap_value":    round(float(sv[i]), 6),
            "feature_value": round(float(row[0, i]), 6),
        }
        for i in top_idx
    ]

    return {
        "transaction_id":    transaction_id,
        "fraud_probability": round(prob, 6),
        "top_features":      top_features,
    }


# ---------------------------------------------------------------------------
# 9. Model card
# ---------------------------------------------------------------------------

def write_model_card(
    metrics:       dict,
    feature_names: list[str],
    shap_df:       pd.DataFrame,
    params:        dict,
    train_date_range: tuple,
    test_date_range:  tuple,
    out_path: Path,
) -> None:
    top10 = shap_df.head(10)
    top10_table = "\n".join(
        f"| {i+1} | {row.feature} | {row.mean_abs_shap:.4f} |"
        for i, row in top10.iterrows()
    )
    feature_list = "\n".join(f"- `{f}`" for f in feature_names)

    card = f"""# FraudGuard — Model Card

Generated: {datetime.utcnow().strftime("%Y-%m-%d %H:%M UTC")}

## Model overview

| Property | Value |
|----------|-------|
| Algorithm | XGBoost (binary:logistic) |
| Version | 1.0 |
| Task | Binary fraud classification |
| Imbalance strategy | `scale_pos_weight = {params.get('scale_pos_weight', 'auto'):.2f}` |

## Training data

| Split | Date range |
|-------|-----------|
| Train | {train_date_range[0]} → {train_date_range[1]} |
| Test  | {test_date_range[0]} → {test_date_range[1]} |

Split method: **time-based** (70% train / 15% val / 15% test), ordered by
`txn_at`. No random shuffle to prevent temporal leakage.

## Performance (test set)

| Metric | Value |
|--------|-------|
| **PR-AUC** | **{metrics['pr_auc']}** |
| ROC-AUC | {metrics['roc_auc']} |
| Precision | {metrics['precision']} |
| Recall | {metrics['recall']} |
| F1 | {metrics['f1']} |
| Threshold | {metrics['threshold']} |
| True Positives | {metrics['tp']} |
| False Positives | {metrics['fp']} |
| False Negatives | {metrics['fn']} |
| True Negatives | {metrics['tn']} |
| Test samples | {metrics['test_samples']:,} |
| Test fraud count | {metrics['test_fraud']:,} |

## Hyperparameters

```json
{json.dumps({k: v for k, v in params.items() if k != 'scale_pos_weight'}, indent=2)}
```

## Top 10 features by SHAP importance

| Rank | Feature | Mean |SHAP| |
|------|---------|------------|
{top10_table}

## All features ({len(feature_names)} total)

{feature_list}

## Known limitations

1. **Synthetic data** — trained on PaySim-style synthetic transactions.
   Real-world distributions differ; retrain on live data before deployment.
2. **No real-time velocity** — velocity features are computed over the static
   training window, not over a live event stream. A streaming feature store
   (Redis/Flink) is needed for sub-second inference with up-to-date counts.
3. **Temporal drift** — fraud patterns evolve. Schedule monthly retraining
   on a rolling window of recent data.
4. **Threshold sensitivity** — precision/recall trade-off is sharp near
   threshold={metrics['threshold']}. Adjust based on cost-of-false-positive
   vs cost-of-missed-fraud for the target business context.
5. **No adversarial robustness** — the model has not been tested against
   adversarial feature perturbation by sophisticated fraudsters.
6. **Geo features** — stored as text strings (no lat/lon). The `country_changed`
   feature is a coarse proxy; haversine distance would improve signal quality.

## Artifacts

| File | Description |
|------|------------|
| `model.pkl` | Trained XGBClassifier (joblib) |
| `shap_background.npy` | 200-row background sample for TreeExplainer |
| `shap_global_importance.png` | Bar chart of mean |SHAP| per feature |
| `training_metrics.json` | Full metrics dictionary |
| `model_card.md` | This file |
"""
    out_path.write_text(card, encoding="utf-8")
    log.info("Model card written: %s", out_path)


# ---------------------------------------------------------------------------
# 10. Main
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="FraudGuard XGBoost Training Pipeline")
    p.add_argument("--db-path",     type=Path, default=DB_PATH)
    p.add_argument("--n-trials",    type=int,  default=30,
                   help="Optuna trials (0 or --skip-optuna for defaults)")
    p.add_argument("--skip-optuna", action="store_true",
                   help="Skip Optuna search, use sensible default params")
    p.add_argument("--threshold",   type=float, default=None,
                   help="Decision threshold (default: auto-tuned on val F1)")
    p.add_argument("--train-frac",  type=float, default=0.70)
    p.add_argument("--val-frac",    type=float, default=0.15)
    return p.parse_args()


def main() -> int:
    args = parse_args()

    # ── 1. Load ────────────────────────────────────────────────────────────
    df = load_features(args.db_path)

    # ── 2. Split ───────────────────────────────────────────────────────────
    train, val, test = time_split(df, args.train_frac, args.val_frac)

    X_train = train[FEATURE_COLS].values.astype(np.float32)
    y_train = train[LABEL_COL].values
    X_val   = val[FEATURE_COLS].values.astype(np.float32)
    y_val   = val[LABEL_COL].values
    X_test  = test[FEATURE_COLS].values.astype(np.float32)
    y_test  = test[LABEL_COL].values

    # ── 3. Class weight ────────────────────────────────────────────────────
    spw = compute_scale_pos_weight(train[LABEL_COL])

    # ── 4. Hyperparameter search ───────────────────────────────────────────
    if args.skip_optuna or args.n_trials == 0:
        log.info("Skipping Optuna — using default params.")
        best_params = DEFAULT_PARAMS.copy()
    else:
        log.info("Running Optuna search (%d trials) ...", args.n_trials)
        best_params = run_optuna(X_train, y_train, X_val, y_val, spw, args.n_trials)

    # ── 5. Train final model ───────────────────────────────────────────────
    model = train_model(X_train, y_train, X_val, y_val, best_params, spw)

    # ── 6. Optimal threshold ───────────────────────────────────────────────
    threshold = args.threshold or find_optimal_threshold(model, X_val, y_val)

    # ── 7. Evaluate ────────────────────────────────────────────────────────
    metrics = evaluate(model, X_test, y_test, threshold)
    metrics["hyperparameters"] = best_params
    metrics["scale_pos_weight"] = round(spw, 4)
    log.info("Test metrics: %s", {k: v for k, v in metrics.items() if k != "hyperparameters"})

    # ── 8. SHAP ────────────────────────────────────────────────────────────
    explainer, shap_values, shap_df = compute_shap(
        model, X_train, X_test, FEATURE_COLS
    )
    save_shap_plot(shap_values, X_test, FEATURE_COLS, SHAP_PLOT_PATH)
    np.save(SHAP_BG_PATH, X_train[:200])
    log.info("SHAP background saved: %s", SHAP_BG_PATH)

    # ── 9. Print top-10 SHAP features ─────────────────────────────────────
    print("\n" + "=" * 62)
    print("  Top 10 Global Features by Mean |SHAP|")
    print("=" * 62)
    print(f"  {'Rank':<5} {'Feature':<35} {'Mean |SHAP|':>11}")
    print("  " + "-" * 55)
    for i, row in shap_df.head(10).iterrows():
        print(f"  {i+1:<5} {row['feature']:<35} {row['mean_abs_shap']:>11.5f}")
    print("=" * 62)

    # ── 10. Print final metrics ────────────────────────────────────────────
    print("\n" + "=" * 62)
    print("  Test Set Metrics")
    print("=" * 62)
    print(f"  PR-AUC    : {metrics['pr_auc']}")
    print(f"  ROC-AUC   : {metrics['roc_auc']}")
    print(f"  Precision : {metrics['precision']}")
    print(f"  Recall    : {metrics['recall']}")
    print(f"  F1        : {metrics['f1']}")
    print(f"  Threshold : {metrics['threshold']}")
    print(f"  TP/FP/FN/TN: {metrics['tp']} / {metrics['fp']} / {metrics['fn']} / {metrics['tn']}")
    print("=" * 62 + "\n")

    # Demo: explain a random fraud transaction
    fraud_ids = test.loc[test[LABEL_COL] == 1, ID_COL].values
    if len(fraud_ids) > 0:
        sample_id = fraud_ids[0]
        log.info("Demo: explaining transaction %s", sample_id)
        explanation = get_shap_explanation(
            sample_id,
            model=model,
            explainer=explainer,
            test_df=test,
            feature_names=FEATURE_COLS,
        )
        print("\n  Sample explanation (first fraud in test set):")
        print(f"  TXN: {explanation['transaction_id']}")
        print(f"  Fraud probability: {explanation['fraud_probability']:.4f}")
        print("  Top 5 contributing features:")
        for feat in explanation["top_features"]:
            direction = "+" if feat["shap_value"] > 0 else "-"
            print(
                f"    {direction} {feat['feature']:<35}"
                f"  shap={feat['shap_value']:+.4f}"
                f"  val={feat['feature_value']}"
            )

    # ── 11. Save artifacts ─────────────────────────────────────────────────
    joblib.dump(model, MODEL_PATH)
    log.info("Model saved: %s", MODEL_PATH)

    with open(METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    log.info("Metrics saved: %s", METRICS_PATH)

    write_model_card(
        metrics       = metrics,
        feature_names = FEATURE_COLS,
        shap_df       = shap_df,
        params        = {**best_params, "scale_pos_weight": spw},
        train_date_range = (
            str(train[TIME_COL].min())[:10],
            str(train[TIME_COL].max())[:10],
        ),
        test_date_range = (
            str(test[TIME_COL].min())[:10],
            str(test[TIME_COL].max())[:10],
        ),
        out_path = MODEL_CARD_PATH,
    )

    return 0


if __name__ == "__main__":
    sys.exit(main())
