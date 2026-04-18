"""
models.py
=========
Model definitions and training utilities for the EBM vs TM benchmark.
"""

import numpy as np
from sklearn.ensemble import (
    RandomForestClassifier, GradientBoostingClassifier,
    HistGradientBoostingClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

SEED = 42


# ─────────────────────────────────────────────────────────────────────────────
# EBM / GAM
# ─────────────────────────────────────────────────────────────────────────────

def build_ebm_pipeline(has_ebm: bool, has_imblearn: bool, seed: int = SEED):
    """
    Build the EBM training pipeline.

    Uses native ExplainableBoostingClassifier if interpret is installed,
    otherwise falls back to HistGradientBoostingClassifier.

    Pipeline steps:
        1. SimpleImputer(median)   — handles any residual NaN
        2. SMOTE (if imblearn)     — oversamples minority class
        3. EBM / HistGB model

    Parameters
    ----------
    has_ebm      : bool — interpret package available
    has_imblearn : bool — imbalanced-learn package available
    seed         : int

    Returns
    -------
    pipe : fitted-ready pipeline
    name : str label for this model
    """
    if has_ebm:
        from interpret.glassbox import ExplainableBoostingClassifier
        model = ExplainableBoostingClassifier(
            max_rounds=2000, learning_rate=0.005, max_leaves=5,
            min_samples_leaf=10, interactions=20,
            random_state=seed, n_jobs=-1,
        )
        name = "EBM (interpret/GAM — native)"
    else:
        model = HistGradientBoostingClassifier(
            max_iter=1500, learning_rate=0.02, max_leaf_nodes=63,
            min_samples_leaf=8, l2_regularization=0.5,
            early_stopping=True, validation_fraction=0.1,
            n_iter_no_change=50, class_weight="balanced",
            random_state=seed,
        )
        name = "EBM (HistGradientBoosting — equivalent)"

    if has_imblearn:
        from imblearn.over_sampling import SMOTE
        from imblearn.pipeline import Pipeline as ImbPipeline
        pipe = ImbPipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("smote",   SMOTE(random_state=seed, sampling_strategy=0.5)),
            ("model",   model),
        ])
    else:
        pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model",   model),
        ])

    return pipe, name


# ─────────────────────────────────────────────────────────────────────────────
# Baseline models
# ─────────────────────────────────────────────────────────────────────────────

def get_baseline_models(scale_pos_weight: float, has_xgb: bool,
                         seed: int = SEED) -> dict:
    """
    Return a dict of baseline model instances (unfitted).

    Parameters
    ----------
    scale_pos_weight : float — for XGBoost class imbalance weighting
    has_xgb          : bool  — XGBoost available
    seed             : int
    """
    models = {
        "Logistic Regression": LogisticRegression(
            C=0.8, max_iter=2000, solver="liblinear",
            class_weight="balanced", random_state=seed,
        ),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=7, min_samples_leaf=20,
            class_weight="balanced", random_state=seed,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=800, max_depth=20, min_samples_leaf=3,
            class_weight="balanced_subsample", random_state=seed, n_jobs=-1,
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=500, learning_rate=0.03, max_depth=6,
            subsample=0.85, min_samples_leaf=10, random_state=seed,
        ),
    }

    if has_xgb:
        from xgboost import XGBClassifier
        models["XGBoost"] = XGBClassifier(
            n_estimators=400, learning_rate=0.05, max_depth=5,
            subsample=0.9, colsample_bytree=0.9,
            reg_lambda=1.5, reg_alpha=0.2,
            scale_pos_weight=scale_pos_weight,
            eval_metric="logloss", random_state=seed, verbosity=0,
        )
    else:
        models["GradBoost (XGB sub)"] = GradientBoostingClassifier(
            n_estimators=400, learning_rate=0.04, max_depth=5,
            subsample=0.9, min_samples_leaf=12, random_state=seed,
        )

    return models


class _PreFittedWrapper:
    """Wraps an already-fitted pipeline so it can sit in a results dict."""

    def __init__(self, pipe):
        self._p = pipe

    def fit(self, X, y):
        return self

    def predict_proba(self, X):
        return self._p.predict_proba(X)

    def predict(self, X):
        return self._p.predict(X)

    feature_importances_ = None
