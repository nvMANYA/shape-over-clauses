"""
tests/test_tsetlin.py
=====================
Unit tests for the TsetlinMachine implementation.

Run with:
    python -m pytest tests/ -v
"""

import numpy as np
import pytest
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from tsetlin_machine import TsetlinAutomaton, TsetlinClause, TsetlinMachine


# ─────────────────────────────────────────────────────────────────────────────
# TsetlinAutomaton
# ─────────────────────────────────────────────────────────────────────────────

class TestTsetlinAutomaton:
    def test_initial_state(self):
        ta = TsetlinAutomaton(n=10)
        assert ta.state == 10

    def test_initial_action(self):
        ta = TsetlinAutomaton(n=10)
        assert ta.action == 0  # state == n → action 0

    def test_reward_increases_state(self):
        ta = TsetlinAutomaton(n=10)
        ta.reward()
        assert ta.state == 11
        assert ta.action == 1

    def test_penalize_decreases_state(self):
        ta = TsetlinAutomaton(n=10)
        ta.penalize()
        assert ta.state == 9

    def test_state_clamp_upper(self):
        ta = TsetlinAutomaton(n=5)
        for _ in range(20):
            ta.reward()
        assert ta.state == 10  # clamped at 2*n

    def test_state_clamp_lower(self):
        ta = TsetlinAutomaton(n=5)
        for _ in range(20):
            ta.penalize()
        assert ta.state == 1  # clamped at 1


# ─────────────────────────────────────────────────────────────────────────────
# TsetlinClause
# ─────────────────────────────────────────────────────────────────────────────

class TestTsetlinClause:
    def test_evaluate_all_inactive_returns_one(self):
        # Default state: all automata action=0 → no literal included → clause satisfied
        clause = TsetlinClause(nf=4, n=10)
        x = np.array([0, 1, 0, 1], dtype=np.int8)
        assert clause.evaluate(x) == 1

    def test_evaluate_literal_blocks(self):
        clause = TsetlinClause(nf=2, n=10)
        # Force ta[0] (positive literal for feature 0) to action=1
        for _ in range(15):
            clause.tas[0].reward()
        assert clause.tas[0].action == 1
        # Now x[0]=0 should block the clause
        x = np.array([0, 1], dtype=np.int8)
        assert clause.evaluate(x) == 0
        # x[0]=1 should not block on that literal
        x2 = np.array([1, 1], dtype=np.int8)
        assert clause.evaluate(x2) == 1


# ─────────────────────────────────────────────────────────────────────────────
# TsetlinMachine
# ─────────────────────────────────────────────────────────────────────────────

class TestTsetlinMachine:
    @pytest.fixture
    def simple_data(self):
        """Linearly separable toy data."""
        np.random.seed(42)
        n = 200
        X0 = np.random.uniform(0, 0.4, (n // 2, 3))
        X1 = np.random.uniform(0.6, 1.0, (n // 2, 3))
        X = np.vstack([X0, X1])
        y = np.array([0] * (n // 2) + [1] * (n // 2))
        return X, y

    def test_fit_predict_shape(self, simple_data):
        X, y = simple_data
        tm = TsetlinMachine(nc=10, epochs=5, subsample=None, seed=42)
        tm.fit(X, y)
        preds = tm.predict(X)
        assert preds.shape == (len(X),)
        assert set(preds).issubset({0, 1})

    def test_predict_proba_soft_range(self, simple_data):
        X, y = simple_data
        tm = TsetlinMachine(nc=10, epochs=5, subsample=None, seed=42)
        tm.fit(X, y)
        proba = tm.predict_proba_soft(X)
        assert proba.shape == (len(X),)
        assert proba.min() >= 0.0
        assert proba.max() <= 1.0

    def test_subsample_works(self, simple_data):
        X, y = simple_data
        tm = TsetlinMachine(nc=10, epochs=3, subsample=50, seed=42)
        tm.fit(X, y)  # Should not raise
        preds = tm.predict(X)
        assert preds.shape == (len(X),)

    def test_feature_importance_keys(self, simple_data):
        X, y = simple_data
        tm = TsetlinMachine(nc=10, epochs=3, subsample=None, seed=42)
        tm.fit(X, y)
        names = ["feat_A", "feat_B", "feat_C"]
        imp = tm.feature_importance(names)
        assert list(imp.index) == sorted(names, key=lambda k: imp[k], reverse=True)

    def test_reproducibility(self, simple_data):
        X, y = simple_data
        tm1 = TsetlinMachine(nc=10, epochs=5, subsample=None, seed=0)
        tm2 = TsetlinMachine(nc=10, epochs=5, subsample=None, seed=0)
        tm1.fit(X, y)
        tm2.fit(X, y)
        np.testing.assert_array_equal(tm1.predict(X), tm2.predict(X))

    def test_learns_separable(self, simple_data):
        """TM should get >60% accuracy on clearly separable data."""
        X, y = simple_data
        tm = TsetlinMachine(nc=20, epochs=20, subsample=None, seed=42)
        tm.fit(X, y)
        from sklearn.metrics import accuracy_score
        acc = accuracy_score(y, tm.predict(X))
        assert acc > 0.60, f"Expected >60% on separable data, got {acc:.2%}"
