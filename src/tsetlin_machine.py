"""
tsetlin_machine.py
==================
Pure-Python Tsetlin Machine implementation for binary tabular classification.

Architecture
------------
- TsetlinAutomaton  : single automaton with 2*n_states states
- TsetlinClause     : one conjunction over binary literals
- TsetlinMachine    : full classifier with multi-threshold booleanization

Scalability Note
----------------
The pure-Python automaton loop is O(n * epochs * clauses * features).
At 30,000 rows and 100 epochs, training takes several hours.
The default subsample=2000 reflects TM's genuine scalability limitation
on financial-scale data without C/GPU extensions.
"""

import random
import numpy as np
import pandas as pd


# ─────────────────────────────────────────────────────────────────────────────
class TsetlinAutomaton:
    """Single Tsetlin Automaton with 2*n_states states."""

    __slots__ = ("state", "n")

    def __init__(self, n: int = 10) -> None:
        self.n = n
        self.state = n  # start in the middle (action = 0)

    @property
    def action(self) -> int:
        return 1 if self.state > self.n else 0

    def reward(self) -> None:
        self.state = min(self.state + 1, 2 * self.n)

    def penalize(self) -> None:
        self.state = max(self.state - 1, 1)


# ─────────────────────────────────────────────────────────────────────────────
class TsetlinClause:
    """One clause over *nf* binary literals (positive + negated)."""

    __slots__ = ("nf", "tas")

    def __init__(self, nf: int, n: int = 10) -> None:
        self.nf = nf
        self.tas = [TsetlinAutomaton(n) for _ in range(2 * nf)]

    def evaluate(self, x: np.ndarray) -> int:
        """Return 1 if clause is satisfied, else 0."""
        for j in range(self.nf):
            if self.tas[2 * j].action == 1 and x[j] == 0:
                return 0
            if self.tas[2 * j + 1].action == 1 and x[j] == 1:
                return 0
        return 1


# ─────────────────────────────────────────────────────────────────────────────
class TsetlinMachine:
    """
    Tsetlin Machine binary classifier.

    Parameters
    ----------
    nc : int
        Number of clauses (half positive, half negative).
    s : float
        Specificity parameter — controls how aggressively literals are included.
    T : int
        Voting threshold (clamped class sum range: [-T, T]).
    n_ta : int
        Number of states per automaton (actual states = 2*n_ta).
    epochs : int
        Training epochs.
    n_thresholds : int
        Number of booleanization thresholds per feature (percentile-based).
    subsample : int or None
        Stratified subsample size for tractability. None = use full data.
    seed : int
        Random seed for reproducibility.
    """

    def __init__(
        self,
        nc: int = 40,
        s: float = 4.0,
        T: int = 40,
        n_ta: int = 10,
        epochs: int = 100,
        n_thresholds: int = 3,
        subsample: int = 2000,
        seed: int = 42,
    ) -> None:
        self.nc = nc
        self.s = s
        self.T = T
        self.n_ta = n_ta
        self.epochs = epochs
        self.n_thresholds = n_thresholds
        self.subsample = subsample
        self.seed = seed
        self.clauses_pos = None
        self.clauses_neg = None
        self._thresholds = None

    # ── Booleanization ────────────────────────────────────────────────────────

    def _build_thresholds(self, X: np.ndarray) -> None:
        qs = np.linspace(
            100 / (self.n_thresholds + 1),
            100 * self.n_thresholds / (self.n_thresholds + 1),
            self.n_thresholds,
        )
        self._thresholds = [
            np.unique(np.percentile(X[:, j], qs)) for j in range(X.shape[1])
        ]

    def _booleanize(self, X: np.ndarray) -> np.ndarray:
        bits = []
        for j, thrs in enumerate(self._thresholds):
            for t in thrs:
                bits.append((X[:, j] >= t).astype(np.int8))
        return np.stack(bits, axis=1)

    # ── Training ──────────────────────────────────────────────────────────────

    def fit(self, X: np.ndarray, y: np.ndarray) -> "TsetlinMachine":
        rng = np.random.default_rng(self.seed)
        random.seed(self.seed)

        # Stratified subsample
        if self.subsample and len(X) > self.subsample:
            idx0 = np.where(y == 0)[0]
            idx1 = np.where(y == 1)[0]
            n1 = min(self.subsample // 2, len(idx1))
            n0 = min(self.subsample - n1, len(idx0))
            sel = np.concatenate(
                [rng.choice(idx0, n0, replace=False), rng.choice(idx1, n1, replace=False)]
            )
            rng.shuffle(sel)
            X, y = X[sel], y[sel]

        self._build_thresholds(X)
        Xb = self._booleanize(X)
        nf = Xb.shape[1]

        self.clauses_pos = [TsetlinClause(nf, self.n_ta) for _ in range(self.nc)]
        self.clauses_neg = [TsetlinClause(nf, self.n_ta) for _ in range(self.nc)]

        all_clauses = (
            [(c, +1) for c in self.clauses_pos] + [(c, -1) for c in self.clauses_neg]
        )

        for _ in range(self.epochs):
            for idx in rng.permutation(len(Xb)):
                xb = Xb[idx]
                yi = int(y[idx])
                u = int(np.clip(self._class_sum(xb), -self.T, self.T))
                p_fb = (
                    (self.T - u) if yi == 1 else (self.T + u)
                ) / (2 * self.T)
                if random.random() >= p_fb:
                    continue
                for clause, polarity in all_clauses:
                    out = clause.evaluate(xb)
                    correct = (polarity == 1 and yi == 1) or (polarity == -1 and yi == 0)
                    for j in range(nf):
                        ta_p = clause.tas[2 * j]
                        ta_n = clause.tas[2 * j + 1]
                        if correct and out == 1:
                            if xb[j] == 1 and random.random() < 1.0 / self.s:
                                ta_p.reward()
                            elif xb[j] == 0:
                                ta_p.penalize()
                            if (1 - xb[j]) == 1 and random.random() < 1.0 / self.s:
                                ta_n.reward()
                            elif (1 - xb[j]) == 0:
                                ta_n.penalize()
                        elif not correct and out == 1:
                            if xb[j] == 0 and ta_p.action == 1:
                                ta_p.penalize()
                            if (1 - xb[j]) == 0 and ta_n.action == 1:
                                ta_n.penalize()
        return self

    # ── Inference ─────────────────────────────────────────────────────────────

    def _class_sum(self, xb: np.ndarray) -> int:
        return int(sum(c.evaluate(xb) for c in self.clauses_pos)) - int(
            sum(c.evaluate(xb) for c in self.clauses_neg)
        )

    def predict(self, X: np.ndarray) -> np.ndarray:
        Xb = self._booleanize(X)
        return np.array(
            [1 if self._class_sum(Xb[i]) >= 0 else 0 for i in range(len(Xb))]
        )

    def predict_proba_soft(self, X: np.ndarray) -> np.ndarray:
        """
        Soft score: normalized class sum in [0, 1].
        Not a calibrated probability — for ROC/AUC comparison only.
        """
        Xb = self._booleanize(X)
        raw = np.array(
            [self._class_sum(Xb[i]) for i in range(len(Xb))], dtype=float
        )
        lo, hi = raw.min(), raw.max()
        if hi == lo:
            return np.full(len(X), 0.5)
        return (raw - lo) / (hi - lo)

    def feature_importance(self, feature_names: list) -> pd.Series:
        """Proxy importance: count literal inclusions per raw feature."""
        imp = {f: 0 for f in feature_names}
        for clause in self.clauses_pos + self.clauses_neg:
            bit = 0
            for j, fname in enumerate(feature_names):
                if j < len(self._thresholds):
                    for _ in self._thresholds[j]:
                        if bit < clause.nf:
                            if (
                                clause.tas[2 * bit].action == 1
                                or clause.tas[2 * bit + 1].action == 1
                            ):
                                imp[fname] += 1
                        bit += 1
        return pd.Series(imp).sort_values(ascending=False)
