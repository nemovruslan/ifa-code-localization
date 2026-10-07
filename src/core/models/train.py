"""Навчання та оцінка однієї моделі турніру.

train_and_predict(...) повертає прогнозовані мітки класів на тесті —
з них tournament/evaluation рахують точність вікон та класів.

GMDH (МГУА) Івахненка портовано з наявного train.py застосунку;
для багатокласового режиму — ансамбль one-vs-rest.
"""
from __future__ import annotations

import numpy as np

from . import zoo


def set_seeds(seed: int) -> None:
    """Ініціалізує всі джерела випадковості (відтворюваність)."""
    import random
    random.seed(seed)
    np.random.seed(seed)
    try:
        import tensorflow as tf
        tf.keras.utils.set_random_seed(seed)
    except ImportError:
        pass


def train_and_predict(model_name: str, X_tr: np.ndarray, y_tr: np.ndarray,
                      X_te: np.ndarray, n_classes: int,
                      epochs: int, batch_size: int, seed: int) -> np.ndarray:
    """Навчає модель і повертає прогнозовані мітки класів для X_te (int)."""
    set_seeds(seed)

    if model_name == zoo.GMDH_NAME:
        clf = GMDHClassifier(n_classes=n_classes, seed=seed)
        clf.fit(X_tr, y_tr)
        return clf.predict(X_te)

    import tensorflow as tf

    model = zoo.build(model_name, X_tr.shape[1], n_classes)
    early = tf.keras.callbacks.EarlyStopping(
        monitor="loss", patience=5, restore_best_weights=True, verbose=0)
    model.fit(X_tr, y_tr.astype(np.float32 if n_classes <= 2 else np.int32),
              epochs=epochs,
              batch_size=max(1, min(batch_size, len(X_tr))),
              callbacks=[early],
              verbose=0)
    probs = model.predict(X_te, verbose=0)
    tf.keras.backend.clear_session()
    if n_classes <= 2:
        return (probs.reshape(-1) >= 0.5).astype(np.int64)
    return probs.argmax(axis=1).astype(np.int64)


# ═══════════════════════════════════════════════════════════════════════
#  GMDH — Метод групового врахування аргументів (Івахненко)
# ═══════════════════════════════════════════════════════════════════════

def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def _fit_node(xi, xj, y):
    """Квадратичний поліном: y = a0 + a1*xi + a2*xj + a3*xi*xj + a4*xi² + a5*xj²"""
    Xp = np.column_stack([np.ones(len(xi)), xi, xj, xi * xj, xi ** 2, xj ** 2])
    coeffs, _, _, _ = np.linalg.lstsq(Xp, y, rcond=None)
    return coeffs


def _eval_node(xi, xj, coeffs):
    Xp = np.column_stack([np.ones(len(xi)), xi, xj, xi * xj, xi ** 2, xj ** 2])
    return Xp @ coeffs


def _select_pairs(n_features, max_pairs=600, seed=42):
    pairs = [(i, j) for i in range(n_features) for j in range(i + 1, n_features)]
    if len(pairs) > max_pairs:
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(pairs), max_pairs, replace=False)
        pairs = [pairs[k] for k in idx]
    return pairs


def _gmdh_train(X_tr, y_tr, X_val, y_val, n_layers=2, n_best=15,
                max_pairs=600, seed=42):
    layers = []
    cur_tr = X_tr.astype(np.float64)
    cur_val = X_val.astype(np.float64)
    for _ in range(n_layers):
        n_feat = cur_tr.shape[1]
        if n_feat < 2:
            break
        nodes = []
        for (i, j) in _select_pairs(n_feat, max_pairs, seed):
            try:
                c = _fit_node(cur_tr[:, i], cur_tr[:, j], y_tr)
                vp = _eval_node(cur_val[:, i], cur_val[:, j], c)
                mse = np.mean((vp - y_val) ** 2)
                if np.isfinite(mse):
                    nodes.append((i, j, c, mse))
            except Exception:
                pass
        if not nodes:
            break
        nodes.sort(key=lambda x: x[3])
        layer = [(i, j, c) for i, j, c, _ in nodes[:n_best]]
        layers.append(layer)
        cur_tr = np.column_stack([_eval_node(cur_tr[:, i], cur_tr[:, j], c)
                                  for i, j, c in layer])
        cur_val = np.column_stack([_eval_node(cur_val[:, i], cur_val[:, j], c)
                                   for i, j, c in layer])
    return layers


def _gmdh_predict(X, layers):
    cur = X.astype(np.float64)
    for layer in layers:
        cur = np.column_stack([_eval_node(cur[:, i], cur[:, j], c)
                               for i, j, c in layer])
    return _sigmoid(cur[:, 0])


class GMDHClassifier:
    """GMDH-класифікатор: бінарний або one-vs-rest для багатокласового."""

    def __init__(self, n_classes: int, seed: int = 42):
        self.n_classes = n_classes
        self.seed = seed
        self._models = []      # список (клас, layers, majority_fallback)

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        rng = np.random.default_rng(self.seed)
        n = len(X)
        idx = rng.permutation(n)
        split = max(1, int(0.8 * n))
        tr, val = idx[:split], idx[split:]
        if len(val) == 0:
            tr = val = idx

        targets = [1] if self.n_classes <= 2 else list(range(self.n_classes))
        self._models = []
        for cls in targets:
            yb = (y == cls).astype(np.float64)
            layers = _gmdh_train(X[tr], yb[tr], X[val], yb[val], seed=self.seed)
            majority = float(np.mean(yb))
            self._models.append((cls, layers, majority))

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.n_classes <= 2:
            return (self.predict_proba(X) >= 0.5).astype(np.int64)
        scores = np.zeros((len(X), self.n_classes))
        for cls, layers, majority in self._models:
            scores[:, cls] = _gmdh_predict(X, layers) if layers \
                else np.full(len(X), majority)
        return scores.argmax(axis=1).astype(np.int64)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Імовірність класу 1 (лише бінарний режим)."""
        _, layers, majority = self._models[0]
        return _gmdh_predict(X, layers) if layers \
            else np.full(len(X), majority)


# ═══════════════════════════════════════════════════════════════════════
#  Бінарний оцінювач з імовірнісним виходом (для методу локалізації)
# ═══════════════════════════════════════════════════════════════════════

class BinaryScorer:
    """Навчена бінарна модель з predict_proba(X) → p(клас 1) ∈ [0,1]."""

    def __init__(self, model_name: str, keras_model=None, gmdh=None):
        self.model_name = model_name
        self._keras = keras_model
        self._gmdh = gmdh

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if self._gmdh is not None:
            return np.asarray(self._gmdh.predict_proba(X), dtype=np.float64)
        probs = self._keras.predict(X, verbose=0)
        return np.asarray(probs, dtype=np.float64).reshape(-1)


def train_binary_scorer(model_name: str, X_tr: np.ndarray, y_tr: np.ndarray,
                        epochs: int, batch_size: int, seed: int) -> BinaryScorer:
    """Навчає бінарну модель і повертає оцінювач з імовірнісним виходом.

    Модель лишається в пам'яті процесу (метод локалізації багато разів
    викликає predict_proba на вікнах — окремі процеси були б надто повільні).
    """
    set_seeds(seed)

    if model_name == zoo.GMDH_NAME:
        clf = GMDHClassifier(n_classes=2, seed=seed)
        clf.fit(X_tr, y_tr)
        return BinaryScorer(model_name, gmdh=clf)

    import tensorflow as tf

    model = zoo.build(model_name, X_tr.shape[1], 2)
    early = tf.keras.callbacks.EarlyStopping(
        monitor="loss", patience=5, restore_best_weights=True, verbose=0)
    model.fit(X_tr, y_tr.astype(np.float32),
              epochs=epochs,
              batch_size=max(1, min(batch_size, len(X_tr))),
              callbacks=[early],
              verbose=0)
    return BinaryScorer(model_name, keras_model=model)
