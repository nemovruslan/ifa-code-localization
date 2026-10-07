"""Двопоказникове оцінювання: best/avg × рівень вікон/класів + перевага P.

- рівень вікон: частка правильно класифікованих вікон тесту;
- рівень класів: мажоритарне голосування вікон, що належать одному класу;
- best — показник моделі-чемпіона турніру (найкраща за вікнами);
- avg  — середнє по всіх успішних моделях;
- P = ((A_adv − A_ground) / A_ground) · 100% — перевага crosslink над baseline.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class VariantResult:
    window_best: float = float("nan")
    window_avg: float = float("nan")
    class_best: float = float("nan")
    class_avg: float = float("nan")
    n_features: int = 0
    per_model_window_acc: dict = field(default_factory=dict)   # {model: acc | None}
    per_model_class_acc: dict = field(default_factory=dict)
    champion: str = ""

    def to_dict(self) -> dict:
        return {
            "window_best": _nan_none(self.window_best),
            "window_avg": _nan_none(self.window_avg),
            "class_best": _nan_none(self.class_best),
            "class_avg": _nan_none(self.class_avg),
            "n_features": self.n_features,
            "champion": self.champion,
            "per_model_window_acc": self.per_model_window_acc,
            "per_model_class_acc": self.per_model_class_acc,
        }

    @staticmethod
    def from_dict(d: dict) -> "VariantResult":
        v = VariantResult()
        v.window_best = _none_nan(d.get("window_best"))
        v.window_avg = _none_nan(d.get("window_avg"))
        v.class_best = _none_nan(d.get("class_best"))
        v.class_avg = _none_nan(d.get("class_avg"))
        v.n_features = d.get("n_features", 0)
        v.champion = d.get("champion", "")
        v.per_model_window_acc = d.get("per_model_window_acc", {})
        v.per_model_class_acc = d.get("per_model_class_acc", {})
        return v


def _nan_none(x):
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else x


def _none_nan(x):
    return float("nan") if x is None else x


def window_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(y_true == y_pred)) if len(y_true) else float("nan")


def class_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Мажоритарне голосування вікон кожного справжнього класу."""
    if len(y_true) == 0:
        return float("nan")
    classes = np.unique(y_true)
    correct = 0
    for cls in classes:
        votes = y_pred[y_true == cls]
        values, counts = np.unique(votes, return_counts=True)
        predicted = values[counts.argmax()]
        if predicted == cls:
            correct += 1
    return correct / len(classes)


def summarize_variant(per_model_preds: dict, y_true: np.ndarray,
                      n_features: int) -> VariantResult:
    """per_model_preds: {model: y_pred | None (модель впала)}."""
    v = VariantResult(n_features=n_features)
    for model, preds in per_model_preds.items():
        if preds is None:
            v.per_model_window_acc[model] = None
            v.per_model_class_acc[model] = None
        else:
            v.per_model_window_acc[model] = window_accuracy(y_true, preds)
            v.per_model_class_acc[model] = class_accuracy(y_true, preds)

    ok = {m: a for m, a in v.per_model_window_acc.items() if a is not None}
    if not ok:
        return v
    v.champion = max(ok, key=ok.get)
    v.window_best = ok[v.champion]
    v.class_best = v.per_model_class_acc[v.champion]
    v.window_avg = float(np.mean(list(ok.values())))
    cls_ok = [a for a in v.per_model_class_acc.values() if a is not None]
    v.class_avg = float(np.mean(cls_ok))
    return v


ADVANTAGE_KEYS = ["P_window_best", "P_window_avg", "P_class_best", "P_class_avg"]


def advantage(baseline: VariantResult, crosslink: VariantResult) -> dict:
    """P = ((A_adv − A_ground) / A_ground) · 100% для кожного з 4 показників."""
    pairs = {
        "P_window_best": (baseline.window_best, crosslink.window_best),
        "P_window_avg": (baseline.window_avg, crosslink.window_avg),
        "P_class_best": (baseline.class_best, crosslink.class_best),
        "P_class_avg": (baseline.class_avg, crosslink.class_avg),
    }
    out = {}
    for key, (ground, adv) in pairs.items():
        if ground is None or adv is None or np.isnan(ground) or np.isnan(adv) or ground == 0:
            out[key] = None
        else:
            out[key] = (adv - ground) / ground * 100.0
    return out


def mean_std(values: list) -> tuple:
    """Середнє та стандартне відхилення, ігноруючи None/NaN."""
    vals = [v for v in values if v is not None and not (isinstance(v, float) and np.isnan(v))]
    if not vals:
        return None, None
    return float(np.mean(vals)), float(np.std(vals))
