"""Турнір моделей: усі архітектури навчаються з однаковими гіперпараметрами
на одному й тому самому МВД (чесне порівняння).

Ізоляція помилок: виняток у навчанні окремої моделі не зупиняє турнір —
помилка логується, прогнози моделі = None (у звіті N/A).
"""
from __future__ import annotations

import logging

import numpy as np

from .models import zoo
from .models.train import train_and_predict

log = logging.getLogger("authorship")


def run_tournament(model_names: list, X_tr: np.ndarray, y_tr: np.ndarray,
                   X_te: np.ndarray, n_classes: int, epochs: int,
                   batch_size: int, seed: int, progress=None) -> dict:
    """Повертає {model_name: y_pred (np.ndarray) | None}."""
    preds = {}
    total = len(model_names)
    for j, name in enumerate(model_names):
        if progress:
            progress(f"модель {j + 1}/{total}: {name}", (j + 1) / max(total, 1))
        try:
            preds[name] = train_and_predict(
                name, X_tr, y_tr, X_te, n_classes, epochs, batch_size, seed)
        except Exception as ex:
            log.error("Модель '%s' впала: %s", name, ex)
            preds[name] = None
    return preds


def default_models(requested: list) -> list:
    return zoo.resolve_models(requested)
