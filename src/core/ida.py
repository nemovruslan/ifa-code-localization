"""Побудова МВД (масиву вхідних даних, IDA).

Матриця: рядки = вікна, стовпці = ознаки адаптивного словника,
значення = показники інформативності P_i (%). Мітка рядка = автор (клас).
"""
from __future__ import annotations

import numpy as np

from .tis import informativeness


def build_ida(per_window_counts: list, window_lens: list,
              dictionary: list, normalize: bool = False) -> np.ndarray:
    """Повертає матрицю float32 [n_windows, len(dictionary)]."""
    index = {f: j for j, f in enumerate(dictionary)}
    X = np.zeros((len(per_window_counts), len(dictionary)), dtype=np.float32)
    for i, (counts, wl) in enumerate(zip(per_window_counts, window_lens)):
        for f, p in informativeness(counts, wl).items():
            j = index.get(f)
            if j is not None:
                X[i, j] = p
    if normalize and X.size:
        col_max = X.max(axis=0)
        col_max[col_max == 0] = 1.0
        X = X / col_max
    return X
