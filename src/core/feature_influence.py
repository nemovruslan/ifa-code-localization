"""Вагові коефіцієнти впливовості ознак навчених моделей
(метод чисельного збурення — аналіз чутливості, за А. Дяченком / школою
С. В. Голуба).

Ідея. Модель — це функція y = f(x), де x — вектор ознак (МВД), y = p(«свій»).
Для кожної точки експериментальних даних (кожного рядка матриці X) і кожної
ознаки j:
  1) фіксуємо базовий вихід  y_i = f(x_i);
  2) збурюємо лише ознаку j на Δ_j:  x_i' = x_i + Δ_j·e_j;
  3) міряємо зміну виходу  Δy_ij = f(x_i') − y_i  і ЇЇ ЗНАК;
  4) повертаємо ознаку й переходимо до наступної.
Коефіцієнт впливовості ознаки — усереднена по точках чутливість
|Δy_ij| / Δ_j; знак — переважний напрям зміни (−: при зростанні x_j вихід y
спадав). Ваги нормуються так, що Σ = 1.

Дві таблиці (як у А. Дяченка): коефіцієнти (величини) і знаки — незалежні.
Знак ознаки має символьний, а не змістовний характер: він лише вказує напрям.

Нулі. «Абсолютний нуль» — ознака, що взагалі не змінює вихід (стала колонка
або нульова чутливість): такі ознаки НЕ впливають (y ≡ const по цій осі).
«Неабсолютний нуль» — мала, але ненульова вага: ознака впливає слабко, але
її НЕ можна видаляти (видалення погіршує модель).

Порівняння моделей. За нормованими ваговими векторами моделей рахується
попарне середньоквадратичне відхилення (RMS) — міра несхожості моделей; це
дозволяє відбирати максимально несхожі моделі.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class InfluenceResult:
    feature_names: list                 # назви ознак (len = F)
    weights: np.ndarray                 # нормовані ваги, Σ = 1 (F,)
    signs: np.ndarray                   # знак напряму зміни ∈ {−1, 0, +1} (F,)
    raw: np.ndarray                     # сира чутливість (до нормування) (F,)
    sign_flip: np.ndarray               # частка точок зі зміною знака (F,) — «вихід за межі чутливості»
    absolute_zero: np.ndarray           # bool: ознака взагалі не впливає (F,)
    deltas: np.ndarray                  # крок збурення Δ_j по кожній ознаці (F,)

    def top(self, k: int = 20):
        """Індекси k найвпливовіших ознак (за спаданням ваги)."""
        return list(np.argsort(self.weights)[::-1][:k])

    def as_rows(self):
        """Рядки для таблиці: (ознака, вага, знак, сира, sign_flip, абс.нуль)."""
        rows = []
        for j in self.top(len(self.feature_names)):
            rows.append((
                self.feature_names[j],
                float(self.weights[j]),
                int(self.signs[j]),
                float(self.raw[j]),
                float(self.sign_flip[j]),
                bool(self.absolute_zero[j]),
            ))
        return rows


def _to_proba(predict, X):
    """Уніфікує оцінювач: приймає об'єкт із predict_proba або callable."""
    if hasattr(predict, "predict_proba"):
        y = predict.predict_proba(X)
    else:
        y = predict(X)
    return np.asarray(y, dtype=np.float64).reshape(-1)


def compute_influence(predict, X, feature_names=None,
                      rel_delta: float = 0.25, min_delta: float = 1e-6,
                      sign_eps: float = 1e-9) -> InfluenceResult:
    """Обчислює вагові коефіцієнти впливовості ознак.

    predict       — навчена модель (з predict_proba) або callable X→p∈[0,1].
    X             — матриця даних (N точок × F ознак).
    rel_delta     — крок збурення як частка σ ознаки (Δ_j = rel_delta·std_j).
    min_delta     — мінімальний крок для сталих/майже сталих ознак.
    """
    X = np.asarray(X, dtype=np.float64)
    n, f = X.shape
    if feature_names is None:
        feature_names = [f"x{j}" for j in range(f)]

    std = X.std(axis=0)
    deltas = np.maximum(min_delta, rel_delta * std)

    y0 = _to_proba(predict, X)          # базовий вихід у кожній точці

    raw = np.zeros(f)                   # усереднена |Δy|/Δ по точках
    signs = np.zeros(f, dtype=int)
    sign_flip = np.zeros(f)
    abs_zero = np.zeros(f, dtype=bool)

    for j in range(f):
        if std[j] == 0.0:
            # Стала ознака — рух по цій осі не має сенсу (абсолютний нуль)
            abs_zero[j] = True
            continue
        Xj = X.copy()
        Xj[:, j] += deltas[j]
        yj = _to_proba(predict, Xj)
        dy = yj - y0                    # зміна виходу в кожній точці
        sens = np.abs(dy) / deltas[j]   # чутливість |Δy|/Δ у кожній точці
        raw[j] = float(np.mean(sens))

        # Знак — переважний напрям; частка точок, де напрям протилежний
        pos = np.sum(dy > sign_eps)
        neg = np.sum(dy < -sign_eps)
        if pos == 0 and neg == 0:
            abs_zero[j] = True          # вихід не змінюється → не впливає
            signs[j] = 0
            continue
        signs[j] = 1 if pos >= neg else -1
        minority = min(pos, neg)
        sign_flip[j] = minority / max(1, pos + neg)

    total = raw.sum()
    weights = raw / total if total > 0 else np.full(f, 1.0 / f)

    return InfluenceResult(
        feature_names=list(feature_names), weights=weights, signs=signs,
        raw=raw, sign_flip=sign_flip, absolute_zero=abs_zero, deltas=deltas)


# ═══════════════════ Порівняння моделей за впливовістю ═════════════════

def rms_distance(w_a: np.ndarray, w_b: np.ndarray) -> float:
    """Середньоквадратичне відхилення двох вагових векторів (несхожість)."""
    a, b = np.asarray(w_a), np.asarray(w_b)
    m = min(len(a), len(b))
    return float(np.sqrt(np.mean((a[:m] - b[:m]) ** 2)))


def similarity_matrix(weight_vectors: list) -> np.ndarray:
    """Попарна матриця RMS-відстаней між ваговими векторами моделей."""
    m = len(weight_vectors)
    D = np.zeros((m, m))
    for i in range(m):
        for k in range(i + 1, m):
            d = rms_distance(weight_vectors[i], weight_vectors[k])
            D[i, k] = D[k, i] = d
    return D


def most_dissimilar(weight_vectors: list, k: int = 2) -> list:
    """Жадібний відбір k максимально несхожих моделей (max-min RMS).

    Повертає індекси обраних моделей.
    """
    m = len(weight_vectors)
    if m <= k:
        return list(range(m))
    D = similarity_matrix(weight_vectors)
    # стартуємо з найвіддаленішої пари
    i, j = np.unravel_index(np.argmax(D), D.shape)
    chosen = [int(i), int(j)]
    while len(chosen) < k:
        best, best_gain = -1, -1.0
        for c in range(m):
            if c in chosen:
                continue
            gain = min(D[c, s] for s in chosen)   # відстань до найближчого обраного
            if gain > best_gain:
                best_gain, best = gain, c
        if best < 0:
            break
        chosen.append(best)
    return chosen