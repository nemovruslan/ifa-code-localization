"""Експериментальний конвеєр методу стійкої посимвольної локалізації.

Схема одного прогону для пари авторів (A = «свій», B = «чужий»):
  1. Файли обох авторів діляться на train / held-out (за файлами — без
     витоку; held-out ідуть на суміші).
  2. Для кожного шару канонікалізації ℓ: train-текст → шар ℓ → вікна →
     ознаки → адаптивний словник (МІД) → колектив бінарних моделей;
     валідація за файлами → ваги моделей (log-odds) і вага шару λ_ℓ.
  3. Синтетичні суміші з held-out файлів (base = A, донор = B).
  4. Для кожної суміші: перекривні вікна → оцінка кожного шару →
     злиття Σλ_ℓ·p_ℓ → посимвольний профіль → гістерезисна сегментація.
  5. Метрики проти еталонної маски; агрегація по сумішах/повторах.
  6. Опційно — «атакована» суміш (канонікалізація всього файлу
     нападником) для вимірювання стійкості.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .canonical import apply_layer
from .features.baseline import BaselineExtractor
from .features.crosslinks import CrossLinkExtractor
from .ida import build_ida
from .models.train import train_binary_scorer
from .models import zoo
from .segmentation import (LocalizationParams, evaluate_localization,
                           localize, make_mixture)
from .tis import build_adaptive_dictionary, informativeness
from .windows import split_windows

log = logging.getLogger("authorship")

# Компактний склад колективу для локалізації (навчання в одному процесі)
DEFAULT_LOCALIZATION_MODELS = [
    zoo.GMDH_NAME, "TF_Dense_Standard", "TF_Dense_Shallow",
]


@dataclass
class LocalizationExpConfig:
    window_size: int = 500
    stride: int = 125
    tis_threshold: float = 5.0
    filter_mode: str = "AVG"
    crosslink_ranks: list = field(default_factory=lambda: [1, 2, 3])
    crosslink_max_distance: int = None      # None = класичні (всі пари)
    models: list = field(default_factory=lambda: list(DEFAULT_LOCALIZATION_MODELS))
    layers: list = field(default_factory=lambda: ["L0"])   # ["L0","L1","L2","L3"] — повний спектр
    epochs: int = 25
    batch_size: int = 32
    held_fraction: float = 0.3              # частка файлів на суміші
    val_fraction: float = 0.25              # частка train-файлів на валідацію
    train_fraction: float = 1.0             # частка train-файлів для навчання (криві навчання)
    n_mixtures: int = 5                     # скільки сумішей згенерувати
    n_inserts: int = 3
    insert_min: int = 300
    insert_max: int = 1200
    seed: int = 42
    t_low: float = 0.4
    t_high: float = 0.6
    min_segment: int = 250
    median_h: int = 1
    fusion: str = "logodds"                 # logodds | uniform | min

    def localization_params(self) -> LocalizationParams:
        return LocalizationParams(
            window_size=self.window_size, stride=self.stride,
            median_h=self.median_h, t_low=self.t_low, t_high=self.t_high,
            min_segment=self.min_segment)


# ═══════════════ Ознаки вікна (спільні з МВД-конвеєром) ════════════════

def _make_extractors(cfg: LocalizationExpConfig):
    ex = [BaselineExtractor()]
    if cfg.crosslink_ranks:
        ex.append(CrossLinkExtractor(ranks=cfg.crosslink_ranks,
                                     max_distance=cfg.crosslink_max_distance))
    return ex


def _window_counts(window: str, extractors) -> dict:
    merged = {}
    for e in extractors:
        merged.update(e.extract(window))
    return merged


def _windows_of_files(paths, cfg, layer: str):
    """Вікна train-файлів шару: (counts, lens, group_ids)."""
    counts, lens, groups = [], [], []
    for gi, p in enumerate(paths):
        text = Path(p).read_text(encoding="utf-8", errors="replace")
        text = apply_layer(text, layer)
        for w in split_windows(text, cfg.window_size):
            counts.append(w)
            groups.append(gi)
    extractors = _make_extractors(cfg)
    counts = [_window_counts(w, extractors) for w in counts]
    lens = [cfg.window_size] * len(counts)
    return counts, lens, groups, extractors


# ═══════════════ Оцінювач одного шару ══════════════════════════════════

class LayerScorer:
    """Словник + колектив моделей одного шару канонікалізації."""

    def __init__(self, layer: str, dictionary, extractors, scorers, weights,
                 val_accuracy: float):
        self.layer = layer
        self.dictionary = dictionary
        self.extractors = extractors
        self.scorers = scorers          # list[BinaryScorer]
        self.weights = weights          # нормалізовані ваги моделей
        self.val_accuracy = val_accuracy

    def score_windows(self, windows) -> np.ndarray:
        """p(«свій») для списку вікон ОРИГІНАЛЬНОГО тексту."""
        canon = [apply_layer(w, self.layer) for w in windows]
        counts = [_window_counts(w, self.extractors) for w in canon]
        lens = [max(1, len(w)) for w in canon]
        X = build_ida(counts, lens, self.dictionary)
        acc = np.zeros(len(windows), dtype=np.float64)
        for scorer, w in zip(self.scorers, self.weights):
            acc += w * scorer.predict_proba(X)
        return acc


class LayeredScorer:
    """Злиття оцінок шарів канонікалізації.

    fusion:
      "logodds" — зважене середнє з λ_ℓ = log-odds валідаційної точності
                  шару (шар, сильніший на чистих даних, важить більше);
      "uniform" — просте середнє (кожен шар рівноправний — вигідно під
                  атакою, коли «сильний» на чистих даних шар зламано);
      "min"     — песимістичне злиття: p = min по шарах (фрагмент чужий,
                  якщо ХОЧ ОДИН шар це бачить; підвищує recall під атакою).
    """

    def __init__(self, layer_scorers, layer_weights, fusion: str = "logodds"):
        self.layer_scorers = layer_scorers
        self.layer_weights = layer_weights
        self.fusion = fusion

    def __call__(self, windows):
        per_layer = [ls.score_windows(windows) for ls in self.layer_scorers]
        if len(per_layer) == 1:
            return per_layer[0]
        stacked = np.vstack(per_layer)
        if self.fusion == "min":
            return stacked.min(axis=0)
        if self.fusion == "uniform":
            return stacked.mean(axis=0)
        total = sum(self.layer_weights)
        if total <= 0:
            return stacked.mean(axis=0)
        w = np.array(self.layer_weights).reshape(-1, 1)
        return (stacked * w).sum(axis=0) / total


def _log_odds(acc: float) -> float:
    a = min(0.99, max(0.01, acc))
    return max(0.0, float(np.log(a / (1 - a))))


# ═══════════════ Навчання оцінювача пари авторів ═══════════════════════

def train_pair_scorer(own_files, foreign_files, cfg: LocalizationExpConfig,
                      progress=None) -> LayeredScorer:
    """Навчає багатошаровий оцінювач «A проти B» (за файлами, без витоку)."""
    def report(msg):
        if progress:
            progress(msg)
        log.info(msg)

    layer_scorers = []
    layer_weights = []
    rng = np.random.default_rng(cfg.seed)

    for layer in cfg.layers:
        report(f"шар {layer}: ознаки та словник...")
        own_c, own_l, own_g, extractors = _windows_of_files(own_files, cfg, layer)
        for_c, for_l, for_g, _ = _windows_of_files(foreign_files, cfg, layer)

        counts = own_c + for_c
        lens = own_l + for_l
        y = np.array([1] * len(own_c) + [0] * len(for_c), dtype=np.int64)
        # group id: (клас, файл) — валідація цілими файлами
        groups = [("A", g) for g in own_g] + [("B", g) for g in for_g]

        dictionary = build_adaptive_dictionary(counts, lens,
                                               cfg.tis_threshold, cfg.filter_mode)
        if not dictionary:
            log.warning("Шар %s: порожній словник — пропущено", layer)
            continue
        X = build_ida(counts, lens, dictionary)

        # Валідація за файлами
        uniq = sorted(set(groups))
        rng.shuffle(uniq)
        n_val = max(1, int(round(len(uniq) * cfg.val_fraction)))
        val_groups = set(uniq[:n_val])
        val_idx = np.array([i for i, g in enumerate(groups) if g in val_groups])
        tr_idx = np.array([i for i, g in enumerate(groups) if g not in val_groups])
        if len(set(y[tr_idx])) < 2 or len(val_idx) == 0:
            tr_idx = val_idx = np.arange(len(y))

        scorers, model_weights, val_accs = [], [], []
        for mi, name in enumerate(cfg.models):
            report(f"шар {layer}: модель {mi + 1}/{len(cfg.models)} ({name})...")
            try:
                s = train_binary_scorer(name, X[tr_idx], y[tr_idx],
                                        cfg.epochs, cfg.batch_size, cfg.seed)
                pv = s.predict_proba(X[val_idx])
                acc = float(np.mean((pv >= 0.5).astype(int) == y[val_idx]))
                scorers.append(s)
                model_weights.append(_log_odds(acc))
                val_accs.append(acc)
            except Exception as ex:
                log.error("Шар %s, модель %s впала: %s", layer, name, ex)
        if not scorers:
            continue
        wsum = sum(model_weights)
        model_weights = [w / wsum for w in model_weights] if wsum > 0 \
            else [1.0 / len(scorers)] * len(scorers)

        ens_pv = np.zeros(len(val_idx))
        for s, w in zip(scorers, model_weights):
            ens_pv += w * s.predict_proba(X[val_idx])
        ens_acc = float(np.mean((ens_pv >= 0.5).astype(int) == y[val_idx]))
        report(f"шар {layer}: словник {len(dictionary)}, "
               f"точність ансамблю на валідації {ens_acc * 100:.1f}%")

        layer_scorers.append(LayerScorer(layer, dictionary, extractors,
                                         scorers, model_weights, ens_acc))
        layer_weights.append(_log_odds(ens_acc))

    if not layer_scorers:
        raise RuntimeError("Жоден шар не навчився (порожні словники/моделі)")
    return LayeredScorer(layer_scorers, layer_weights, fusion=cfg.fusion)


# ═══════════════ Повний експеримент на сумішах ═════════════════════════

def run_localization_experiment(own_files, foreign_files,
                                cfg: LocalizationExpConfig,
                                progress=None, attack_layer: str = None):
    """Навчає оцінювач і міряє локалізацію на синтетичних сумішах.

    attack_layer: якщо задано (напр. "L1"), суміш перед локалізацією
    «атакується» — трансформується цим шаром (перевірка стійкості).
    Повертає (rows, aggregate): метрики кожної суміші та середні.
    """
    def report(msg):
        if progress:
            progress(msg)

    rng = np.random.default_rng(cfg.seed)

    def split_held(files):
        files = list(files)
        rng.shuffle(files)
        n_held = max(1, int(round(len(files) * cfg.held_fraction)))
        return files[n_held:], files[:n_held]

    own_train, own_held = split_held(own_files)
    for_train, for_held = split_held(foreign_files)
    if not own_train or not for_train:
        raise RuntimeError("Замало файлів для навчання")

    # Криві навчання: підвибірка train-файлів (held-out для сумішей — незмінний)
    if cfg.train_fraction < 1.0:
        def subsample(files):
            k = max(1, int(round(len(files) * cfg.train_fraction)))
            return list(files[:k])
        own_train = subsample(own_train)
        for_train = subsample(for_train)

    report(f"Навчання: A={len(own_train)} ф., B={len(for_train)} ф.; "
           f"суміші: A={len(own_held)}, B={len(for_held)} ф.; "
           f"шари: {','.join(cfg.layers)}")
    scorer = train_pair_scorer(own_train, for_train, cfg, progress)

    # База сумішей — конкатенація held-out файлів автора A (файли корпусу
    # можуть бути малими, а метод працює з «модулем» коду); донор — B
    base_text = "\n".join(
        Path(p).read_text(encoding="utf-8", errors="replace") for p in own_held)
    donor_text = "\n".join(
        Path(p).read_text(encoding="utf-8", errors="replace") for p in for_held)

    if attack_layer:
        # Атака: нападник трансформує ВЕСЬ файл (маскування стилю).
        # Трансформуємо складові ДО побудови суміші — еталонна маска
        # лишається точною. Навчання при цьому було на оригіналах.
        base_text = apply_layer(base_text, attack_layer)
        donor_text = apply_layer(donor_text, attack_layer)

    if len(base_text) < cfg.window_size * 2:
        raise RuntimeError(f"Замало held-out коду автора A "
                           f"({len(base_text)} симв. < 2×N)")
    params = cfg.localization_params()

    rows = []
    for bi in range(cfg.n_mixtures):
        mixed, mask = make_mixture(base_text, donor_text, cfg.n_inserts,
                                   cfg.insert_min, cfg.insert_max,
                                   seed=cfg.seed + bi)
        report(f"суміш {bi + 1}/{cfg.n_mixtures} "
               f"({len(mixed)} симв., вставок: {cfg.n_inserts})")
        result = localize(mixed, scorer, params)
        m = evaluate_localization(mask, result)
        m["file"] = f"mix{bi}"
        m["length"] = len(mixed)
        rows.append(m)

    agg = {}
    if rows:
        for key in ("char_precision", "char_recall", "char_f1",
                    "boundary_mae", "segment_precision", "segment_recall",
                    "segment_f1"):
            vals = [r[key] for r in rows if np.isfinite(r[key])]
            agg[key] = float(np.mean(vals)) if vals else float("nan")
            agg[key + "_std"] = float(np.std(vals)) if vals else float("nan")
        agg["n_mixtures"] = len(rows)
    return rows, agg, scorer