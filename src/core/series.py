"""Автогенерація серій зі сценаріїв та виконання однієї серії.

Правила генерації (кожна серія далі виконується у двох варіантах —
baseline і crosslink):

| Сценарій        | Правило                                   | «Свій»  | «Чужі» |
|-----------------|-------------------------------------------|---------|--------|
| intra_language  | серія на кожного автора-людину в межах    | автор X | інші люди тієї ж мови |
|                 | однієї мови                               |         |        |
| cross_language  | серія на кожного автора-людину            | автор X | усі інші люди (всіх мов) |
| human_ai        | пари {ШІ ↔ людина} в обох напрямах        | ШІ/людина | протилежний клас |
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np

from .config import Author, ExperimentConfig, SeriesSpec
from .evaluation import (VariantResult, advantage, mean_std,
                         summarize_variant, ADVANTAGE_KEYS)
from .features.baseline import BaselineExtractor
from .features.crosslinks import CrossLinkExtractor
from .ida import build_ida
from .tis import build_adaptive_dictionary
from .tournament import default_models, run_tournament
from .windows import read_author_text, split_windows

log = logging.getLogger("authorship")


# ═══════════════════════ Автогенерація серій ═══════════════════════════

def generate_series(authors: list, scenarios: list) -> list:
    """Генерує перелік SeriesSpec з наявних авторів за обраними сценаріями."""
    series = []
    humans = [a for a in authors if a.kind == "human"]
    ais = [a for a in authors if a.kind == "ai"]

    if "intra_language" in scenarios:
        counter = 0
        for lang in sorted({a.language for a in humans}):
            lang_humans = [a for a in humans if a.language == lang]
            if len(lang_humans) < 2:
                continue
            for own in lang_humans:
                others = [a.id for a in lang_humans if a.id != own.id]
                counter += 1
                series.append(SeriesSpec(
                    id=f"1.{counter}", scenario="intra_language",
                    own=[own.id], others=others,
                    label=f"{own.name} vs інші ({lang})"))

    if "cross_language" in scenarios and len(humans) >= 2:
        for i, own in enumerate(humans, start=1):
            others = [a.id for a in humans if a.id != own.id]
            series.append(SeriesSpec(
                id=f"2.{i}", scenario="cross_language",
                own=[own.id], others=others,
                label=f"{own.name} vs інші (всі мови)"))

    if "human_ai" in scenarios:
        counter = 0
        for ai in ais:
            for human in humans:
                counter += 1
                series.append(SeriesSpec(
                    id=f"3.{counter}", scenario="human_ai",
                    own=[ai.id], others=[human.id],
                    label=f"{ai.name} vs {human.name}"))
                counter += 1
                series.append(SeriesSpec(
                    id=f"3.{counter}", scenario="human_ai",
                    own=[human.id], others=[ai.id],
                    label=f"{human.name} vs {ai.name}"))

    return series


def make_custom_series(own_ids: list, other_ids: list, label: str,
                       existing: list) -> SeriesSpec:
    """Створює власну серію користувача (сценарій custom)."""
    n_custom = sum(1 for s in existing if s.scenario == "custom") + 1
    return SeriesSpec(id=f"4.{n_custom}", scenario="custom",
                      own=list(own_ids), others=list(other_ids), label=label)


# ═══════════════════════ Результат серії ═══════════════════════════════

@dataclass
class SeriesResult:
    spec: SeriesSpec
    baseline: VariantResult
    crosslink: VariantResult
    advantage: dict                 # P_window_best, P_window_avg, P_class_best, P_class_avg
    n_windows: int = 0
    n_classes: int = 0
    error: str = ""
    # стандартні відхилення при repeats > 1: {metric_name: σ}
    std: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "spec": self.spec.__dict__,
            "baseline": self.baseline.to_dict(),
            "crosslink": self.crosslink.to_dict(),
            "advantage": self.advantage,
            "n_windows": self.n_windows,
            "n_classes": self.n_classes,
            "error": self.error,
            "std": self.std,
        }

    @staticmethod
    def from_dict(d: dict) -> "SeriesResult":
        return SeriesResult(
            spec=SeriesSpec(**d["spec"]),
            baseline=VariantResult.from_dict(d["baseline"]),
            crosslink=VariantResult.from_dict(d["crosslink"]),
            advantage=d.get("advantage", {}),
            n_windows=d.get("n_windows", 0),
            n_classes=d.get("n_classes", 0),
            error=d.get("error", ""),
            std=d.get("std", {}),
        )


# ═══════════════════════ Виконання однієї серії ════════════════════════

def _stratified_split(y: np.ndarray, test_size: float, seed: int):
    """Стратифікований поділ train/test без sklearn: індекси (tr, te)."""
    rng = np.random.default_rng(seed)
    tr_idx, te_idx = [], []
    for cls in np.unique(y):
        idx = np.where(y == cls)[0]
        rng.shuffle(idx)
        n_te = max(1, int(round(len(idx) * test_size)))
        if n_te >= len(idx):
            n_te = max(1, len(idx) - 1)
        te_idx.extend(idx[:n_te])
        tr_idx.extend(idx[n_te:])
    return np.array(sorted(tr_idx)), np.array(sorted(te_idx))


def _collect_windows(spec: SeriesSpec, authors_by_id: dict,
                     cfg: ExperimentConfig):
    """Нарізає вікна серії та повертає (windows, y, n_classes).

    multiclass: класи = усі автори серії (own + others окремо);
    own_vs_rest: клас 1 = «свій», клас 0 = об'єднаний «чужі».
    """
    windows, labels = [], []
    if cfg.classification_mode == "multiclass":
        class_authors = list(spec.own) + list(spec.others)
        for cls, aid in enumerate(class_authors):
            author = authors_by_id[aid]
            text = read_author_text(author.files)
            for w in split_windows(text, cfg.window_size, cfg.window_stride):
                windows.append(w)
                labels.append(cls)
        n_classes = len(class_authors)
    else:  # own_vs_rest
        for aid in spec.own:
            text = read_author_text(authors_by_id[aid].files)
            for w in split_windows(text, cfg.window_size, cfg.window_stride):
                windows.append(w)
                labels.append(1)
        for aid in spec.others:
            text = read_author_text(authors_by_id[aid].files)
            for w in split_windows(text, cfg.window_size, cfg.window_stride):
                windows.append(w)
                labels.append(0)
        n_classes = 2
    return windows, np.array(labels, dtype=np.int64), n_classes


def _extract_counts(windows: list, extractors: list) -> list:
    """Об'єднані лічильники ознак усіх екстракторів для кожного вікна."""
    per_window = []
    for w in windows:
        merged = {}
        for ex in extractors:
            merged.update(ex.extract(w))
        per_window.append(merged)
    return per_window


def run_series(spec: SeriesSpec, authors: list, cfg: ExperimentConfig,
               progress=None) -> SeriesResult:
    """Виконує серію: два варіанти МВД → турнір → двопоказникове оцінювання.

    При repeats > 1 серія повторюється з різними seed; у результат іде
    середнє кожного показника, у std — стандартні відхилення.
    """
    def report(stage, frac=0.0):
        if progress:
            progress(stage, frac)

    authors_by_id = {a.id: a for a in authors}
    report(f"серія {spec.id}: нарізання вікон", 0.0)
    windows, y, n_classes = _collect_windows(spec, authors_by_id, cfg)
    if len(windows) < 4 or len(np.unique(y)) < 2:
        return SeriesResult(spec=spec, baseline=VariantResult(),
                            crosslink=VariantResult(), advantage={},
                            error="Замало даних: потрібно ≥4 вікна і ≥2 класи")

    window_lens = [len(w) for w in windows]
    models = default_models(cfg.models)

    # Кеш токенізації/ознак між варіантами: baseline-лічильники рахуємо
    # один раз, crosslink-варіант їх доповнює.
    report(f"серія {spec.id}: ознаки baseline", 0.05)
    base_counts = _extract_counts(windows, [BaselineExtractor()])

    cross_counts = None
    if "crosslink" in cfg.feature_types:
        report(f"серія {spec.id}: ознаки крос-зв'язків", 0.15)
        cross_ex = CrossLinkExtractor(ranks=cfg.crosslink_ranks,
                                      max_unique_words=cfg.max_unique_words)
        only_cross = _extract_counts(windows, [cross_ex])
        cross_counts = [dict(b, **c) for b, c in zip(base_counts, only_cross)]

    variant_runs = {"baseline": [], "crosslink": []}   # список VariantResult по повторах

    repeats = max(1, cfg.repeats)
    for r in range(repeats):
        seed = cfg.seed + r
        tr_idx, te_idx = _stratified_split(y, cfg.test_size, seed)
        y_tr, y_te = y[tr_idx], y[te_idx]

        for variant, counts in (("baseline", base_counts),
                                ("crosslink", cross_counts)):
            if variant == "baseline" and "baseline" not in cfg.feature_types:
                continue
            if counts is None:
                continue
            report(f"серія {spec.id} [{variant}] повтор {r + 1}/{repeats}: "
                   f"МІД-фільтрація", 0.2)
            dictionary = build_adaptive_dictionary(
                counts, window_lens, cfg.tis_threshold, cfg.filter_mode)
            if not dictionary:
                log.warning("Серія %s [%s]: порожній словник (T=%.2f, %s)",
                            spec.id, variant, cfg.tis_threshold, cfg.filter_mode)
                variant_runs[variant].append(VariantResult(n_features=0))
                continue
            X = build_ida(counts, window_lens, dictionary, cfg.normalize)

            def model_progress(stage, frac, _v=variant, _r=r):
                report(f"серія {spec.id} [{_v}] повтор {_r + 1}/{repeats}: {stage}",
                       0.25 + 0.75 * frac)

            preds = run_tournament(models, X[tr_idx], y_tr, X[te_idx],
                                   n_classes, cfg.epochs, cfg.batch_size,
                                   seed, model_progress)
            variant_runs[variant].append(
                summarize_variant(preds, y_te, len(dictionary)))

    base_v = _aggregate_repeats(variant_runs["baseline"])
    cross_v = _aggregate_repeats(variant_runs["crosslink"])
    adv = advantage(base_v, cross_v)

    std = _collect_std(variant_runs, adv)

    return SeriesResult(spec=spec, baseline=base_v, crosslink=cross_v,
                        advantage=adv, n_windows=len(windows),
                        n_classes=n_classes, std=std)


def _aggregate_repeats(runs: list) -> VariantResult:
    """Середнє показників по повторах (1 повтор → сам результат)."""
    if not runs:
        return VariantResult()
    if len(runs) == 1:
        return runs[0]
    v = VariantResult()
    for attr in ("window_best", "window_avg", "class_best", "class_avg"):
        mean, _ = mean_std([getattr(r, attr) for r in runs])
        setattr(v, attr, mean if mean is not None else float("nan"))
    v.n_features = int(round(np.mean([r.n_features for r in runs])))
    v.champion = runs[0].champion
    v.per_model_window_acc = runs[0].per_model_window_acc
    v.per_model_class_acc = runs[0].per_model_class_acc
    return v


def _collect_std(variant_runs: dict, adv: dict) -> dict:
    std = {}
    for variant, runs in variant_runs.items():
        if len(runs) > 1:
            for attr in ("window_best", "window_avg", "class_best", "class_avg"):
                _, sigma = mean_std([getattr(r, attr) for r in runs])
                if sigma is not None:
                    std[f"{variant}_{attr}"] = sigma
    return std
