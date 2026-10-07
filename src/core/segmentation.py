"""Метод посимвольної локалізації авторських фрагментів у програмному коді.

Кроки (див. docs/method-localization.md):
  1. Перекривні вікна (крок s < N).
  2. Віконні оцінки авторства p_i (оцінювач передається функцією —
     колектив моделей із ваговими коефіцієнтами; модуль не залежить від TF).
  3. Медіанне згладжування віконних оцінок.
  4. Посимвольний профіль: трикутно-зважене агрегування оцінок вікон,
     що покривають символ.
  5. Гістерезисна сегментація (t_low / t_high).
  6. Фільтр мінімальної довжини сегмента.

Також: генератор синтетичних сумішей (еталонна маска) і метрики
локалізації (посимвольні P/R/F1, похибка меж, сегментні P/R за IoU).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class LocalizationParams:
    window_size: int = 500
    stride: int = 125            # s = N/4
    median_h: int = 1            # напівширина медіанного фільтра (0 = вимкнено)
    t_low: float = 0.4           # нижній поріг гістерезису (перехід у «чужий»)
    t_high: float = 0.6          # верхній поріг (повернення у «свій»)
    min_segment: int = 250       # мінімальна довжина сегмента, символів (~N/2)


@dataclass
class Segment:
    start: int                   # включно
    end: int                     # виключно
    own: bool                    # True = «свій» (автор A)
    score: float = 0.5           # середній профіль сегмента

    def length(self) -> int:
        return self.end - self.start


@dataclass
class LocalizationResult:
    segments: list               # list[Segment]
    profile: np.ndarray          # посимвольний профіль P(x) ∈ [0,1]
    window_starts: list          # позиції вікон
    window_scores: list          # згладжені оцінки вікон

    def foreign_mask(self) -> np.ndarray:
        mask = np.zeros(len(self.profile), dtype=bool)
        for s in self.segments:
            if not s.own:
                mask[s.start:s.end] = True
        return mask


# ═══════════════ Крок 1: перекривні вікна ══════════════════════════════

def overlapping_windows(text: str, window_size: int, stride: int):
    """Повертає (starts, windows). Останнє вікно притискається до кінця."""
    n = len(text)
    if n <= window_size:
        return [0], [text]
    starts = list(range(0, n - window_size + 1, max(1, stride)))
    if starts[-1] + window_size < n:
        starts.append(n - window_size)
    return starts, [text[s:s + window_size] for s in starts]


# ═══════════════ Крок 3: медіанне згладжування ═════════════════════════

def median_smooth(scores, h: int):
    if h <= 0 or len(scores) < 3:
        return list(scores)
    out = []
    for i in range(len(scores)):
        lo = max(0, i - h)
        hi = min(len(scores), i + h + 1)
        out.append(float(np.median(scores[lo:hi])))
    return out


# ═══════════════ Крок 4: посимвольний профіль ══════════════════════════

def char_profile(text_len: int, starts, scores, window_size: int,
                 eps: float = 0.05) -> np.ndarray:
    """P(x) = Σ ω(x,w)·p_w / Σ ω(x,w), ω — трикутна вага (макс. у центрі)."""
    prof = np.zeros(text_len, dtype=np.float64)
    wsum = np.zeros(text_len, dtype=np.float64)
    for s, p in zip(starts, scores):
        e = min(s + window_size, text_len)
        if e <= s:
            continue
        idx = np.arange(s, e)
        center = (s + e - 1) / 2.0
        half = max((e - s) / 2.0, 1.0)
        w = np.maximum(eps, 1.0 - np.abs(idx - center) / half)
        prof[idx] += w * p
        wsum[idx] += w
    return np.where(wsum > 0, prof / np.maximum(wsum, 1e-12), 0.5)


# ═══════════════ Кроки 5–6: гістерезис + мінімальна довжина ════════════

def hysteresis_segments(profile: np.ndarray, params: LocalizationParams):
    """Розрізає профіль на сегменти own/foreign з гістерезисом."""
    n = len(profile)
    if n == 0:
        return []
    own = bool(profile[0] >= 0.5)
    segments = []
    seg_start = 0
    for i in range(n):
        v = profile[i]
        if own and v < params.t_low:
            segments.append(Segment(seg_start, i, True))
            own = False
            seg_start = i
        elif not own and v > params.t_high:
            segments.append(Segment(seg_start, i, False))
            own = True
            seg_start = i
    segments.append(Segment(seg_start, n, own))
    segments = [s for s in segments if s.length() > 0]

    segments = _merge_short(segments, params.min_segment)

    for s in segments:
        s.score = float(np.mean(profile[s.start:s.end]))
    return segments


def _merge_short(segments, min_len: int):
    """Сегменти, коротші за min_len, приєднуються до довшого сусіда."""
    segs = list(segments)
    while len(segs) > 1:
        # найкоротший сегмент, що порушує обмеження
        idx = min(range(len(segs)), key=lambda i: segs[i].length())
        if segs[idx].length() >= min_len:
            break
        left = segs[idx - 1] if idx > 0 else None
        right = segs[idx + 1] if idx + 1 < len(segs) else None
        target = left if (right is None or
                          (left is not None and left.length() >= right.length())) else right
        # поглинання: сегмент набуває авторства сусіда
        merged = Segment(min(segs[idx].start, target.start),
                         max(segs[idx].end, target.end), target.own)
        lo = min(idx, segs.index(target))
        segs[lo:lo + 2] = [merged]
        segs = _coalesce(segs)
    return _coalesce(segs)


def _coalesce(segments):
    """Зливає сусідні сегменти з однаковим авторством."""
    out = []
    for s in segments:
        if out and out[-1].own == s.own and out[-1].end == s.start:
            out[-1] = Segment(out[-1].start, s.end, s.own)
        else:
            out.append(Segment(s.start, s.end, s.own))
    return out


# ═══════════════ Метод цілком ══════════════════════════════════════════

def localize(text: str, scorer, params: LocalizationParams = None) -> LocalizationResult:
    """Локалізує авторські фрагменти у тексті.

    scorer: callable(list[str]) -> list[float] — оцінки p(«свій») для
    списку вікон (колектив моделей із ваговими коефіцієнтами; для юніт-
    тестів — будь-яка функція).
    """
    p = params or LocalizationParams()
    starts, windows = overlapping_windows(text, p.window_size, p.stride)
    raw_scores = [float(v) for v in scorer(windows)]
    scores = median_smooth(raw_scores, p.median_h)
    profile = char_profile(len(text), starts, scores, p.window_size)
    segments = hysteresis_segments(profile, p)
    return LocalizationResult(segments=segments, profile=profile,
                              window_starts=starts, window_scores=scores)


# ═══════════════ Генератор синтетичних сумішей ═════════════════════════

def make_mixture(base_text: str, donor_text: str, n_inserts: int,
                 min_len: int, max_len: int, seed: int = 42,
                 min_gap_lines: int = 5):
    """Вставляє у base_text фрагменти donor_text по межах рядків.

    Повертає (mixed_text, mask): mask[i] = True, якщо символ i — «чужий»
    (з донора). Вставки рознесені щонайменше на min_gap_lines рядків
    базового коду (інакше сусідні фрагменти зливаються і еталонна
    розмітка стає неоднозначною). Керується seed — відтворюване.
    """
    rng = np.random.default_rng(seed)
    base_lines = base_text.split("\n")
    donor_lines = donor_text.split("\n")

    # Позиції вставок — межі рядків базового файлу, рознесені між собою
    candidates = rng.permutation(len(base_lines) + 1)
    insert_points = []
    for c in candidates:
        if all(abs(int(c) - p) >= min_gap_lines for p in insert_points):
            insert_points.append(int(c))
        if len(insert_points) >= n_inserts:
            break
    insert_points.sort()

    fragments = []
    for _ in insert_points:
        target = int(rng.integers(min_len, max_len + 1))
        start_line = int(rng.integers(0, max(1, len(donor_lines) - 1)))
        frag_lines = []
        length = 0
        li = start_line
        while li < len(donor_lines) and length < target:
            frag_lines.append(donor_lines[li])
            length += len(donor_lines[li]) + 1
            li += 1
        fragments.append("\n".join(frag_lines))

    parts = []          # (text, is_foreign)
    prev = 0
    for point, frag in zip(insert_points, fragments):
        base_chunk = "\n".join(base_lines[prev:point])
        if base_chunk:
            parts.append((base_chunk, False))
        parts.append((frag, True))
        prev = point
    tail = "\n".join(base_lines[prev:])
    if tail:
        parts.append((tail, False))

    text_parts = []
    mask_parts = []
    for i, (chunk, foreign) in enumerate(parts):
        text_parts.append(chunk)
        mask_parts.append(np.full(len(chunk), foreign, dtype=bool))
        if i < len(parts) - 1:
            text_parts.append("\n")
            mask_parts.append(np.array([foreign], dtype=bool))
    mixed = "".join(text_parts)
    mask = np.concatenate(mask_parts) if mask_parts else np.zeros(0, dtype=bool)
    return mixed, mask


# ═══════════════ Метрики локалізації ═══════════════════════════════════

def char_metrics(mask_true: np.ndarray, mask_pred: np.ndarray) -> dict:
    """Посимвольні precision / recall / F1 (позитивний клас = «чужий»)."""
    n = min(len(mask_true), len(mask_pred))
    t, p = mask_true[:n], mask_pred[:n]
    tp = int(np.sum(t & p))
    fp = int(np.sum(~t & p))
    fn = int(np.sum(t & ~p))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "f1": f1,
            "accuracy": float(np.mean(t == p)) if n else 0.0}


def _boundaries(mask: np.ndarray):
    return [i for i in range(1, len(mask)) if mask[i] != mask[i - 1]]


def boundary_error(mask_true: np.ndarray, mask_pred: np.ndarray) -> dict:
    """Середня похибка меж (символи), жадібне парування найближчих."""
    bt, bp = _boundaries(mask_true), _boundaries(mask_pred)
    if not bt:
        return {"mae": 0.0 if not bp else float("inf"),
                "true_boundaries": 0, "pred_boundaries": len(bp)}
    if not bp:
        return {"mae": float("inf"), "true_boundaries": len(bt),
                "pred_boundaries": 0}
    errors = []
    used = set()
    for b in bt:
        best, best_d = None, None
        for j, q in enumerate(bp):
            if j in used:
                continue
            d = abs(b - q)
            if best_d is None or d < best_d:
                best, best_d = j, d
        if best is not None:
            used.add(best)
            errors.append(best_d)
    return {"mae": float(np.mean(errors)) if errors else float("inf"),
            "true_boundaries": len(bt), "pred_boundaries": len(bp)}


def _foreign_runs(mask: np.ndarray):
    runs = []
    start = None
    for i, v in enumerate(mask):
        if v and start is None:
            start = i
        elif not v and start is not None:
            runs.append((start, i))
            start = None
    if start is not None:
        runs.append((start, len(mask)))
    return runs


def segment_metrics(mask_true: np.ndarray, mask_pred: np.ndarray,
                    iou_threshold: float = 0.5) -> dict:
    """Сегментні precision/recall: сегмент зараховано при IoU ≥ порога."""
    true_runs = _foreign_runs(mask_true)
    pred_runs = _foreign_runs(mask_pred)
    matched_true = set()
    matched_pred = set()
    for ti, (ts, te) in enumerate(true_runs):
        for pi, (ps, pe) in enumerate(pred_runs):
            if pi in matched_pred:
                continue
            inter = max(0, min(te, pe) - max(ts, ps))
            union = max(te, pe) - min(ts, ps)
            if union > 0 and inter / union >= iou_threshold:
                matched_true.add(ti)
                matched_pred.add(pi)
                break
    precision = len(matched_pred) / len(pred_runs) if pred_runs else \
        (1.0 if not true_runs else 0.0)
    recall = len(matched_true) / len(true_runs) if true_runs else 1.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "f1": f1,
            "true_segments": len(true_runs), "pred_segments": len(pred_runs)}


def evaluate_localization(mask_true: np.ndarray,
                          result: LocalizationResult) -> dict:
    """Повний набір метрик для одного файлу-суміші."""
    mask_pred = result.foreign_mask()
    out = {}
    out.update({("char_" + k): v for k, v in
                char_metrics(mask_true, mask_pred).items()})
    out.update({("boundary_" + k): v for k, v in
                boundary_error(mask_true, mask_pred).items()})
    out.update({("segment_" + k): v for k, v in
                segment_metrics(mask_true, mask_pred).items()})
    return out