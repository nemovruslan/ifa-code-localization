"""CrossLinkExtractor — символьні крос-зв'язки рангів k.

Для кожного вікна, для всіх УПОРЯДКОВАНИХ пар слів (wi, wj), i != j,
та для кожного рангу k формується ознака-пара (suf_k(wi), pre_k(wj)) —
останні k символів першого слова і перші k символів другого; рахується
частота кожної такої пари у вікні.

Продуктивність: повний перебір пар входжень — O(W^2). Тому:
- слова дедуплікуються (перебір по унікальних словах з вагами-кількостями:
  пара входжень (u, v) зустрічається c_u * c_v разів, а (u, u) —
  c_u * (c_u - 1) разів);
- кількість унікальних слів обмежується max_unique_words (залишаються
  найчастіші; порядок детермінований).
"""
from __future__ import annotations

from collections import Counter

from .base import FeatureExtractor
from .baseline import _safe
from ..tokenizer import tokenize


class CrossLinkExtractor(FeatureExtractor):
    """Крос-зв'язки; max_distance — дистанційне обмеження K(k, d).

    max_distance=None — класичні крос-зв'язки (всі впорядковані пари слів
    вікна, агрегований підрахунок O(U·U) за ключами (suf, pre));
    max_distance=d — лише пари слів на відстані ≤ d позицій (O(W·d)),
    словник компактніший, зв'язки локальні.
    """

    name = "crosslink"

    def __init__(self, ranks=(1, 2, 3), max_unique_words: int = 120,
                 max_distance: int = None):
        self.ranks = tuple(ranks)
        self.max_unique_words = max_unique_words
        self.max_distance = max_distance

    def extract(self, window: str) -> dict:
        words = tokenize(window)
        if len(words) < 2:
            return {}

        if self.max_distance is not None:
            return self._extract_bounded(words, self.max_distance)

        counts = Counter(words)
        # Дедуплікація + ліміт: найчастіші унікальні слова (детерміновано)
        unique = [w for w, _ in counts.most_common(self.max_unique_words)]

        feats = Counter()
        for k in self.ranks:
            # Групуємо унікальні слова за суфіксом/префіксом рангу k,
            # щоб уникати повного U^2 по словах: пара ознак визначається
            # лише (suf, pre), тому агрегуємо ваги за ключами.
            suf_weights = Counter()
            pre_weights = Counter()
            for w in unique:
                if len(w) >= k:
                    c = counts[w]
                    suf_weights[w[-k:]] += c
                    pre_weights[w[:k]] += c

            # Кількість упорядкованих пар входжень із suf(wi)=s і pre(wj)=p:
            #   Σ_i Σ_j c_i * c_j  −  (пари з i == j, тобто одне входження
            #   в парі з самим собою)
            same_word_corr = Counter()
            for w in unique:
                if len(w) >= k:
                    same_word_corr[(w[-k:], w[:k])] += counts[w]

            for s, cs in suf_weights.items():
                for p, cp in pre_weights.items():
                    total = cs * cp - same_word_corr.get((s, p), 0)
                    if total > 0:
                        feats[f"x{k}:*{_safe(s)}␣{_safe(p)}*"] += total

        return dict(feats)

    def _extract_bounded(self, words, d: int) -> dict:
        """K(k, d): впорядковані пари (wi, wj) з |i − j| ≤ d, i ≠ j."""
        feats = Counter()
        n = len(words)
        for i in range(n):
            wi = words[i]
            for j in range(max(0, i - d), min(n, i + d + 1)):
                if j == i:
                    continue
                wj = words[j]
                for k in self.ranks:
                    if len(wi) >= k and len(wj) >= k:
                        feats[f"x{k}:*{_safe(wi[-k:])}␣{_safe(wj[:k])}*"] += 1
        return dict(feats)
