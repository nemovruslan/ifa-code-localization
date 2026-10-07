"""BaselineExtractor — успадкований словник методології.

Ознаки:
- базові метрики вікна: середня довжина слова, кількість рядків,
  кількість порожніх рядків, частка пунктуації (у символах);
- частоти символьних n-грам довжини 1–4;
- позиційні ознаки слів: перші/останні 1–3 символи слова
  (нотація як у застосунку: "ab*" — початок слова, "*ab" — кінець).
"""
from __future__ import annotations

from collections import Counter

from .base import FeatureExtractor
from ..tokenizer import tokenize

_PUNCT = set("!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~")


class BaselineExtractor(FeatureExtractor):

    name = "baseline"

    def __init__(self, ngram_lengths=(1, 2, 3, 4), positional_ranks=(1, 2, 3)):
        self.ngram_lengths = tuple(ngram_lengths)
        self.positional_ranks = tuple(positional_ranks)

    def extract(self, window: str) -> dict:
        feats = Counter()
        words = tokenize(window)

        # ── Базові метрики вікна ────────────────────────────────────────
        if words:
            feats["__avg_word_len__"] = sum(len(w) for w in words) / len(words)
        lines = window.split("\n")
        feats["__line_count__"] = len(lines)
        feats["__empty_line_count__"] = sum(1 for ln in lines if not ln.strip())
        feats["__punct_count__"] = sum(1 for ch in window if ch in _PUNCT)

        # ── Символьні n-грами 1..4 ──────────────────────────────────────
        n_chars = len(window)
        for k in self.ngram_lengths:
            if n_chars < k:
                continue
            grams = Counter(window[i:i + k] for i in range(n_chars - k + 1))
            for g, c in grams.items():
                feats[f"ng{k}:{_safe(g)}"] += c

        # ── Позиційні ознаки слів (початок / кінець) ────────────────────
        for w in words:
            for k in self.positional_ranks:
                if len(w) >= k:
                    feats[f"{_safe(w[:k])}*"] += 1
                    feats[f"*{_safe(w[-k:])}"] += 1

        return dict(feats)


def _safe(s: str) -> str:
    """Замінює керуючі символи на видимі позначення (для заголовків МВД)."""
    return (s.replace("\t", "⇥").replace("\n", "⏎").replace("\r", "␍")
             .replace(" ", "␣"))
