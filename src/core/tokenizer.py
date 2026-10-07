"""Токенізація коду: текст → слова.

Слова відокремлюються регулярним виразом \\W+ і зберігаються ЦІЛИМИ:
ідентифікатори у конвенціях camelCase / snake_case / PascalCase /
UPPER_SNAKE_CASE не розбиваються на під-слова — крос-зв'язки далі беруть
суфікси/префікси цілих ідентифікаторів.
"""
from __future__ import annotations

import re

_WORD_SPLIT = re.compile(r"\W+", re.UNICODE)


def tokenize(text: str) -> list:
    """Розбиває текст на список цілих слів (непорожніх)."""
    return [w for w in _WORD_SPLIT.split(text) if w]
