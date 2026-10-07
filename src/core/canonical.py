"""Канонікалізаційні перетворення коду — «шари інваріантності» методу
стійкої локалізації (компонент 2 флагманського методу).

Шари:
  L0 — оригінал (без змін);
  L1 — нормалізоване форматування: табуляція→пробіл, стиснуті повтори
       пробілів, обрізані хвостові пробіли, стиснуті порожні рядки
       (нейтралізує атаку автоформатером);
  L2 — знеособлені ідентифікатори: кожне не-ключове слово → idK
       (консистентно в межах тексту), числа → 0 (нейтралізує атаку
       перейменуванням; стиль лишається у структурі та ключових словах);
  L3 — без коментарів (//, /* */, #) (нейтралізує стиль коментування).

Перетворення регекс-базовані й мово-агностичні (Java/JS/TS/Python):
навмисно наближені — для формування ознак важлива статистична
інваріантність, а не синтаксична точність.
"""
from __future__ import annotations

import re

# Спільні ключові слова Java / JS / TS / Python — НЕ знеособлюються:
# їх вживання (for vs while, var vs let ...) — частина авторського стилю
KEYWORDS = {
    # java / js / ts
    "abstract", "assert", "boolean", "break", "byte", "case", "catch",
    "char", "class", "const", "continue", "default", "do", "double",
    "else", "enum", "extends", "final", "finally", "float", "for", "goto",
    "if", "implements", "import", "instanceof", "int", "interface", "long",
    "native", "new", "package", "private", "protected", "public", "return",
    "short", "static", "strictfp", "super", "switch", "synchronized",
    "this", "throw", "throws", "transient", "try", "void", "volatile",
    "while", "var", "let", "function", "typeof", "undefined", "null",
    "true", "false", "async", "await", "export", "yield", "of",
    # python
    "def", "elif", "except", "from", "global", "in", "is", "lambda",
    "nonlocal", "not", "or", "and", "pass", "raise", "with", "as",
    "print", "self", "None", "True", "False",
}

_WORD = re.compile(r"[A-Za-z_][A-Za-z_0-9]*")
_NUMBER = re.compile(r"\b\d+(?:\.\d+)?\b")
_TRAILING_WS = re.compile(r"[ \t]+$", re.MULTILINE)
_MULTI_SPACE = re.compile(r"[ \t]{2,}")
_MULTI_BLANK = re.compile(r"\n{3,}")
_LINE_COMMENT = re.compile(r"//[^\n]*|#[^\n]*")
_BLOCK_COMMENT = re.compile(r"/\*.*?\*/", re.DOTALL)


def identity(text: str) -> str:
    return text


def normalize_formatting(text: str) -> str:
    """L1: нейтралізує розкладку — таби, повтори пробілів, порожні рядки."""
    t = text.replace("\t", " ")
    t = _TRAILING_WS.sub("", t)
    t = _MULTI_SPACE.sub(" ", t)
    t = _MULTI_BLANK.sub("\n\n", t)
    return t


def normalize_identifiers(text: str) -> str:
    """L2: знеособлює лексику — ідентифікатори → idK, числа → 0."""
    mapping = {}

    def repl(m):
        w = m.group(0)
        if w in KEYWORDS:
            return w
        if w not in mapping:
            mapping[w] = f"id{len(mapping) % 100}"
        return mapping[w]

    t = _WORD.sub(repl, text)
    t = _NUMBER.sub("0", t)
    return t


def strip_comments(text: str) -> str:
    """L3: видаляє коментарі (наближено, без парсера рядкових літералів)."""
    t = _BLOCK_COMMENT.sub(" ", text)
    t = _LINE_COMMENT.sub("", t)
    return t


# Порядок шарів фіксований — вага кожного визначається на валідації
CANONICAL_LAYERS = {
    "L0": identity,
    "L1": normalize_formatting,
    "L2": normalize_identifiers,
    "L3": strip_comments,
}


def apply_layer(text: str, layer: str) -> str:
    fn = CANONICAL_LAYERS.get(layer)
    if fn is None:
        raise ValueError(f"Невідомий шар канонікалізації: {layer}")
    return fn(text)