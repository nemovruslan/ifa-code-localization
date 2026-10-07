"""TokenExtractor — токенні ознаки коду для МВД (пункт 1 удосконалення, 07.10.2026).

Лексер на регулярних виразах (стійкий до фрагментів коду, не потребує повного
синтаксису): ідентифікатори, числа, рядкові літерали, оператори, ключові слова.
Ознаки (усі — лічильники, як і символьні n-грами, тож проходять ту саму межу
інформативної достатності):
- нормалізовані токенні n-грами 1–3: ідентифікатор → ID, число → NUM,
  рядок → STR, ключові слова та оператори — як є ("tk2:ID␣(" тощо);
- форма ідентифікаторів: snake_case, camelCase, UPPER, однолітерний,
  з підкресленням на початку, довжина в кошиках (1, 2–4, 5–8, 9–14, 15+);
- сирі ключові слова/оператори з сусіднім токеном класу (напр. "kw:return␣ID").
"""
from __future__ import annotations

import re
from collections import Counter

from .base import FeatureExtractor

_KEYWORDS = {
    "False", "None", "True", "and", "as", "assert", "async", "await", "break", "class",
    "continue", "def", "del", "elif", "else", "except", "finally", "for", "from", "global",
    "if", "import", "in", "is", "lambda", "nonlocal", "not", "or", "pass", "raise", "return",
    "try", "while", "with", "yield", "self", "cls", "print", "len", "range", "str", "int",
    "list", "dict", "set", "float", "bool", "open", "super", "isinstance", "Exception",
}
_TOKEN_RE = re.compile(
    r"""(?P<str>(?:[rbuRBU]{0,2})(?:'''.*?'''|\"\"\".*?\"\"\"|'(?:\\.|[^'\\\n])*'|"(?:\\.|[^"\\\n])*"))
      |(?P<num>\b\d[\d_]*(?:\.\d*)?(?:[eE][+-]?\d+)?[jJ]?\b|\b0[xXoObB][\da-fA-F_]+\b)
      |(?P<id>[A-Za-z_][A-Za-z0-9_]*)
      |(?P<op>\*\*=|//=|>>=|<<=|->|:=|==|!=|<=|>=|\+=|-=|\*=|/=|%=|&=|\|=|\^=|\*\*|//|<<|>>|[-+*/%@&|^~<>=!.,:;()\[\]{}])
      |(?P<nl>\n)""",
    re.S | re.X,
)


def _id_shape(tok: str) -> str:
    if len(tok) == 1:
        return "single"
    if tok.startswith("__"):
        return "dunder"
    if tok.startswith("_"):
        return "private"
    if tok.isupper():
        return "UPPER"
    if "_" in tok:
        return "snake"
    if tok[0].isupper():
        return "Camel"
    if any(c.isupper() for c in tok[1:]):
        return "camel"
    return "lower"


def _len_bucket(n: int) -> str:
    return "1" if n <= 1 else "2-4" if n <= 4 else "5-8" if n <= 8 else "9-14" if n <= 14 else "15+"


class TokenExtractor(FeatureExtractor):

    name = "tokens"

    def __init__(self, ngram_lengths=(1, 2, 3), keyword_context: bool = True):
        self.ngram_lengths = tuple(ngram_lengths)
        self.keyword_context = keyword_context

    def _lex(self, window: str):
        out = []
        for m in _TOKEN_RE.finditer(window):
            kind = m.lastgroup; tok = m.group()
            if kind == "str":
                out.append(("STR", None))
            elif kind == "num":
                out.append(("NUM", None))
            elif kind == "id":
                out.append((tok if tok in _KEYWORDS else "ID", tok))
            elif kind == "op":
                out.append((tok, None))
            else:
                out.append(("NL", None))
        return out

    def extract(self, window: str) -> dict:
        feats = Counter()
        toks = self._lex(window)
        if not toks:
            return {}
        norm = [t for t, _ in toks]
        n = len(norm)
        for k in self.ngram_lengths:
            for i in range(n - k + 1):
                feats[f"tk{k}:" + "␣".join(norm[i:i + k])] += 1
        for t, raw in toks:
            if t == "ID" and raw is not None:
                feats[f"idshape:{_id_shape(raw)}"] += 1
                feats[f"idlen:{_len_bucket(len(raw))}"] += 1
        if self.keyword_context:
            for i, (t, _) in enumerate(toks):
                if t in _KEYWORDS and i + 1 < n:
                    feats[f"kw:{t}␣{norm[i + 1]}"] += 1
        feats["__tokens__"] = n
        feats["__ids__"] = sum(1 for t in norm if t == "ID")
        return dict(feats)
