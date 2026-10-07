"""Нарізання коду автора на вікна фіксованого розміру.

Код автора конкатенується і ріжеться на вікна по window_size символів
із кроком window_stride (за замовчуванням без перекриття). Кожне вікно —
окремий об'єкт класифікації з міткою = автор.
"""
from __future__ import annotations

from pathlib import Path


def read_author_text(files: list) -> str:
    """Конкатенує вміст усіх файлів автора (з роздільником-переносом рядка)."""
    parts = []
    for f in files:
        try:
            parts.append(Path(f).read_text(encoding="utf-8", errors="replace"))
        except OSError:
            continue
    return "\n".join(parts)


def split_windows(text: str, window_size: int, stride: int = None) -> list:
    """Ріже текст на вікна по window_size символів із кроком stride.

    Останній неповний фрагмент включається лише якщо він єдиний і не
    коротший за половину вікна (замалі фрагменти дають ненадійні ознаки).
    """
    if stride is None or stride <= 0:
        stride = window_size
    windows = []
    n = len(text)
    start = 0
    while start + window_size <= n:
        windows.append(text[start:start + window_size])
        start += stride
    if not windows and n >= window_size // 2:
        windows.append(text)
    return windows
