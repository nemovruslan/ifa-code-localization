"""Спільний інтерфейс вилучення ознак.

Кожен екстрактор для вікна тексту повертає словник
``{назва_ознаки: кількість_використань V_i}``. Далі tis.py переводить
кількості у показник інформативності P_i = (V_i / n) * 100%.
"""
from __future__ import annotations

from abc import ABC, abstractmethod


class FeatureExtractor(ABC):
    """Інтерфейс: вікно → {ознака: кількість використань}."""

    name: str = "abstract"

    @abstractmethod
    def extract(self, window: str) -> dict:
        """Повертає {feature_name: count} для одного вікна."""
        raise NotImplementedError
