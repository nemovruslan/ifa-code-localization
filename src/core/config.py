"""Конфігурація експерименту: dataclass-и та збереження/завантаження JSON.

Термінологія: МВД (масив вхідних даних, IDA), МІД (межа інформативної
достатності, TIS), крос-зв'язки, двопоказникове оцінювання.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Literal, Optional


@dataclass
class Author:
    id: str
    name: str
    language: Literal["java", "js", "ts", "python"]
    kind: Literal["human", "ai"]
    files: list  # list[Path]
    ai_model: Optional[str] = None  # "ChatGPT" | "ClaudeCode" якщо kind == "ai"

    def to_dict(self) -> dict:
        d = asdict(self)
        d["files"] = [str(p) for p in self.files]
        return d


@dataclass
class SeriesSpec:
    id: str                     # "1.1"
    scenario: Literal["intra_language", "cross_language", "human_ai", "custom"]
    own: list                   # list[str] — author id
    others: list                # list[str] — author id
    label: str                  # "ClaudeCode vs DmytroDanylyk"
    enabled: bool = True


@dataclass
class ExperimentConfig:
    scenarios: list = field(default_factory=lambda: ["intra_language", "cross_language", "human_ai"])
    window_size: int = 500
    window_stride: Optional[int] = None          # None → = window_size (без перекриття)
    tis_threshold: float = 5.0                   # поріг МІД, %
    filter_mode: Literal["AVG", "MAX", "MIN"] = "AVG"
    feature_types: list = field(default_factory=lambda: ["baseline", "crosslink"])
    crosslink_ranks: list = field(default_factory=lambda: [1, 2, 3])
    # Максимальна відстань між словами пари крос-зв'язку (у словах);
    # None → без обмеження (класичні крос-зв'язки, всі пари вікна)
    crosslink_max_distance: Optional[int] = None
    models: list = field(default_factory=list)   # порожньо → повний реєстр
    classification_mode: Literal["multiclass", "own_vs_rest"] = "multiclass"
    test_size: float = 0.2
    # Розбиття train/test: "file" — цілими файлами (без витоку між сусідніми
    # вікнами одного файлу, чесна оцінка), "window" — випадково по вікнах
    split_mode: Literal["file", "window"] = "file"
    # Частка файлів кожного автора (0..1] — для кривих навчання
    data_fraction: float = 1.0
    seed: int = 42
    repeats: int = 1
    # Гіперпараметри навчання (однакові для всіх моделей — чесне порівняння)
    epochs: int = 30
    batch_size: int = 32
    # Ліміт унікальних слів у вікні для перебору пар крос-зв'язків (продуктивність)
    max_unique_words: int = 120
    # Опційна нормалізація стовпців МВД у [0..1]
    normalize: bool = False

    # ── збереження / завантаження ────────────────────────────────────────
    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2, ensure_ascii=False)

    def save(self, path) -> None:
        Path(path).write_text(self.to_json(), encoding="utf-8")

    @staticmethod
    def load(path) -> "ExperimentConfig":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return ExperimentConfig.from_dict(data)

    @staticmethod
    def from_dict(data: dict) -> "ExperimentConfig":
        known = {f for f in ExperimentConfig.__dataclass_fields__}
        return ExperimentConfig(**{k: v for k, v in data.items() if k in known})


# .txt дозволено для корпусів, де код збережено текстовими файлами
# (мова тоді задається manifest-ом або суфіксом теки)
SUPPORTED_EXTENSIONS = {".java", ".js", ".ts", ".py", ".txt"}
EXTENSION_LANGUAGE = {".java": "java", ".js": "js", ".ts": "ts", ".py": "python"}
KNOWN_AI_MODELS = {"chatgpt": "ChatGPT", "claudecode": "ClaudeCode", "claude": "ClaudeCode"}
