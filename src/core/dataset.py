"""Завантаження авторів: ZIP-архів, тека або manifest.json + валідація.

Формати:
1. ZIP/тека зі структурою "одна тека = один автор". Ім'я теки кодує
   метадані: ``ім'я__мова__тип`` (тип: human | ai_chatgpt | ai_claudecode).
   Якщо суфіксів немає — мова визначається за розширеннями файлів, тип —
   евристикою за іменем (ChatGPT/ClaudeCode → ai).
2. manifest.json у корені: список об'єктів {name, language, kind, ai_model, dir}.
"""
from __future__ import annotations

import json
import re
import tempfile
import zipfile
from pathlib import Path

from .config import (Author, EXTENSION_LANGUAGE, KNOWN_AI_MODELS,
                     SUPPORTED_EXTENSIONS)


class DatasetError(Exception):
    pass


def load_dataset(source) -> list:
    """Завантажує авторів із ZIP-архіву або теки. Повертає list[Author]."""
    source = Path(source)
    if not source.exists():
        raise DatasetError(f"Джерело даних не знайдено: {source}")

    if source.is_file() and source.suffix.lower() == ".zip":
        extract_dir = Path(tempfile.mkdtemp(prefix="authorship_ds_"))
        with zipfile.ZipFile(source) as zf:
            zf.extractall(extract_dir)
        root = _find_dataset_root(extract_dir)
    elif source.is_dir():
        root = source
    else:
        raise DatasetError(f"Непідтримуване джерело: {source} (очікується .zip або тека)")

    manifest = root / "manifest.json"
    if manifest.exists():
        authors = _load_from_manifest(manifest, root)
    else:
        authors = _load_from_folders(root)

    validate_authors(authors)
    return authors


def _find_dataset_root(extract_dir: Path) -> Path:
    """Якщо архів містить єдину теку-обгортку — заходимо всередину."""
    entries = [p for p in extract_dir.iterdir() if not p.name.startswith("__MACOSX")]
    if len(entries) == 1 and entries[0].is_dir():
        return entries[0]
    return extract_dir


def _author_files(folder: Path) -> list:
    return sorted(
        p for p in folder.rglob("*")
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
        and p.stat().st_size > 0
        and not p.name.startswith(".")          # AppleDouble ._* та інші приховані файли
    )


def _load_from_manifest(manifest: Path, root: Path) -> list:
    data = json.loads(manifest.read_text(encoding="utf-8"))
    if isinstance(data, dict):
        data = data.get("authors", [])
    authors = []
    for i, item in enumerate(data):
        folder = root / item.get("dir", item["name"])
        files = _author_files(folder)
        authors.append(Author(
            id=item.get("id", f"a{i + 1}"),
            name=item["name"],
            language=item["language"],
            kind=item.get("kind", "human"),
            files=files,
            ai_model=item.get("ai_model"),
        ))
    return authors


_FOLDER_PATTERN = re.compile(r"^(?P<name>.+?)__(?P<lang>java|js|ts|python)__(?P<kind>human|ai_\w+)$",
                             re.IGNORECASE)


def _load_from_folders(root: Path) -> list:
    authors = []
    idx = 0
    for folder in sorted(p for p in root.iterdir() if p.is_dir()):
        files = _author_files(folder)
        if not files:
            continue
        idx += 1
        m = _FOLDER_PATTERN.match(folder.name)
        if m:
            name = m.group("name")
            language = m.group("lang").lower()
            kind_raw = m.group("kind").lower()
            if kind_raw.startswith("ai"):
                kind = "ai"
                model_key = kind_raw.replace("ai_", "").replace("ai", "", 1) or ""
                ai_model = KNOWN_AI_MODELS.get(model_key, model_key or None)
            else:
                kind = "human"
                ai_model = None
        else:
            # Тека без суфіксів: мова — за найчастішим розширенням,
            # тип — евристикою за іменем (відомі ШІ-моделі).
            name = folder.name
            language = _dominant_language(files)
            lowered = name.lower().replace(" ", "").replace("-", "").replace("_", "")
            ai_model = next((v for k, v in KNOWN_AI_MODELS.items() if k in lowered), None)
            kind = "ai" if ai_model else "human"
        authors.append(Author(
            id=f"a{idx}", name=name, language=language, kind=kind,
            files=files, ai_model=ai_model,
        ))
    return authors


def _dominant_language(files: list) -> str:
    counts = {}
    for f in files:
        lang = EXTENSION_LANGUAGE.get(Path(f).suffix.lower())
        if lang:
            counts[lang] = counts.get(lang, 0) + 1
    return max(counts, key=counts.get) if counts else "java"


def validate_authors(authors: list, window_size: int = None) -> list:
    """Валідація датасету. Повертає список текстових попереджень.

    Помилки (замало авторів / порожні автори) — виняток DatasetError.
    """
    if len(authors) < 2:
        raise DatasetError("Потрібно щонайменше 2 автори.")
    warnings = []
    for a in authors:
        if not a.files:
            raise DatasetError(f"Автор «{a.name}»: немає жодного непорожнього файлу "
                               f"з підтримуваним розширенням {sorted(SUPPORTED_EXTENSIONS)}.")
        if window_size:
            total = sum(Path(f).stat().st_size for f in a.files)
            if total < window_size * 3:
                warnings.append(f"Автор «{a.name}»: замало коду ({total} символів) "
                                f"для вікна N={window_size} — менше 3 вікон.")
    ids = [a.id for a in authors]
    if len(set(ids)) != len(ids):
        raise DatasetError("Дублікати id авторів.")
    return warnings
