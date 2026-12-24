"""Жирный чекпоинт v1: веса + задача + конфиг запуска + метаданные в одном файле.

Формат (словарь, ``torch.save``; значения — примитивы, поэтому чекпоинт
совместим с ``weights_only=True``)::

    {"format": "lazyvision-checkpoint", "version": 1,
     "model_state": <state_dict>, "task": "segmentation",
     "config": {...сериализуемые параметры запуска...},
     "metadata": {...сводка обучения...}, "created_utc": "..."}

Смысл: ``best.pth`` самодостаточен — ``lv.predict`` восстанавливает запуск
из одного файла (``run_config.json``/``run_metadata.json`` рядом остаются
для читаемости и совместимости, но необязательны).

Обратная совместимость: голые state_dict'ы, resume-чекпоинты
(``model_state_dict``) и старые обёртки (``model``/``state_dict``/
``model_state``) читаются :func:`extract_model_state` наравне с жирным
форматом — загрузчики не ломают существующие файлы.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import TYPE_CHECKING, Any

from lazyvision.paths import PathArg

if TYPE_CHECKING:
    from lazyvision.config import TrainConfig

__all__ = [
    "FAT_FORMAT",
    "FAT_VERSION",
    "build_fat_checkpoint",
    "checkpoint_to_train_config",
    "extract_model_state",
    "is_fat_checkpoint",
    "peek_checkpoint",
    "save_fat_checkpoint",
]

#: Маркер жирного чекпоинта в поле "format"
FAT_FORMAT = "lazyvision-checkpoint"
#: Версия формата (инкремент при несовместимых изменениях схемы)
FAT_VERSION = 1

# Ключи старых обёрток state_dict (ручные чекпоинты пользователей)
_WRAPPED_KEYS = ("model", "state_dict", "model_state")


def _json_safe(value: Any) -> Any:
    """Рекурсивно приводит значение к примитивам (гарантия weights_only-совместимости).

    dict/list/tuple — рекурсивно; str/int/float/bool/None — как есть;
    прочее (Path, тензор, дата) — ``str()``. ``model_state`` не трогает:
    тензоры весов — легальная нагрузка чекпоинта.
    """
    if isinstance(value, dict):
        return {k: _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def is_fat_checkpoint(obj: Any) -> bool:
    """Является ли объект жирным чекпоинтом (маркер ``format`` присутствует)."""
    return (isinstance(obj, dict)
            and obj.get("format") == FAT_FORMAT
            and "model_state" in obj)


def extract_model_state(obj: Any) -> Any:
    """Весы (state_dict) из любого поддерживаемого формата чекпоинта.

    Разбираются: жирный формат (``model_state``), resume-чекпоинт
    (``model_state_dict``), старые обёртки (``model``/``state_dict``/
    ``model_state``) и голый state_dict (возвращается как есть).
    """
    if is_fat_checkpoint(obj):
        return obj["model_state"]
    if isinstance(obj, dict):
        if "model_state_dict" in obj:
            return obj["model_state_dict"]
        for key in _WRAPPED_KEYS:
            if key in obj and isinstance(obj[key], dict):
                return obj[key]
    return obj


def build_fat_checkpoint(model_state: Any, *, task: str | None,
                         config: dict, metadata: dict) -> dict:
    """Собирает жирный чекпоинт v1 из весов и артефактов запуска.

    Args:
        model_state: state_dict лучших весов (тензоры переносимости:
            на CPU — нормализует :func:`save_fat_checkpoint`).
        task: имя задачи (для восстановления ``lv.predict``/``lv.load``).
        config: сериализуемые параметры запуска (как ``_config_params()``;
            пути/кортежи нормализованы в JSON-совместимые типы).
        metadata: сводка обучения (``collect_run_metadata``).
    """
    from datetime import datetime, timezone

    return {
        "format": FAT_FORMAT,
        "version": FAT_VERSION,
        "model_state": model_state,
        "task": task,
        "config": _json_safe(config),
        "metadata": _json_safe(metadata),
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


def save_fat_checkpoint(path: PathArg, model_state: Any, *,
                        task: str | None, config: dict, metadata: dict) -> Path:
    """Сохраняет жирный чекпоинт; CUDA-тензоры весов переносит на CPU.

    Returns:
        Путь к сохранённому файлу.
    """
    import torch

    path = Path(os.fspath(path))
    os.makedirs(path.parent or ".", exist_ok=True)
    if isinstance(model_state, dict):
        model_state = {k: (v.cpu() if torch.is_tensor(v) and v.is_cuda else v)
                       for k, v in model_state.items()}
    payload = build_fat_checkpoint(model_state, task=task, config=config,
                                   metadata=metadata)
    torch.save(payload, path)
    return path


def peek_checkpoint(path: PathArg) -> dict | None:
    """Лёгкий зонд файла чекпоинта (mmap — данные не читаются целиком).

    Returns:
        Жирный чекпоинт, либо ``None`` — если файл нечитаем, это голый
        state_dict / resume-чекпоинт (старый формат) или не-torch файл.
    """
    import torch

    try:
        obj = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    except Exception:  # noqa: BLE001 — любой сбой зонда = «не жирный»
        return None
    return obj if is_fat_checkpoint(obj) else None


def checkpoint_to_train_config(obj: Any) -> TrainConfig | None:
    """Жирный чекпоинт → ``TrainConfig`` (task + params) для восстановления.

    ``None``, если объект — не жирный чекпоинт (legacy-файл: конфиг лежит
    рядом в ``run_config.json``).
    """
    from lazyvision.config import TrainConfig

    if not is_fat_checkpoint(obj):
        return None
    return TrainConfig(task=obj.get("task") or "segmentation",
                       params=dict(obj["config"]))
