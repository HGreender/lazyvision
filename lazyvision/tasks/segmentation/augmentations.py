"""Разбор и подбор пайплайнов аугментаций для задачи сегментации.

Вынесено из ``net.py``: вся логика, связанная с аугментациями
(нормализация из пайплайна, проверка каналов, grayscale-адаптация
для 1-канальных моделей, сборка train/val-пайплайнов), в одном месте.
"""
from __future__ import annotations

import numpy as np
import torch
from albumentations import Normalize
from loguru import logger

from lazyvision.ml.augmentations import (
    get_coarse_prior_augmentation,
    get_grayscale_imagenet_augmentation,
    get_imagenet_encoder_augmentation,
)

__all__ = [
    "build_augmentations",
    "identity_collate",
    "resolve_augmentation",
]


def _norm_from_augmentation(augmentation):
    """Достаёт (mean, std) из A.Normalize в пайплайне аугментации; (None, None) если нет."""
    if augmentation is None:
        return None, None
    for t in getattr(augmentation, 'transforms', None) or []:
        if isinstance(t, Normalize):
            return list(t.mean), list(t.std)
    return None, None


def _check_augmentation_channels(val_augmentation, model_channels, model_name=None):
    """
    Ранняя ошибка, если аугментация даёт не столько же каналов, сколько ждёт модель.

    Прогоняет пробное изображение 8x8 RGB через валидационный пайплайн и
    сравнивает число каналов выхода с каналами модели. Превращает «непонятную»
    ошибку Conv2d в понятное сообщение с инструкцией. Нестандартные пайплайны
    (не A.Compose с image=...) не проверяются.
    """
    if model_channels is None or val_augmentation is None:
        return
    try:
        # пробник в каналах датасета: 2-канальные пайплайны (coarse_prior)
        # проверяются на 2-канальном входе, остальные — на RGB
        probe_ch = 2 if model_channels == 2 else 3
        probe = val_augmentation(
            image=np.zeros((8, 8, probe_ch), dtype=np.uint8))['image']
    except Exception:
        return
    if isinstance(probe, torch.Tensor):
        out_channels = probe.shape[0]
    elif isinstance(probe, np.ndarray) and probe.ndim == 3:
        out_channels = probe.shape[-1]
    else:
        return
    if out_channels != model_channels:
        raise ValueError(
            f"Модель '{model_name}' ожидает {model_channels} канал(ов), "
            f"но аугментация даёт {out_channels}. Передайте augmentation_fn, "
            f"совместимый с числом каналов модели (для 1-канальных моделей — "
            f"grayscale-пайплайн, например get_grayscale_imagenet_augmentation)."
        )


def resolve_augmentation(augmentation_fn, model_channels, verbose=False):
    """Выбирает пайплайн аугментаций под число каналов модели.

    1-канальные модели: датасет всегда отдаёт RGB, поэтому дефолтный пайплайн
    даёт 3-канальные тензоры, которые stem такой модели не примет. Автоматически
    переключаемся на grayscale-пайплайн (ToGray + Normalize с 1-канальными mean/std).
    2-канальные модели (coarse_prior): датасет отдаёт (grayscale + приор),
    переключаемся на 2-канальный пайплайн без ToGray и шумов.
    """
    if model_channels == 2 and augmentation_fn in (
            None, get_imagenet_encoder_augmentation, get_grayscale_imagenet_augmentation):
        if verbose:
            logger.info("Модель ожидает 2 канала (grayscale + coarse prior) — "
                        "автоматически переключаюсь на 2-канальный пайплайн аугментаций")
        return get_coarse_prior_augmentation
    if model_channels == 1 and augmentation_fn is get_imagenet_encoder_augmentation:
        if verbose:
            logger.info("Модель ожидает 1 канал — автоматически переключаюсь на "
                        "grayscale-пайплайн аугментаций")
        return get_grayscale_imagenet_augmentation
    return augmentation_fn


def build_augmentations(augmentation_fn, model_channels, image_size,
                        model_name=None, verbose=False):
    """Собирает train/val-пайплайны и нормализацию под число каналов модели.

    Returns:
        (aug_fn, train_aug, val_aug, (mean, std)): выбранная функция аугментаций,
        пайплайны обучения/валидации и (mean, std) из Normalize для тайлового
        инференса. Бросает ValueError, если каналы пайплайна не совпадают
        с каналами модели.
    """
    aug_fn = resolve_augmentation(augmentation_fn, model_channels, verbose)
    train_aug = aug_fn(phase='train', size=image_size)
    val_aug = aug_fn(phase='valid', size=image_size)
    _check_augmentation_channels(val_aug, model_channels, model_name)
    return aug_fn, train_aug, val_aug, _norm_from_augmentation(val_aug)


def identity_collate(my_batch):
    return my_batch
