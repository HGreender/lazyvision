"""Канальный контракт: модель ↔ датасет ↔ пайплайн аугментаций.

Единственный источник правды на вопрос «сколько каналов ждёт модель и
сколько реально даёт пайплайн аугментаций»:

- ``get_model_in_channels`` — модель → число входных каналов;
- ``resolve_augmentation`` — подбор пайплайна под число каналов модели
  (пайплайны объявляют ``output_channels``; дефолты библиотеки
  автопереключаются, кастомные проходят как есть);
- ``check_prior_consistency`` — ``coarse_prior`` ⇔ 2-канальная модель;
- ``_check_augmentation_channels`` — пробник: несовпадение каналов или
  падение пайплайна на пробном входе даёт понятную ValueError сразу
  при создании запуска, а не в середине обучения;
- ``_norm_from_augmentation`` — mean/std из ``A.Normalize`` для тайлового
  инференса;
- ``build_augmentations`` — сборка train/val-пайплайнов и нормализации.

Конвенция библиотеки: модель принимает «сырые» каналы, конвертация каналов
(RGB -> gray, стек [gray, приор]) выполняется датасетом/пайплайном до модели,
а не внутри неё.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from loguru import logger

__all__ = [
    "build_augmentations",
    "check_prior_consistency",
    "get_model_in_channels",
    "resolve_augmentation",
]


def get_model_in_channels(model) -> int | None:
    """
    Число входных каналов модели или None, если определить не удалось.

    Порядок определения:
    1. Шаблон segmentation_models: ``model.encoder._conv_stem.in_channels``
       (Unet/PSPNet/DeepLabV3+ и другие архитектуры smp);
    2. Универсальный fallback: ``in_channels`` первого ``Conv2d`` в обходе
       ``model.modules()`` (для ``nn.Sequential`` и кастомных моделей это
       входной свёрточный слой).

    Args:
        model: torch-модель (или None).

    Returns:
        int | None: число каналов; None — если ни шаблон smp, ни Conv2d не найдены.
    """
    if model is None:
        return None
    encoder = getattr(model, 'encoder', None)
    stem = getattr(encoder, '_conv_stem', None)
    if stem is not None:
        return int(stem.in_channels)
    for module in model.modules():
        if isinstance(module, nn.Conv2d):
            return int(module.in_channels)
    return None


def check_prior_consistency(model_channels, coarse_prior):
    """``coarse_prior`` должен соответствовать каналам модели: True ⇔ 2 канала."""
    if model_channels is not None and coarse_prior != (model_channels == 2):
        raise ValueError(
            f"coarse_prior={coarse_prior} не согласуется с числом каналов модели "
            f"({model_channels}): приор требует 2-канальную модель "
            f"(efficientnetb4_unet++_2ch), и 2-канальная модель без "
            f"coarse_prior неприменима — датасет отдаёт RGB/grayscale")


def _norm_from_augmentation(augmentation):
    """Достаёт (mean, std) из A.Normalize в пайплайне аугментации; (None, None) если нет."""
    if augmentation is None:
        return None, None
    from albumentations import Normalize
    for t in getattr(augmentation, 'transforms', None) or []:
        if isinstance(t, Normalize):
            return list(t.mean), list(t.std)
    return None, None


def _check_augmentation_channels(val_augmentation, model_channels, model_name=None):
    """
    Ранняя ошибка, если аугментация несовместима с каналами модели.

    Прогоняет пробное изображение (8x8, в каналах датасета: 2 для coarse_prior,
    иначе 3) через валидационный пайплайн и сравнивает число каналов выхода
    с каналами модели. Пайплайн, падающий на пробном входе (например, ToGray
    на 2-канальном входе), даёт понятную ValueError с исходной ошибкой —
    кастомная несовместимая аугментация падает сразу при создании запуска,
    а не в середине обучения непонятным TypeError.
    """
    if model_channels is None or val_augmentation is None:
        return
    # пробник в каналах датасета: 2-канальные пайплайны (coarse_prior)
    # проверяются на 2-канальном входе, остальные — на RGB
    probe_ch = 2 if model_channels == 2 else 3
    try:
        probe = val_augmentation(
            image=np.zeros((8, 8, probe_ch), dtype=np.uint8))['image']
    except Exception as e:
        raise ValueError(
            f"Модель '{model_name}' ожидает {model_channels} канал(ов), но пайплайн "
            f"аугментаций падает на входе в {probe_ch} канал(ов): "
            f"{type(e).__name__}: {e}. Передайте augmentation_fn, совместимый "
            f"с числом каналов модели (для 1-канальных моделей — grayscale-пайплайн, "
            f"для 2-канальных (coarse_prior) — пайплайн без ToGray, например "
            f"get_coarse_prior_augmentation)."
        ) from e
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

    Пайплайны библиотеки объявляют ``output_channels`` — число каналов,
    которое отдают модели. Если объявление совпадает с каналами модели,
    пайплайн берётся как есть. Дефолтные пайплайны (imagenet/grayscale)
    автопереключаются на совместимые с каналами модели: 1 канал —
    grayscale (ToGray + Normalize с 1-канальными mean/std), 2 канала
    (coarse_prior) — 2-канальный пайплайн без ToGray и шумов. Кастомные
    пайплайны проходят как есть: их совместимость проверяет пробник
    ``_check_augmentation_channels`` в ``build_augmentations``.
    """
    if model_channels is None:
        return augmentation_fn
    if getattr(augmentation_fn, "output_channels", None) == model_channels:
        return augmentation_fn
    # ленивый импорт: модуль не тянет albumentations на импорте
    from lazyvision.ml.augmentations import (
        get_coarse_prior_augmentation,
        get_grayscale_imagenet_augmentation,
        get_imagenet_encoder_augmentation,
    )
    if augmentation_fn is None:
        candidate = get_coarse_prior_augmentation if model_channels == 2 else None
    elif augmentation_fn in (get_imagenet_encoder_augmentation,
                             get_grayscale_imagenet_augmentation):
        candidate = {1: get_grayscale_imagenet_augmentation,
                     2: get_coarse_prior_augmentation}.get(model_channels)
    else:
        candidate = None
    if candidate is None or candidate is augmentation_fn:
        return augmentation_fn
    if verbose:
        logger.info(f"Модель ожидает {model_channels} канал(ов) — автоматически "
                    f"переключаюсь на пайплайн аугментаций под это число каналов")
    return candidate


def build_augmentations(augmentation_fn, model_channels, image_size,
                        model_name=None, verbose=False):
    """Собирает train/val-пайплайны и нормализацию под число каналов модели.

    Returns:
        (aug_fn, train_aug, val_aug, (mean, std)): выбранная функция аугментаций,
        пайплайны обучения/валидации и (mean, std) из Normalize для тайлового
        инференса. Бросает ValueError, если каналы пайплайна не совпадают
        с каналами модели или пайплайн несовместим с их числом.
    """
    aug_fn = resolve_augmentation(augmentation_fn, model_channels, verbose)
    train_aug = aug_fn(phase='train', size=image_size)
    val_aug = aug_fn(phase='valid', size=image_size)
    _check_augmentation_channels(val_aug, model_channels, model_name)
    return aug_fn, train_aug, val_aug, _norm_from_augmentation(val_aug)
