"""Шим: канальная логика аугментаций переехала в ``lazyvision.ml.channels``.

``build_augmentations`` и ``resolve_augmentation`` сохранены для обратной
совместимости импортов из ``lazyvision.tasks.segmentation.augmentations``.
``identity_collate`` отсюда удалён как мёртвый код (рабочая копия —
``lazyvision.inference.identity_collate``).
"""
from lazyvision.ml.channels import (  # noqa: F401
    build_augmentations,
    resolve_augmentation,
)

__all__ = [
    "build_augmentations",
    "resolve_augmentation",
]
