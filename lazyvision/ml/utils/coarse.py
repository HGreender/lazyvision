"""Грубый приор-канал (вариант 2): контекст страницы для тайловой сегментации.

Три утилиты одного пайплайна:
  * ``resize_pair`` — ресайл пары «страница+маска» для обучения грубой
    (глобальной) модели;
  * ``make_coarse_prior`` — GT-маска → приор в нативном масштабе с
    деградацией (джиттер/blur/dropout), имитирующей предсказание глобальной
    модели при инференсе (мостик train→inference);
  * ``upsample_prior`` — грубая карта вероятностей глобальной модели →
    нативный масштаб для тайлового инференса.
"""
from typing import overload

import cv2
import numpy as np

__all__ = ["resize_pair", "make_coarse_prior", "upsample_prior"]


@overload
def resize_pair(image: np.ndarray, mask: None,
                long_side: int) -> np.ndarray: ...


@overload
def resize_pair(image: np.ndarray, mask: np.ndarray,
                long_side: int) -> tuple[np.ndarray, np.ndarray]: ...


def resize_pair(image: np.ndarray, mask: np.ndarray | None,
                long_side: int):
    """Ресайл пары «страница+маска» так, чтобы длинная сторона = ``long_side``.

    Изображение — INTER_AREA; маска — INTER_AREA с бинаризацией (>127):
    покрытие сохраняется, границы остаются чёткими. Маска опциональна
    (``None`` — ресайл только изображения). До ``long_side`` не апскейлим:
    нативный масштаб уже достаточен для грубой модели.

    Args:
        image: (H, W) или (H, W, C) uint8.
        mask: (H, W) uint8 0/255 или None.
        long_side: целевая длинная сторона.

    Returns:
        Только изображение, либо кортеж (image, mask).
    """
    if long_side <= 0:
        raise ValueError(f"long_side должен быть положительным, получен {long_side}")
    h, w = image.shape[:2]
    scale = long_side / max(h, w)
    if scale >= 1.0:
        # до long_side не апскейлим — нативный масштаб уже достаточен
        if mask is None:
            return image
        return image, mask
    nh, nw = max(1, round(h * scale)), max(1, round(w * scale))
    resized = cv2.resize(image, (nw, nh), interpolation=cv2.INTER_AREA)
    if mask is None:
        return resized
    resized_mask = cv2.resize(mask, (nw, nh), interpolation=cv2.INTER_AREA)
    return resized, ((resized_mask > 127).astype(np.uint8) * 255)


def _shift(arr: np.ndarray, dy: int, dx: int) -> np.ndarray:
    """Целочисленный сдвиг карты на (dy, dx) пикселей с доп. нулями."""
    h, w = arr.shape
    out = np.zeros_like(arr)
    y0, y1 = max(0, dy), min(h, h + dy)
    x0, x1 = max(0, dx), min(w, w + dx)
    sy, sx = max(0, -dy), max(0, -dx)
    out[y0:y1, x0:x1] = arr[sy:sy + (y1 - y0), sx:sx + (x1 - x0)]
    return out


def make_coarse_prior(mask: np.ndarray, coarse_size: int, *,
                      seed: int | None = None,
                      blur_sigma: float = 2.0,
                      jitter_cells: int = 2,
                      dropout_prob: float = 0.1) -> np.ndarray:
    """GT-маска → грубый приор (H, W) float32 в [0, 1] с деградацией.

    Шаги: даунскейл до сетки ``coarse_size`` (INTER_AREA — покрытие),
    джиттер (сдвиг на ±``jitter_cells`` ячеек), гауссов blur (симулирует
    размытое предсказание глобальной модели), dropout (с вероятностью
    ``dropout_prob`` приор обнуляется — симулирует промах модели), апсемйл
    в нативный масштаб (INTER_LINEAR). Деградация мостит train→inference:
    при обучении приор «идеальный» (GT), при инференсе — предсказание.

    Args:
        mask: (H, W) uint8 0/255 (GT-маска страницы).
        coarse_size: сторона грубой сетки (длинная сторона).
        seed: seed rng (``None`` — невоспроизводимо); фиксация нужна для
            тестов и воспроизводимости эпох.
        blur_sigma: sigma гауссова blur грубой карты (0 — без blur).
        jitter_cells: амплитуда джиттера в ячейках грубой сетки.
        dropout_prob: вероятность обнуления приора (промах модели).

    Returns:
        (H, W) float32 в [0, 1] — приор в нативном масштабе.
    """
    mask = np.asarray(mask)
    if mask.ndim != 2:
        raise ValueError(f"mask должен быть (H, W), получен shape {mask.shape}")
    if coarse_size <= 0:
        raise ValueError(f"coarse_size должен быть положительным, получен {coarse_size}")
    h, w = mask.shape
    rng = np.random.default_rng(seed)

    scale = coarse_size / max(h, w)
    ch, cw = max(1, round(h * scale)), max(1, round(w * scale))
    coarse = cv2.resize((mask > 127).astype(np.float32), (cw, ch),
                        interpolation=cv2.INTER_AREA)

    if dropout_prob > 0.0 and rng.random() < dropout_prob:
        coarse = np.zeros_like(coarse)  # промах глобальной модели
    else:
        if jitter_cells > 0:
            dy = int(rng.integers(-jitter_cells, jitter_cells + 1))
            dx = int(rng.integers(-jitter_cells, jitter_cells + 1))
            coarse = _shift(coarse, dy, dx)
        if blur_sigma > 0.0:
            ksize = max(3, int(blur_sigma * 6) | 1)
            coarse = cv2.GaussianBlur(coarse, (ksize, ksize), blur_sigma)

    prior = cv2.resize(coarse, (w, h), interpolation=cv2.INTER_LINEAR)
    return np.clip(prior, 0.0, 1.0).astype(np.float32)


def upsample_prior(probs: np.ndarray, native_shape: tuple[int, int]) -> np.ndarray:
    """Грубая карта вероятностей → нативный масштаб (H, W) float32 [0, 1].

    Билинейный апсемйл — для предсказаний глобальной модели при инференсе.
    """
    probs = np.asarray(probs, dtype=np.float32)
    h, w = native_shape
    if probs.shape == (h, w):
        return np.asarray(np.clip(probs, 0.0, 1.0), dtype=np.float32)
    up = np.asarray(cv2.resize(probs, (w, h), interpolation=cv2.INTER_LINEAR),
                    dtype=np.float32)
    return np.asarray(np.clip(up, 0.0, 1.0), dtype=np.float32)
