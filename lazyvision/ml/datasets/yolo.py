"""Формат YOLO-seg: бинарные маски → инстанс-полигоны (labels/*.txt + data.yaml).

YOLO-seg (ultralytics) ждёт разметку в своём формате: рядом с папкой
``images/`` — папка ``labels/`` с текстовыми файлами той же структуры,
где каждая строка — ``<class> <x1> <y1> <x2> <y2> ...`` (полигон внешнего
контура, координаты нормированы на ширину/высоту изображения), плюс
``data.yaml`` с путями и именами классов.

Здесь бинарные маски (0/255) сворачиваются в этот формат: связные
компоненты → внешние контуры (:func:`cv2.findContours`, RETR_EXTERNAL —
«дырки» в полигонах YOLO не поддерживаются) → нормированные полигоны.
Контуры меньше ``min_area_px`` пикселей отбрасываются (шум/мелкий текст);
изображения без валидных контуров получают пустой label-файл —
негативные сэмплы (фон) нужны обучению детектора.
Несколько пар ``(img_dir, mask_dir)`` = несколько классов: пары
сопоставляются по индексу (как в ``collect_pairs``), class_id — индекс
пары; одно изображение может получить инстансы из нескольких масок
(строки всех классов в одном label-файле). Подпапки изображений
зеркалируются внутри ``images/`` и ``labels/`` (коллизии имён страниц
в разных папках невозможны).

Нормировка координат — от размеров маски (для пар «страница-маска»
размеры совпадают; чтение изображений только ради сторон не выполняется)."""
from __future__ import annotations

import os
import random
import shutil
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from loguru import logger

from lazyvision.ml.datasets.pairing import collect_pairs, normalize_mask_suffix
from lazyvision.paths import PathArg

__all__ = ["masks_to_yolo_dataset"]

#: Имя файла датасета ultralytics
DATA_YAML_NAME = "data.yaml"


def _contours_to_yolo_lines(mask: np.ndarray,
                            class_id: int,
                            min_area_px: int) -> tuple[list[str], int]:
    """Бинарная маска → строки YOLO-seg (внешние контуры); (lines, skipped).

    Координаты нормированы на (width, height) маски и зажаты в [0, 1];
    контуры площади < ``min_area_px`` пропускаются со счётчиком.
    """
    binary = (mask > 127).astype(np.uint8)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    height, width = mask.shape[:2]
    lines: list[str] = []
    skipped = 0
    for cnt in contours:
        if cv2.contourArea(cnt) < min_area_px:
            skipped += 1
            continue
        pts = cnt.reshape(-1, 2).astype(np.float64)
        if pts.shape[0] < 3:
            continue
        xs = np.clip(pts[:, 0] / width, 0.0, 1.0)
        ys = np.clip(pts[:, 1] / height, 0.0, 1.0)
        coords = " ".join(f"{x:.6f} {y:.6f}" for x, y in zip(xs, ys, strict=True))
        lines.append(f"{class_id} {coords}")
    return lines, skipped


def _relative_image_path(img_path: str, root: str | None) -> str:
    """Относительный путь изображения внутри датасета (зеркалит подпапки)."""
    if root is None:
        # редкий случай (разные диски/несопоставимые пути) — плоское имя
        return Path(img_path).name
    return os.path.relpath(img_path, root)


def _place_image(src: str, dst: Path, copy_images: bool) -> None:
    """Кладёт изображение в датасет: копия (по умолчанию) или симлинк."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    if copy_images:
        shutil.copy2(src, dst)
        return
    try:
        os.symlink(os.path.abspath(src), dst)
    except OSError:
        # симлинк недоступен (например, Windows без прав) — страховка копией
        logger.warning(f"YOLO: симлинк недоступен для {dst.name} — копирую файл")
        shutil.copy2(src, dst)


def _write_data_yaml(path: Path, dataset_dir: Path, class_names: dict[int, str]) -> None:
    """Пишет data.yaml вручную (pyyaml — не зависимость лёгкого ядра)."""
    names_block = "\n".join(f"  {cid}: {name}" for cid, name in sorted(class_names.items()))
    content = (
        f"# Сгенерировано lazyvision (masks_to_yolo_dataset) автоматически\n"
        f"# Правки допустимы; регенерация перезапишет файл\n"
        f"path: {dataset_dir}\n"
        f"train: images/train\n"
        f"val: images/val\n"
        f"names:\n"
        f"{names_block}\n"
    )
    path.write_text(content, encoding="utf-8")


def masks_to_yolo_dataset(img_dirs: list[PathArg],
                          mask_dirs: list[PathArg],
                          output_dir: PathArg,
                          mask_suffix: str | list[str] = "_mask",
                          class_names: list[str] | None = None,
                          min_area_px: int = 16,
                          train_ratio: float = 0.8,
                          seed: int = 42,
                          copy_images: bool = True) -> dict[str, Any]:
    """Конвертирует пары «изображение-бинарная маска» в датасет YOLO-seg.

    Args:
        img_dirs: папки с изображениями.
        mask_dirs: папки с бинарными масками; сопоставляются с ``img_dirs``
            по индексу — каждая пара = один класс (class_id = индекс пары).
        output_dir: папка датасета (создаётся ``images/`` + ``labels/``
            с подпапками ``train/``/``val/`` и ``data.yaml``).
        mask_suffix: суффикс(ы) имени маски (как в ``collect_pairs``).
        class_names: имена классов для ``data.yaml``; длина должна
            совпадать с ``len(mask_dirs)``. По умолчанию — имена папок масок.
        min_area_px: минимальная площадь контура (пиксели); меньшее — шум,
            отбрасывается.
        train_ratio: доля изображений в train (остальное — val).
        seed: seed перемешивания сплита.
        copy_images: ``True`` — копировать изображения в датасет;
            ``False`` — симлинки (с запасным копированием, если недоступны).

    Returns:
        Статистика: ``images``, ``instances``, ``train_images``,
        ``val_images``, ``skipped_small_contours``, ``missing_masks``,
        ``unreadable_masks``, ``classes`` (id → имя), ``dataset_dir``,
        ``data_yaml``.

    Raises:
        ValueError: длины ``img_dirs``/``mask_dirs`` не совпадают,
            неверный ``class_names``/``train_ratio`` или ни одной пары.
    """
    if len(img_dirs) != len(mask_dirs):
        raise ValueError(
            f"YOLO: число папок изображений ({len(img_dirs)}) и масок "
            f"({len(mask_dirs)}) должно совпадать (пары сопоставляются по индексу)")
    if not img_dirs:
        raise ValueError("YOLO: не задано ни одной папки с изображениями")
    if not 0.0 < train_ratio <= 1.0:
        raise ValueError(f"YOLO: train_ratio должен быть в (0, 1], получен {train_ratio}")
    if class_names is not None and len(class_names) != len(mask_dirs):
        raise ValueError(
            f"YOLO: class_names ({len(class_names)}) должно совпадать с числом "
            f"папок масок ({len(mask_dirs)})")

    suffixes = normalize_mask_suffix(mask_suffix)
    out_dir = Path(os.fspath(output_dir))
    out_dir.mkdir(parents=True, exist_ok=True)

    # Класс = индекс пары (img_dirs[i], mask_dirs[i]); одно изображение
    # может встречаться в нескольких парах — строки классов суммируются;
    # изображение без валидных контуров → пустой label (негативный сэмпл)
    entries: dict[str, list[str]] = {}
    missing_masks = 0
    unreadable_masks = 0
    skipped_small = 0
    for class_id, (img_dir, mask_dir) in enumerate(zip(img_dirs, mask_dirs, strict=True)):
        samples, missing = collect_pairs(
            [os.fspath(img_dir)], [os.fspath(mask_dir)], suffixes)
        missing_masks += missing
        for img_path, mask_path in samples:
            mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
            if mask is None:
                logger.warning(f"YOLO: маска не читается '{mask_path}' — пропущено")
                unreadable_masks += 1
                continue
            lines, skipped = _contours_to_yolo_lines(mask, class_id, min_area_px)
            skipped_small += skipped
            # пустой список строк не пропускаем: пустой label = негативный сэмпл
            entries.setdefault(img_path, []).extend(lines)

    if not entries:
        raise ValueError(
            "YOLO: ни одной валидной пары «изображение-маска» — проверьте "
            "пути, суффиксы масок и min_area_px")
    total_instances = sum(len(lines) for lines in entries.values())
    if total_instances == 0:
        raise ValueError(
            "YOLO: в масках нет ни одного валидного инстанса (все контуры "
            f"меньше min_area_px={min_area_px} или маски пустые) — "
            "обучение детектора без объектов невозможно")

    # Зеркалим подпапки относительно общего корня папок изображений
    img_dirs_abs = [os.path.abspath(os.fspath(d)) for d in img_dirs]
    try:
        common_root: str | None = os.path.commonpath(img_dirs_abs)
    except ValueError:
        common_root = None
        logger.warning("YOLO: папки изображений на разных дисках — "
                       "используются плоские имена (возможны коллизии)")

    # rel-путь → абсолютный источник (копирование/симлинк); сортировка
    # даёт детерминированный порядок записей до перемешивания сплитом
    rel_to_src = {_relative_image_path(img_path, common_root): img_path
                  for img_path in entries}
    dataset_items = sorted(
        (rel, rel_to_src[rel], entries[rel_to_src[rel]])
        for rel in rel_to_src
    )
    random.Random(seed).shuffle(dataset_items)
    # хотя бы одно изображение в train (иначе малые датасеты падают;
    # при len == 1 val дублирует train с предупреждением ниже)
    split_idx = (max(1, int(len(dataset_items) * train_ratio))
                 if len(dataset_items) > 1 else 1)
    groups = {"train": dataset_items[:split_idx], "val": dataset_items[split_idx:]}
    if not groups["val"]:
        # train_ratio = 1.0 (или слишком мало данных): val = train —
        # ultralytics валидируется на train вместо падения на пустой папке
        logger.warning("YOLO: val-часть пуста — валидация по train-изображениям")
        groups["val"] = groups["train"]
    if not groups["train"]:
        raise ValueError("YOLO: train-часть пуста — уменьшите train_ratio")

    for split, group in groups.items():
        for rel, img_src, lines in group:
            _place_image(img_src, out_dir / "images" / split / rel, copy_images)
            label_path = out_dir / "labels" / split / Path(rel).with_suffix(".txt")
            label_path.parent.mkdir(parents=True, exist_ok=True)
            # пустой label-файл (негативный сэмпл) — пустой файл, не "\n"
            content = "\n".join(lines)
            label_path.write_text(content + "\n" if content else "", encoding="utf-8")

    names = ({cid: class_names[cid] for cid in range(len(class_names))}
             if class_names is not None else
             {cid: Path(os.fspath(d)).name for cid, d in enumerate(mask_dirs)})
    data_yaml = out_dir / DATA_YAML_NAME
    _write_data_yaml(data_yaml, out_dir, names)

    stats: dict[str, Any] = {
        "images": len(entries),
        "instances": total_instances,
        "train_images": len(groups["train"]),
        "val_images": len(groups["val"]),
        "skipped_small_contours": skipped_small,
        "missing_masks": missing_masks,
        "unreadable_masks": unreadable_masks,
        "classes": names,
        "dataset_dir": str(out_dir),
        "data_yaml": str(data_yaml),
    }
    logger.info(
        f"YOLO: датасет собран → {out_dir} (изображений: {stats['images']}, "
        f"инстансов: {stats['instances']}, train: {stats['train_images']}, "
        f"val: {stats['val_images']}, мелких контуров отброшено: {skipped_small})")
    return stats
