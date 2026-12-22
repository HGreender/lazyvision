"""Схема сериализуемых параметров YOLO-seg запуска.

По тому же принципу, что :class:`lazyvision.config.SegmentationConfig`:
датакласс — единственный источник правды для сериализуемых полей
(``_YOLO_CONFIG_FIELDS``) и дефолтов конструктора ``YoloSegNet``
(``yolo_seg_defaults()``). Схема вынесена в пакет задачи (а не в ядровый
``config.py``): YOLO-seg — опциональная задача (extras ``[yolo]``),
ядро о ней не знает.
"""
from __future__ import annotations

from dataclasses import MISSING, dataclass, fields
from typing import Any

from lazyvision.paths import PathArg

__all__ = ["DEFAULT_YOLO_MODEL", "YoloSegConfig", "yolo_seg_defaults", "_YOLO_CONFIG_FIELDS"]

#: Дефолтная модель YOLO-seg (ultralytics скачает веса автоматически)
DEFAULT_YOLO_MODEL = "yolo11n-seg.pt"


@dataclass
class YoloSegConfig:
    """Схема сериализуемых параметров YOLO-seg запуска.

    Имена полей совпадают с атрибутами ``YoloSegNet`` — конфиг
    сериализуется через ``YoloSegNet._config_params()`` и восстанавливается
    через ``lv.from_config()`` / «магию весов» (``run_config.json`` рядом
    с весами). Гиперпараметры обучения — параметры ``ultralytics``
    (``imgsz``, ``epochs``, ``batch_size``, ``lr0``, ``patience``).
    """

    #: модель YOLO: имя весов ultralytics (``"yolo11n-seg.pt"`` —
    #: скачается автоматически) или путь к ``.pt``; по умолчанию —
    #: ``DEFAULT_YOLO_MODEL``
    model_name: str | None = DEFAULT_YOLO_MODEL
    #: путь к весам (инференс/дообучение); приоритетнее ``model_name``
    model_path: PathArg | None = None

    # --- данные: пары «изображение-бинарная маска» --------------------------
    train_img_dirs: list[PathArg] | None = None
    train_mask_dirs: list[PathArg] | None = None
    mask_suffix: str | list[str] = "_mask"
    # COCO: JSON-аннотации → бинарные маски (тот же конverter, что и в
    # segmentation); coco_ann_file взаимоисключен с train_img_dirs/
    # train_mask_dirs (пары строятся из аннотаций)
    coco_ann_file: PathArg | None = None
    coco_image_dir: PathArg | None = None
    coco_categories: list[str | int] | None = None
    coco_masks_dir: PathArg | None = None

    # --- конвертация масок → YOLO датасет -----------------------------------
    #: имена классов для data.yaml (длина = число пар img/mask dirs;
    #: по умолчанию — имена папок масок)
    class_names: list[str] | None = None
    #: минимальная площадь контура (пиксели); меньшее отбрасывается как шум
    min_area_px: int = 16
    train_ratio: float = 0.8
    train_val_seed: int = 42
    #: куда собирать YOLO-датасет (images/ + labels/ + data.yaml);
    #: по умолчанию — ``<папка весов>/yolo_dataset``
    yolo_dataset_dir: PathArg | None = None
    #: ``True`` — копировать изображения в датасет, ``False`` — симлинки
    copy_images: bool = True

    # --- гиперпараметры обучения (ultralytics) ------------------------------
    imgsz: int = 640
    epochs: int = 100
    batch_size: int = 4
    device_id: int = 0
    lr0: float = 0.01
    patience: int = 20

    def to_kwargs(self) -> dict[str, Any]:
        """Параметры конструктора ``YoloSegNet`` (для ``from_config``)."""
        return {f.name: getattr(self, f.name) for f in fields(self)}


def yolo_seg_defaults() -> dict[str, Any]:
    """Дефолты полей ``YoloSegConfig`` — единственный источник дефолтов запуска.

    Конструктор ``YoloSegNet`` выводит свои дефолты отсюда; тест-страж
    сверяет эффективные дефолты готового объекта с этой схемой.
    """
    out: dict[str, Any] = {}
    for f in fields(YoloSegConfig):
        if f.default is not MISSING:
            out[f.name] = f.default
        elif f.default_factory is not MISSING:
            out[f.name] = f.default_factory()
        else:
            out[f.name] = None
    return out


#: Поля, которые сериализуются в TrainConfig — выводятся из схемы (источник
#: правды: YoloSegConfig)
_YOLO_CONFIG_FIELDS = tuple(f.name for f in fields(YoloSegConfig))
