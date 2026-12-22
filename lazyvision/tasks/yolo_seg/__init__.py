"""Задача YOLO-seg (ultralytics): бинарные маски/COCO → датасет → обучение.

Класс ``YoloSegNet`` живёт в подмодуле ``net.py`` и подгружается лениво:
этот модуль лёгкий (без torch/cv2/ultralytics) — его импортируют
``tasks/__init__`` и ``api`` на этапе импорта пакета. Зависимость задачи —
extras ``[yolo]`` (``pip install lazyvision[yolo]``); ultralytics
импортируется лениво, в ``fit()``/``predict_folder()``.

Структура пакета ``tasks/yolo_seg/``:

- ``net.py`` — ``YoloSegNet``: обёртка над ``ultralytics.YOLO``
  (конвертация датасета, fit, predict → бинарные маски);
- ``config.py`` — ``YoloSegConfig``: схема сериализуемых параметров
  (единственный источник правды, как ``SegmentationConfig``).

Отличие от segmentation: обучение целиком делегируется ultralytics
(свои лоссы/аугментации/оптимизатор); lazyvision добавляет конвертацию
данных, метаданные запусков (run_config/run_metadata) и единый UX
(``lv.train``/``lv.predict``/«магия весов»).
"""
from __future__ import annotations

from typing import Any

from lazyvision.registry import TASK_REGISTRY
from lazyvision.tasks.base import TaskSpec

__all__ = [
    "YOLO_SEGMENTATION_TASK",
    "YoloSegNet",
    "build_yolo_segmentation",
]

# Тяжёлые имена подгружаются лениво (PEP 562): import lazyvision не тянет
# torch/cv2/ultralytics — базовая установка остаётся лёгкой.
_LAZY_ATTRS = {
    "YoloSegNet": "net",
}


def __getattr__(name: str):
    """Ленивая загрузка YoloSegNet (PEP 562)."""
    if name in _LAZY_ATTRS:
        import importlib
        module = importlib.import_module(
            f"lazyvision.tasks.yolo_seg.{_LAZY_ATTRS[name]}")
        value = getattr(module, name)
        globals()[name] = value  # кэш: повторные обращения минуют __getattr__
        return value
    raise AttributeError(
        f"module 'lazyvision.tasks.yolo_seg' has no attribute '{name}'")


def build_yolo_segmentation(model: str | None = None,
                            loss: str | None = None,
                            **kwargs: Any):
    """Создаёт ``YoloSegNet`` для задачи YOLO-seg.

    Импорты внутри функции — чтобы модуль задач не тянул torch/ultralytics
    на этапе импорта пакета (задел под ленивые extras).

    Args:
        model: имя/путь весов YOLO (``"yolo11n-seg.pt"``); ``None`` —
            дефолт из схемы ``YoloSegConfig``.
        loss: игнорируется — ultralytics управляет собственными лоссами
            (сигнатура builder'а — часть контракта ``lv.train()``).
        **kwargs: параметры ``YoloSegNet`` (данные, гиперпараметры).
    """
    from lazyvision.tasks.yolo_seg.net import YoloSegNet

    if model is not None:
        kwargs["model_name"] = model
    return YoloSegNet(**kwargs)


YOLO_SEGMENTATION_TASK = TaskSpec(
    name="yolo_segmentation",
    description="YOLO-seg инстанс-сегментация (ultralytics): "
                "бинарные маски/COCO → YOLO-датасет → обучение и инференс",
    default_model=None,
    default_loss=None,
    builder=build_yolo_segmentation,
    tags=["vision", "instance-segmentation", "yolo"],
)

TASK_REGISTRY.register("yolo_segmentation")(YOLO_SEGMENTATION_TASK)
