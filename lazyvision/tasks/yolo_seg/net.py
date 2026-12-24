"""Задача YOLO-seg: обёртка над ultralytics с контрактом метаданных lazyvision.

``YoloSegNet`` повторяет семантику ``SegmentationNet`` (конструктор →
``fit()`` → ``predict_folder()``), но обучениеdelegate'ирует ultralytics:

* данные — пары «изображение-бинарная маска» (или COCO JSON — тот же
  конвертер, что и в segmentation), которые ``fit()`` конвертирует в
  YOLO-датасет (:func:`lazyvision.ml.datasets.yolo.masks_to_yolo_dataset`);
* ``fit()`` — ``YOLO.train()``; лучшие веса копируются в ``save_model_path``,
  рядом автоматически кладутся ``run_config.json`` и ``run_metadata.json``
  (контракт ``FastModel`` — «магия весов» и аудит запуска работают);
* ``predict_folder()`` — ``YOLO.predict()`` → бинарные маски PNG
  (объединение инстансов кадра).

Модуль лёгкий: ultralytics (extras ``[yolo]``) импортируется лениво —
с понятной подсказкой об установке; ``import lazyvision`` его не тянет.

Ограничение v1: тайлинга нет — ultralytics сжимает кадр до ``imgsz``
(640×640 по умолчанию). Для огромных страниц (манга 30+ Мпикс) задайте
``imgsz`` выше либо предварительно нарежьте страницы тайлами.
"""
from __future__ import annotations

import csv
import json
import os
import shutil
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from loguru import logger

from lazyvision.paths import PathArg, resolve_path, resolve_path_list
from lazyvision.protocol import FastModel
from lazyvision.tasks.yolo_seg.config import (
    _YOLO_CONFIG_FIELDS,
    DEFAULT_YOLO_MODEL,
    YoloSegConfig,
    yolo_seg_defaults,
)

__all__ = ["YoloSegNet"]

_CFG_DEFAULTS = yolo_seg_defaults()

#: Имя подпапки ultralytics-артефактов обучения рядом с весами
_RUNS_SUBDIR = "yolo_runs"


def _require_ultralytics():
    """Ленивый импорт ultralytics с понятной подсказкой (extras ``[yolo]``)."""
    try:
        from ultralytics import YOLO
    except ImportError as e:
        raise RuntimeError(
            "Задача 'yolo_segmentation' требует ultralytics: "
            "pip install lazyvision[yolo] (или pip install ultralytics)"
        ) from e
    return YOLO


class YoloSegNet(FastModel):
    """YOLO-seg задача: обучение и инференс через ultralytics с метаданными lazyvision.

    Все пути принимаются как ``str``, так и ``pathlib.Path``; относительные
    пути резолвятся относительно ``base_dir``::

        net = lv.train(task="yolo_segmentation",
                       train_img_dirs=["Raw"], train_mask_dirs=["Mask"],
                       mask_suffix="_mask", imgsz=640, epochs=50)
        net.fit(save_model_path="runs/yolo/best.pt")

        net.predict_folder("new_pages/", "out_masks/")

    Данные можно задать и COCO-аннотациями (конвертер тот же, что в
    segmentation): JSON рендерится в бинарные маски и конвертируется
    в YOLO-датасет::

        net = lv.train(task="yolo_segmentation",
                       coco_ann_file="data/train.coco.json")
    """

    task = "yolo_segmentation"

    def __init__(
            self,
            model_name: str | None = _CFG_DEFAULTS["model_name"],
            model_path: PathArg | None = _CFG_DEFAULTS["model_path"],
            train_img_dirs: list[PathArg] | None = _CFG_DEFAULTS["train_img_dirs"],
            train_mask_dirs: list[PathArg] | None = _CFG_DEFAULTS["train_mask_dirs"],
            mask_suffix: str | list[str] = _CFG_DEFAULTS["mask_suffix"],
            coco_ann_file: PathArg | None = _CFG_DEFAULTS["coco_ann_file"],
            coco_image_dir: PathArg | None = _CFG_DEFAULTS["coco_image_dir"],
            coco_categories: list[str | int] | None = _CFG_DEFAULTS["coco_categories"],
            coco_masks_dir: PathArg | None = _CFG_DEFAULTS["coco_masks_dir"],
            class_names: list[str] | None = _CFG_DEFAULTS["class_names"],
            min_area_px: int = _CFG_DEFAULTS["min_area_px"],
            train_ratio: float = _CFG_DEFAULTS["train_ratio"],
            train_val_seed: int = _CFG_DEFAULTS["train_val_seed"],
            yolo_dataset_dir: PathArg | None = _CFG_DEFAULTS["yolo_dataset_dir"],
            copy_images: bool = _CFG_DEFAULTS["copy_images"],
            imgsz: int = _CFG_DEFAULTS["imgsz"],
            epochs: int = _CFG_DEFAULTS["epochs"],
            batch_size: int = _CFG_DEFAULTS["batch_size"],
            device_id: int = _CFG_DEFAULTS["device_id"],
            lr0: float = _CFG_DEFAULTS["lr0"],
            patience: int = _CFG_DEFAULTS["patience"],
            verbose: bool = True,
            base_dir: PathArg | None = None
    ):
        """Конструктор ``YoloSegNet`` — параметры из схемы ``YoloSegConfig``.

        Args:
            model_name: имя весов ultralytics (``"yolo11n-seg.pt"`` —
                скачается автоматически при первом обучении) или путь к ``.pt``.
            model_path: путь к весам — приоритетнее ``model_name``
                (инференс обученной модели / дообучение с checkpoints).
            train_img_dirs: папки с изображениями; пара с ``train_mask_dirs``
                по индексу = один класс.
            train_mask_dirs: папки с бинарными масками (0/255).
            mask_suffix: суффикс(ы) имени маски (как в segmentation).
            coco_ann_file: COCO JSON вместо папок (взаимоисключен с
                ``train_img_dirs``/``train_mask_dirs``).
            coco_image_dir: папка изображений для COCO (по умолчанию —
                подпапки images/imgs/img рядом с JSON).
            coco_categories: категории для COCO-масок (имена или id; ``None`` — все).
            coco_masks_dir: куда рендерить COCO-маски (по умолчанию
                ``<папка_аннотаций>/coco_masks``).
            class_names: имена классов для data.yaml (длина = число пар
                папок; по умолчанию — имена папок масок).
            min_area_px: минимальная площадь контура (пиксели); меньшее — шум.
            train_ratio: доля train в сплите (остальное — val).
            train_val_seed: seed сплита и обучения (воспроизводимость).
            yolo_dataset_dir: куда собирать YOLO-датасет (по умолчанию
                ``<папка весов>/yolo_dataset``).
            copy_images: ``True`` — копировать изображения в датасет,
                ``False`` — симлинки (экономия места на больших страницах).
            imgsz: размер входа YOLO (ultralytics сжимает кадр до него).
            epochs: число эпох обучения.
            batch_size: размер батча.
            device_id: ``-1`` — CPU, ``0``/``1``/... — GPU (как в segmentation).
            lr0: начальный lr (ultralytics).
            patience: эпохи без улучшения до early stopping (ultralytics).
            verbose: логирование ultralytics/предупреждения библиотеки.
            base_dir: базовая папка для относительных путей.
        """
        super().__init__(base_dir)

        # Сериализуемые параметры (схема YoloSegConfig — источник правды)
        self.model_name = model_name
        self.model_path = resolve_path(model_path, self.base_dir)
        self.train_img_dirs = resolve_path_list(train_img_dirs, self.base_dir)
        self.train_mask_dirs = resolve_path_list(train_mask_dirs, self.base_dir)
        self.mask_suffix = mask_suffix
        self.coco_ann_file = resolve_path(coco_ann_file, self.base_dir)
        self.coco_image_dir = resolve_path(coco_image_dir, self.base_dir)
        self.coco_categories = list(coco_categories) if coco_categories is not None else None
        self.coco_masks_dir = resolve_path(coco_masks_dir, self.base_dir)
        if self.coco_ann_file is not None and (train_img_dirs or train_mask_dirs):
            raise ValueError(
                "coco_ann_file несовместим с train_img_dirs/train_mask_dirs: "
                "при COCO обучающие пары строятся из аннотаций")
        self.class_names = list(class_names) if class_names is not None else None
        self.min_area_px = min_area_px
        self.train_ratio = train_ratio
        self.train_val_seed = train_val_seed
        self.yolo_dataset_dir = resolve_path(yolo_dataset_dir, self.base_dir)
        self.copy_images = copy_images
        self.imgsz = imgsz
        self.epochs = epochs
        self.batch_size = batch_size
        self.device_id = device_id
        self.lr0 = lr0
        self.patience = patience

        self.verbose = verbose
        # Устройство в формате ultralytics: "cpu" либо индекс GPU строкой
        self.device = "cpu" if device_id < 0 else str(device_id)
        # Ленивые объекты: YOLO-модель, статистика последней конвертации
        # и папка артефактов ultralytics-запуска (results.csv для логов)
        self._yolo: Any = None
        self._yolo_stats: dict[str, Any] | None = None
        self._yolo_run_dir: Path | None = None

    @classmethod
    def from_config(cls, config: YoloSegConfig | dict, **overrides):
        """Конструирует ``YoloSegNet`` из ``YoloSegConfig`` (или dict).

        Явные параметры в ``overrides`` приоритетнее конфига:

            cfg = YoloSegConfig(model_name="yolo11s-seg.pt", epochs=50)
            net = YoloSegNet.from_config(cfg, train_img_dirs=["imgs"])
        """
        params = config.to_kwargs() if isinstance(config, YoloSegConfig) else dict(config)
        unknown = set(params) - set(_YOLO_CONFIG_FIELDS)
        if unknown:
            raise ValueError(
                f"Неизвестные поля конфига YOLO-seg: {sorted(unknown)}. "
                f"Допустимые поля: {sorted(_YOLO_CONFIG_FIELDS)}")
        params.update(overrides)
        return cls(**params)

    # ------------------------------------------------------------------ модель

    @property
    def yolo_model(self):
        """Ленивый объект ``ultralytics.YOLO`` (веса: ``model_path`` или ``model_name``)."""
        if self._yolo is None:
            YOLO = _require_ultralytics()
            if self.model_path is not None:
                source: str = str(self.model_path)
            else:
                source = self.model_name or DEFAULT_YOLO_MODEL
            self._yolo = YOLO(source)
        return self._yolo

    # ------------------------------------------------------------------ данные

    def _resolve_data_dirs(self) -> tuple[list[PathArg], list[PathArg], str | list[str]]:
        """(папки_изображений, папки_масок, суффикс) — из COCO или из папок.

        COCO рендерится лениво (в ``fit()``, а не в конструкторе): рендеринг
        300k+ аннотаций не должен происходить при простом создании объекта.
        """
        if self.coco_ann_file is not None:
            from lazyvision.ml.datasets.coco import MASK_SUFFIX, coco_to_mask_pairs

            _, stats = coco_to_mask_pairs(
                self.coco_ann_file,
                image_dir=self.coco_image_dir,
                output_dir=self.coco_masks_dir,
                categories=self.coco_categories,
            )
            # mask_dirs зеркалит image_dirs (тот же порядок) — пары
            # сопоставляются по индексу, как требует collect_pairs
            return ([Path(p) for p in stats["image_dirs"]],
                    [Path(p) for p in stats["mask_dirs"]],
                    MASK_SUFFIX)
        if not self.train_img_dirs or not self.train_mask_dirs:
            raise ValueError(
                "fit: данные не заданы — передайте train_img_dirs/train_mask_dirs "
                "или coco_ann_file")
        if len(self.train_img_dirs) != len(self.train_mask_dirs):
            raise ValueError(
                f"YOLO: число папок изображений ({len(self.train_img_dirs)}) и масок "
                f"({len(self.train_mask_dirs)}) должно совпадать "
                "(пары сопоставляются по индексу)")
        # comprehensions с контекстным типом list[PathArg] (list[Path]
        # инвариантен и не присваивается list[PathArg] напрямую)
        return ([Path(p) for p in self.train_img_dirs or []],
                [Path(p) for p in self.train_mask_dirs or []],
                self.mask_suffix)

    # ------------------------------------------------------------------ обучение

    def fit(
            self,
            save_model_path: PathArg = './outputs/models/best_model.pt',
            save_logs_path: PathArg | None = None,
            save_checkpoint_path: PathArg | None = None,
            auto_save_config: bool = True,
            auto_save_metadata: bool = True
    ):
        """Обучает YOLO-seg и сохраняет артефакты рядом с весами.

        Пайплайн: пары (или COCO) → YOLO-датасет (``masks_to_yolo_dataset``)
        → ``YOLO.train()`` → копия лучших весов в ``save_model_path``
        (+ ``last.pt`` в ``save_checkpoint_path``). Ряд с весами автоматически
        сохраняются ``run_config.json`` (входные параметры) и
        ``run_metadata.json`` (итог: метрики, длительность, версии).

        Args:
            save_model_path: куда скопировать лучшие веса (``best.pt``).
            save_logs_path: JSON с итоговыми метриками ultralytics
                (последняя строка ``results.csv``) и статистикой датасета.
            save_checkpoint_path: куда скопировать ``last.pt`` (resume).
            auto_save_config: писать ``run_config.json`` рядом с весами.
            auto_save_metadata: писать ``run_metadata.json`` рядом с весами.
        """
        _require_ultralytics()  # понятная ошибка до дорогой конвертации данных
        resolved_model_path = self._resolve(save_model_path)
        if resolved_model_path is None:
            raise ValueError("fit: save_model_path не задан")
        resolved_logs_path = self._resolve(save_logs_path)
        resolved_checkpoint_path = self._resolve(save_checkpoint_path)
        os.makedirs(os.path.dirname(resolved_model_path) or '.', exist_ok=True)

        img_dirs, mask_dirs, mask_suffix = self._resolve_data_dirs()
        from lazyvision.ml.datasets.yolo import masks_to_yolo_dataset

        # Абсолютный путь: data.yaml с относительным `path:` ultralytics
        # достроит от своего runs_dir, а не от CWD
        dataset_dir = Path(
            self.yolo_dataset_dir or resolved_model_path.parent / "yolo_dataset"
        ).resolve()
        stats = masks_to_yolo_dataset(
            img_dirs,
            mask_dirs,
            dataset_dir,
            mask_suffix=mask_suffix,
            class_names=self.class_names,
            min_area_px=self.min_area_px,
            train_ratio=self.train_ratio,
            seed=self.train_val_seed,
            copy_images=self.copy_images,
        )
        self._yolo_stats = stats

        # Артефакты ultralytics (weights, results.csv) — в подпапке рядом с весами:
        # детерминированный путь best.pt и прозрачная локация для отладки.
        # Абсолютный путь: относительный project ultralytics резолвит от своего
        # runs_dir (~/.config/Ultralytics/settings.json), а не от CWD
        project_dir = (resolved_model_path.parent / _RUNS_SUBDIR).resolve()
        self._yolo_run_dir = project_dir / "train"
        _t0 = time.monotonic()
        self.yolo_model.train(
            data=stats["data_yaml"],
            epochs=self.epochs,
            imgsz=self.imgsz,
            batch=self.batch_size,
            device=self.device,
            lr0=self.lr0,
            patience=self.patience,
            seed=self.train_val_seed,
            project=str(project_dir),
            name="train",
            verbose=self.verbose,
        )
        duration_sec = time.monotonic() - _t0

        best_pt = project_dir / "train" / "weights" / "best.pt"
        last_pt = project_dir / "train" / "weights" / "last.pt"
        if not best_pt.is_file():
            raise RuntimeError(
                f"YOLO: обучение не дало весов {best_pt} — проверьте логи ultralytics")
        shutil.copy2(best_pt, resolved_model_path)
        self.model_path = resolved_model_path

        if resolved_checkpoint_path is not None:
            if last_pt.is_file():
                os.makedirs(os.path.dirname(resolved_checkpoint_path) or '.', exist_ok=True)
                shutil.copy2(last_pt, resolved_checkpoint_path)
            elif self.verbose:
                logger.warning(f"YOLO: чекпоинт {last_pt} не найден — не сохранён")

        if resolved_logs_path is not None:
            self._save_training_logs(resolved_logs_path, stats)

        # Автосохранение конфига запуска рядом с весами (воспроизводимость):
        # позже lv.predict("<dir>/best.pt") восстановит запуск сам
        if auto_save_config:
            try:
                config_path = os.path.join(os.path.dirname(resolved_model_path) or '.',
                                           'run_config.json')
                # путь уже нормализован относительно base_dir —
                # пишем напрямую, без повторного resolve (иначе двойная вложенность)
                self.config.save(config_path)
            except Exception as e:
                if self.verbose:
                    logger.warning(f"Не удалось сохранить конфиг запуска: {e}")

        # Автосохранение метаданных обучения рядом с весами (аудит запуска)
        if auto_save_metadata:
            try:
                from lazyvision.run_meta import METADATA_FILENAME, save_run_metadata
                meta_path = os.path.join(os.path.dirname(resolved_model_path) or '.',
                                         METADATA_FILENAME)
                save_run_metadata(
                    self, meta_path, duration_sec=duration_sec,
                    extra={
                        "dataset": {"train": stats["train_images"],
                                    "val": stats["val_images"]},
                        "imgsz": self.imgsz,
                        "instances": stats["instances"],
                        "yolo_dataset_dir": stats["dataset_dir"],
                    })
            except Exception as e:
                if self.verbose:
                    logger.warning(f"Не удалось сохранить метаданные обучения: {e}")

    def _save_training_logs(self, path: Path, stats: dict[str, Any]) -> None:
        """Пишет итоговые метрики ultralytics (последняя строка results.csv).

        Формат «logs.json» здесь проще, чем у Engine: ultralytics ведёт
        собственную историю эпох в ``results.csv`` (копируется в папку
        артефактов ``yolo_runs/train/``) — извлекаем финальную строку.
        """
        final_metrics: dict[str, Any] = {}
        results_csv = self._yolo_run_dir / "results.csv" if self._yolo_run_dir else None
        if results_csv is not None and results_csv.is_file():
            with open(results_csv, encoding="utf-8") as f:
                rows = list(csv.reader(f))
            if len(rows) > 1:
                header = [h.strip() for h in rows[0]]
                for key, val in zip(header, rows[-1], strict=False):
                    try:
                        final_metrics[key] = float(val)
                    except ValueError:
                        final_metrics[key] = val.strip()
        payload = {
            "final_metrics": final_metrics,
            "dataset": {k: stats[k] for k in ("images", "instances",
                                              "train_images", "val_images")},
        }
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)
        if self.verbose:
            logger.info(f"YOLO: логи обучения → {path}")

    # ------------------------------------------------------------------ инференс

    def predict_folder(
            self,
            input_dir: PathArg,
            output_dir: PathArg = './outputs/predictions/',
            conf: float = 0.25,
            mask_suffix: str = '_mask',
            save_images: bool = False,
            imgsz: int | None = None,
    ):
        """Пакетный инференс папки: ``YOLO.predict()`` → бинарные маски PNG.

        Для каждого изображения сохраняется маска ``<stem><mask_suffix>.png``
        (0/255) — объединение масок всех найденных инстансов кадра в
        оригинальном разрешении. При ``save_images=True`` ultralytics
        дополнительно кладёт визуализации в ``<output_dir>/viz/predict/``.

        Returns:
            Статистика: ``images``, ``saved_masks``, ``empty_masks``
            (кадры без инстансов), ``output_dir``.
        """
        resolved_in = self._resolve(input_dir)
        resolved_out = self._resolve(output_dir)
        if resolved_in is None or resolved_out is None:
            raise ValueError("predict_folder: input_dir/output_dir не заданы")
        if not resolved_in.is_dir():
            raise FileNotFoundError(f"YOLO: папка не найдена: {resolved_in}")
        os.makedirs(resolved_out, exist_ok=True)

        predict_kwargs: dict[str, Any] = {
            "source": str(resolved_in),
            "conf": conf,
            "imgsz": imgsz or self.imgsz,
            "verbose": self.verbose,
        }
        if save_images:
            # Абсолютный путь: относительный project ultralytics резолвит
            # от своего runs_dir, а не от CWD (та же причина, что в fit())
            predict_kwargs.update({"save": True,
                                   "project": str((resolved_out / "viz").resolve()),
                                   "name": "predict"})
        results = self.yolo_model.predict(stream=True, **predict_kwargs)

        total = 0
        saved = 0
        empty = 0
        for result in results:
            total += 1
            mask = self._result_to_mask(result)
            if not getattr(result.masks, "xy", None):
                empty += 1
            out_path = resolved_out / f"{Path(result.path).stem}{mask_suffix}.png"
            if cv2.imwrite(str(out_path), mask):
                saved += 1
            elif self.verbose:
                logger.warning(f"YOLO: не удалось записать маску {out_path}")

        stats = {"images": total, "saved_masks": saved,
                 "empty_masks": empty, "output_dir": str(resolved_out)}
        logger.info(f"YOLO: предсказано {saved} масок из {total} изображений "
                    f"→ {resolved_out} (без инстансов: {empty})")
        return stats

    @staticmethod
    def _result_to_mask(result) -> np.ndarray:
        """Результат ultralytics → бинарная маска (0/255) оригинального размера.

        Полигоны инстансов (``result.masks.xy`` — координаты в пиксельном
        масштабе оригинала) закрашиваются в общий canvas — объединение
        инстансов кадра в одну бинарную маску (контракт задачи lazyvision).
        """
        canvas = np.zeros(result.orig_img.shape[:2], dtype=np.uint8)
        for xy in getattr(result.masks, "xy", None) or []:
            pts = np.round(np.asarray(xy, dtype=np.float64)).astype(np.int32)
            cv2.fillPoly(canvas, [pts], 255)
        return canvas

    # ------------------------------------------------------------------ экспорт

    def export_to_onnx(self,
                       onnx_path: PathArg | None = None,
                       imgsz: int | None = None,
                       opset_version: int | None = None,
                       dynamic: bool | None = None,
                       simplify: bool | None = None,
                       opset: int | None = None) -> Path:
        """Экспорт YOLO-модели в ONNX (делегировано ultralytics; датасет не нужен).

        Экспортируется модель из ``self.yolo_model`` — после ``fit()`` это
        обученные веса ``best.pt``; иначе ``model_path``/``model_name``.
        ultralytics кладёт ``<stem>.onnx`` рядом с весами; при заданном
        ``onnx_path`` файл переносится туда.

        Args:
            onnx_path: куда сохранить .onnx (по умолчанию — рядом с весами).
            imgsz: размер входа ONNX (по умолчанию — ``self.imgsz``).
            opset_version: версия ONNX opset (``None`` — решение ultralytics).
                Единое имя с ``SegmentationNet.export_to_onnx``.
            dynamic: динамические оси (размер батча/кадра); ``None`` — False.
            simplify: упрощение графа через onnxslim; ``None`` — решение
                ultralytics.
            opset: устаревшее имя ``opset_version`` (сохранено для
                совместимости вызовов).

        Returns:
            Путь к экспортированному файлу.
        """
        _require_ultralytics()
        if opset is not None:
            if opset_version is not None and opset != opset_version:
                raise ValueError(
                    f"Указаны opset={opset} и opset_version={opset_version} — "
                    "оставьте один параметр (opset — устаревшее имя opset_version)")
            logger.warning("export_to_onnx: параметр 'opset' устарел, "
                           "используйте 'opset_version' (единое имя с SegmentationNet)")
            opset_version = opset
        export_kwargs: dict[str, Any] = {
            "format": "onnx",
            "imgsz": imgsz or self.imgsz,
            "verbose": self.verbose,
        }
        # ultralytics' export() принимает 'opset' — имя параметра библиотеки
        # унифицировано с SegmentationNet (opset_version)
        for key, val in (("opset", opset_version), ("dynamic", dynamic), ("simplify", simplify)):
            if val is not None:
                export_kwargs[key] = val
        exported = self.yolo_model.export(**export_kwargs)

        src = Path(str(exported))
        if onnx_path is None:
            return src
        dst = self._resolve(onnx_path)
        if dst is None:
            raise ValueError("export_to_onnx: onnx_path не задан")
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(src), str(dst))
        if self.verbose:
            logger.info(f"YOLO: ONNX-экспорт → {dst}")
        return dst

    # ------------------------------------------------------------------ конфиг

    def _config_params(self) -> dict:
        """Сериализуемые параметры запуска (единый контракт FastModel)."""
        return {name: getattr(self, name)
                for name in _YOLO_CONFIG_FIELDS if hasattr(self, name)}
