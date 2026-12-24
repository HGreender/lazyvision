# Примеры

Запускаемые Jupyter-ноутбуки, демонстрирующие возможности `lazyvision`.
Все примеры выполняются на синтетических данных и готовы к запуску
сразу после установки библиотеки. Кроме ноутбуков, всё доступно из терминала
через CLI `lazyvision` (`train` / `predict` / `list` / `info` — см. 00_quickstart).

## Установка

```bash
pip install -e .              # из корня репозитория
# или с extras нужных задач:
pip install -e ".[seg,classify,yolo]"
```

Запустите Jupyter и откройте ноутбук:

```bash
jupyter lab      # или: jupyter notebook
```

> В примерах используется `device_id=-1` — «дефолтная видеокарта, если есть,
> иначе CPU». Для конкретной GPU укажите `device_id=0`.
>
> При выполнении ноутбуков создаются папки `demo_data/` (синтетические данные)
> и `demo_outputs/` (результаты) — их можно удалять.

## Ноутбуки

| #  | Ноутбук | О чём |
|----|---------|-------|
| 00 | [00_quickstart.ipynb](00_quickstart.ipynb) | Быстрый старт: реестры, `available()`/`info()`, минимальный цикл «папки → результат», магический `predict()`, CLI `lazyvision` |
| 01 | [01_segmentation.ipynb](01_segmentation.ipynb) | Полный цикл сегментации: обучение, логи, инференс (одиночное/image/папка), визуализация контуров активаций, обучение и инференс с тайлингом, чекпоинты, COCO: обучение по JSON-аннотациям, смешивание датасетов |
| 02 | [02_classification.ipynb](02_classification.ipynb) | Классификация: данные ImageFolder, обучение, `predict_image` / `predict_folder` → CSV |
| 03 | [03_reproducibility.ipynb](03_reproducibility.ipynb) | Воспроизводимость: `TrainConfig`, `save_config`, `from_config`, `fit(auto_save_config=True)` |
| 04 | [04_extending.ipynb](04_extending.ipynb) | Расширение: свои модели/лоссы/задачи через `@lv.register_*`, декларативная `factory=`-регистрация, `ModelContext`, плагины (entry points) |
| 05 | [05_yolo_segmentation.ipynb](05_yolo_segmentation.ipynb) | YOLO-seg (ultralytics): маски → YOLO-датасет, обучение, «магия весов»-предикт, артефакты запуска, кривые из логов, мультикласс, COCO |
| 06 | [06_onnx_export.ipynb](06_onnx_export.ipynb) | Экспорт в ONNX: чужой state_dict с известной архитектурой (ручной `torch.onnx.export`), диагностика несовпадения параметров, `lv.register_model` → `lv.load` → `export_to_onnx`, экспорт обученной модели и из `run_config.json`, YOLO через ultralytics, валидация `onnx.checker` |
| 07 | [07_coarse_prior.ipynb](07_coarse_prior.ipynb) | Грубый приор-канал (вариант 2): пара моделей «глобальная (1ch) + тайловая (2ch)», деградация GT-приора как мостик train→inference, `coarse_prior`/`coarse_size`/`global_model_path`, «магия весов» для пары |
| 08 | [08_fat_checkpoint.ipynb](08_fat_checkpoint.ipynb) | Жирный чекпоинт: веса + задача + конфиг + метаданные в одном `best.pth`, `peek_checkpoint`, инференс из одного файла (`lv.predict` без `run_config.json`), обратная совместимость (голый state_dict/resume/обёртки), флаги режимов артефактов `fit()` |

## Legacy-ноутбуки

- `SegmentationNet_fit_inference.ipynb`, `checkpoint_using.ipynb` — примеры с прямым
  API `SegmentationNet(...)` (работают, но рекомендуется фасад `lv.train()`).
  Содержат пути-заглушки (`BASE_DIR = r'path_to_directory/'`) — перед запуском
  замените их на реальные папки с данными.
- `process_json_to_mask.ipynb` — обработка JSON-масок.