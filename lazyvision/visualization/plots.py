import csv
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from loguru import logger
from matplotlib.figure import Figure

from lazyvision.logging import EpochsLogger
from lazyvision.models import EpochsData
from lazyvision.paths import PathArg

__all__ = ["plot_epochs_data", "plot_logs"]

#: Группы колонок results.csv для автоматической отрисовки (префикс → заголовок)
_LOG_GROUPS = (
    ("train/", "Train losses"),
    ("val/", "Val losses"),
    ("metrics/", "Metrics"),
)


def _find_results_csv(source: PathArg) -> Path:
    """Путь к ``results.csv``: сам файл, прямая вкладка или единственное совпадение рекурсивно."""
    p = Path(os.fspath(source))
    if p.is_file():
        return p
    if p.is_dir():
        direct = p / "results.csv"
        if direct.is_file():
            return direct
        found = sorted(p.rglob("results.csv"))
        if len(found) == 1:
            return found[0]
        if len(found) > 1:
            raise ValueError(
                f"В {p} найдено несколько results.csv: {[str(f) for f in found]} — "
                f"укажите точный путь к файлу")
        raise FileNotFoundError(f"В {p} не найден results.csv (папка YOLO-run?)")
    raise FileNotFoundError(f"Путь не существует: {p}")


def _read_results_csv(path: Path) -> tuple[list[str], list[dict[str, float | str]]]:
    """``results.csv`` → (колонки, строки); ultralytics дополняет заголовки пробелами."""
    with open(path, encoding="utf-8") as f:
        rows = list(csv.reader(f))
    if len(rows) < 2:
        raise ValueError(f"{path}: в файле нет строк данных")
    columns = [c.strip() for c in rows[0]]
    data: list[dict[str, float | str]] = []
    for raw in rows[1:]:
        row: dict[str, float | str] = {}
        for col, val in zip(columns, (v.strip() for v in raw), strict=False):
            try:
                row[col] = float(val)
            except ValueError:
                row[col] = val
        data.append(row)
    return columns, data


def _select_log_columns(columns: list[str],
                        metrics: list[str] | None) -> list[tuple[str, list[str]]]:
    """(заголовок подграфика, колонки) для отрисовки.

    ``metrics=None`` — все колонки ``train/``/``val/``/``metrics/``, сгруппированные
    по префиксу; иначе — явный выбор: точное имя или префикс
    (``"metrics/mAP50"`` → все mAP50/mAP50-95 box- и mask-ветки).
    """
    if metrics is not None:
        selected: list[str] = []
        for name in metrics:
            matched = [c for c in columns if c == name or c.startswith(name)]
            if not matched:
                raise ValueError(
                    f"Колонка '{name}' не найдена в results.csv. "
                    f"Доступные: {columns}")
            selected.extend(c for c in matched if c not in selected)
        return [("Metrics", selected)]
    return [(title, [c for c in columns if c.startswith(prefix)])
            for prefix, title in _LOG_GROUPS
            if any(c.startswith(prefix) for c in columns)]


def plot_logs(source: PathArg,
              metrics: list[str] | None = None,
              save_path: PathArg | None = None) -> Figure:
    """Кривые обучения из ``results.csv`` (ultralytics/YOLO) — без загрузки датасета.

    Читает только CSV, сохранённый обучением (все метрики по эпохам: лоссы,
    precision/recall, mAP50/mAP50-95 box и mask) — датасет и веса не нужны.

    Args:
        source: путь к ``results.csv`` или папка, его содержащая (папка
            YOLO-run; ищется рекурсивно — используется единственное совпадение).
        metrics: колонки для отрисовки: точные имена (``"metrics/mAP50(M)"``)
            или префиксы (``"metrics/mAP50"`` → все mAP50/mAP50-95). ``None`` —
            все колонки ``train/``, ``val/``, ``metrics/`` группами по подграфикам.
        save_path: сохранить в файл (``.png``/``.svg``/...) вместо ``plt.show()``.

    Returns:
        :class:`matplotlib.figure.Figure` — для дальнейшей кастомизации.

    Пример::

        lv.plot_logs("runs/yolo")  # все кривые из yolo_runs/train/results.csv
        lv.plot_logs("runs/yolo", metrics=["metrics/mAP50(M)"], save_path="mAP.png")
    """
    csv_path = _find_results_csv(source)
    columns, data = _read_results_csv(csv_path)
    groups = _select_log_columns(columns, metrics)
    if not any(cols for _, cols in groups):
        raise ValueError(f"{csv_path}: нечего отрисовывать. Доступные колонки: {columns}")

    x = ([row["epoch"] for row in data] if "epoch" in columns
         else list(range(1, len(data) + 1)))

    fig, axes = plt.subplots(len(groups), figsize=(10.0, 3.2 * len(groups)),
                             squeeze=False, sharex=True)
    for ax, (title, cols) in zip(axes.ravel(), groups, strict=True):
        plotted = 0
        for col in cols:
            values = [row.get(col) for row in data]
            if not all(isinstance(v, float) for v in values):
                logger.warning(f"plot_logs: колонка '{col}' с нечисловыми значениями — пропуск")
                continue
            ax.plot(x, values, label=col, linewidth=1.5)
            plotted += 1
        ax.set_title(title, fontsize=11)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8, loc="best")
    axes[-1, 0].set_xlabel("Epoch")
    fig.tight_layout()

    if save_path is not None:
        out = Path(os.fspath(save_path))
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=150, bbox_inches="tight")
        logger.info(f"plot_logs: кривые сохранены → {out} (из {csv_path})")
    else:
        plt.show()
    return fig


def plot_epochs_data(
        epoch_data: EpochsData | None = None,
        logs_path='./logs/training_logs.json',
        show_metrics: bool = True,
        metric_names: list[str] | None = None
):
    """
    Визуализация графиков обучения на одном изображении с двумя осями Y.

    Args:
        epoch_data: Объект с данными логов. Если None, загружается из файла.
        logs_path: Путь к JSON файлу с логами.
        show_metrics: Если True, добавляет метрики на график (правая ось Y).
        metric_names: Список конкретных имен метрик для отображения.
                      Если None, отображаются все найденные метрики.
    """
    epoch_logger = EpochsLogger()
    if epoch_logger.load_logs_json(logs_path):
        epoch_data = epoch_logger.epoch_logs
    elif epoch_data is None:
        logger.warning("Не удалось загрузить логи для визуализации")
        return


    epochs = epoch_data.epochs
    train_losses = epoch_data.train_losses
    val_losses = epoch_data.val_losses
    metrics_list = epoch_data.metrics

    if not epochs:
        logger.warning("Нет данных для построения графика")
        return

    # 2. Настройка фигуры и первой оси (Loss)
    fig, ax1 = plt.subplots(figsize=(12, 7))

    # Графики потерь (Левая ось)
    line_train, = ax1.plot(epochs, train_losses, 'b-', label='Train Loss', linewidth=2)
    line_val, = ax1.plot(epochs, val_losses, 'r--', label='Validation Loss', linewidth=2)

    ax1.set_xlabel('Epoch', fontsize=12)
    ax1.set_ylabel('Loss', color='black', fontsize=12)
    ax1.tick_params(axis='y', labelcolor='black')
    ax1.grid(True, alpha=0.3)

    # 3. Добавление метрик (Правая ось), если нужно
    if show_metrics and metrics_list:
        ax2 = ax1.twinx()  # Создаем вторую ось, разделяющую ту же X

        # Определяем какие метрики рисовать
        available_metric_names = list(metrics_list[0].keys()) if metrics_list else []

        if specific_names := metric_names:
            names_to_plot = []
            for name in specific_names:
                # Ищем соответствие в доступных ключах (которые уже в нижнем регистре из-за load_logs_json)
                if name.lower() in available_metric_names:
                    names_to_plot.append(name)  # Оставляем оригинальное имя для легенды
        else:
            names_to_plot = available_metric_names  # Тут уже ключи из словаря (в нижнем регистре)

        if names_to_plot:
            colors = plt.cm.tab10(np.linspace(0, 1, len(names_to_plot)))

            for i, metric_name in enumerate(names_to_plot):
                search_key = metric_name.lower()
                metric_values = [epoch_metrics.get(search_key, np.nan) for epoch_metrics in metrics_list]
                ax2.plot(epochs, metric_values, marker='o', linestyle='-',
                         color=colors[i], label=metric_name, linewidth=2, markersize=4)

            ax2.set_ylabel('Metrics', color='black', fontsize=12)
            ax2.tick_params(axis='y', labelcolor='black')

    # 4. Объединение легенд с обеих осей
    lines_1, labels_1 = ax1.get_legend_handles_labels()
    if show_metrics and metrics_list and names_to_plot:
        lines_2, labels_2 = ax2.get_legend_handles_labels()
        ax1.legend(lines_1 + lines_2, labels_1 + labels_2, loc='best', fontsize=10)
    else:
        ax1.legend(loc='best', fontsize=10)

    plt.title('Training History: Losses & Metrics', fontsize=14)
    plt.tight_layout()
    plt.show()

    # 5. Вывод статистики в консоль
    best_idx = np.argmin(val_losses)
    logger.info("--- Best Loss ---")
    logger.info(f"Best Epoch: {epochs[best_idx]}")
    logger.info(f"Min Val Loss: {val_losses[best_idx]:.4f}")

    if show_metrics and metrics_list and names_to_plot:
        logger.info("\n--- Best Metrics ---")
        for metric_name in names_to_plot:
            metric_values = [epoch_metrics.get(metric_name, np.nan) for epoch_metrics in metrics_list]
            valid_values = [v for v in metric_values if not np.isnan(v)]
            if valid_values:
                best_val = max(valid_values)
                best_epoch_idx = metric_values.index(best_val)
                logger.info(f"Max {metric_name}: {best_val:.4f} at Epoch {epochs[best_epoch_idx]}")
