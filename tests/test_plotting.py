"""Тесты plot_logs: чтение results.csv, выбор колонок, отрисовка в файл.

Датасет и веса не нужны — только CSV ultralytics (заголовок/значения с
дополняющими пробелами, как в реальном results.csv).
"""
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pytest

import lazyvision as lv

HEADER = (" epoch,time, train/box_loss, train/seg_loss,"
          " metrics/precision(B), metrics/recall(B),"
          " metrics/mAP50(B), metrics/mAP50-95(B),"
          " metrics/mAP50(M), metrics/mAP50-95(M),"
          " val/box_loss, val/seg_loss\n")


def _write_results_csv(path, n_epochs: int = 3):
    """results.csv в формате ultralytics: 12 числовых колонок, пробелы в заголовке."""
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [HEADER]
    for e in range(1, n_epochs + 1):
        vals = [e, e * 0.5] + [0.5 / e] * 10  # epoch, time + 10 метрик/лоссов
        lines.append(" " + ", ".join(f"{v:.5f}" for v in vals) + "\n")
    path.write_text("".join(lines), encoding="utf-8")


@pytest.fixture
def run_dir(tmp_path):
    """Папка YOLO-run с yolo_runs/train/results.csv (поиск рекурсивный)."""
    d = tmp_path / "runs" / "yolo"
    _write_results_csv(d / "yolo_runs" / "train" / "results.csv")
    return d


def test_plot_logs_default_groups(run_dir, tmp_path):
    """metrics=None → подграфик на группу (train/val/metrics); файл сохранён."""
    out = tmp_path / "sub" / "dir" / "curves.png"  # родительская папка создаётся
    fig = lv.plot_logs(run_dir, save_path=str(out))
    assert out.is_file() and out.stat().st_size > 0
    assert [ax.get_title() for ax in fig.axes] == ["Train losses", "Val losses", "Metrics"]
    # 2 лосса в train, 2 в val, 6 метрик (precision/recall/mAP50/95 × B/M)
    assert [len(ax.lines) for ax in fig.axes] == [2, 2, 6]
    plt.close(fig)


def test_plot_logs_metrics_prefix(run_dir, tmp_path):
    """Префикс 'metrics/mAP50' → mAP50 + mAP50-95 box и mask (4 колонки)."""
    fig = lv.plot_logs(run_dir, metrics=["metrics/mAP50"],
                       save_path=str(tmp_path / "map.png"))
    assert len(fig.axes) == 1
    labels = [line.get_label() for line in fig.axes[0].lines]
    assert labels == ["metrics/mAP50(B)", "metrics/mAP50-95(B)",
                      "metrics/mAP50(M)", "metrics/mAP50-95(M)"]
    plt.close(fig)


def test_plot_logs_exact_column_and_unknown(run_dir, tmp_path):
    """Точное имя колонки — одна линия; несуществующая — янная ошибка."""
    fig = lv.plot_logs(run_dir, metrics=["train/seg_loss"],
                       save_path=str(tmp_path / "one.png"))
    assert len(fig.axes[0].lines) == 1
    assert fig.axes[0].lines[0].get_label() == "train/seg_loss"
    plt.close(fig)
    with pytest.raises(ValueError, match="не найдена"):
        lv.plot_logs(run_dir, metrics=["nope"])


def test_plot_logs_direct_file(run_dir, tmp_path):
    """Точный путь к results.csv (минуя рекурсивный поиск)."""
    csv_path = run_dir / "yolo_runs" / "train" / "results.csv"
    fig = lv.plot_logs(csv_path, save_path=str(tmp_path / "direct.png"))
    assert (tmp_path / "direct.png").is_file()
    plt.close(fig)


def test_plot_logs_missing_and_multiple(tmp_path):
    """Нет results.csv → FileNotFoundError; несколько → ValueError со списком."""
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(FileNotFoundError):
        lv.plot_logs(empty)

    _write_results_csv(tmp_path / "b1" / "results.csv")
    _write_results_csv(tmp_path / "b2" / "results.csv")
    with pytest.raises(ValueError, match="несколько"):
        lv.plot_logs(tmp_path)


def test_plot_logs_no_data_rows(tmp_path):
    """CSV без строк данных — ясная ошибка."""
    csv_path = tmp_path / "results.csv"
    csv_path.write_text(HEADER, encoding="utf-8")
    with pytest.raises(ValueError, match="нет строк"):
        lv.plot_logs(csv_path)
