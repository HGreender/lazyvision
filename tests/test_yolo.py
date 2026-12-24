"""Тесты YOLO-seg: конвертер маски→YOLO датасет, обёртка YoloSegNet, TaskSpec.

Конвертер тестируется без ultralytics (чистый cv2/numpy); ``YoloSegNet`` —
через stub-модуль ultralytics (инъекция в ``sys.modules``): fit/predict
проверяют контракт lazyvision (веса + run_config/run_metadata рядом),
не запуская настоящее обучение. Тест «fit без ultralytics» пропускается,
если реальный ultralytics установлен в окружение.
"""
import importlib.util
import inspect
import json
import sys
import types
from dataclasses import fields
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

import lazyvision as lv
from lazyvision.config import TrainConfig
from lazyvision.ml.datasets.yolo import masks_to_yolo_dataset
from lazyvision.tasks.yolo_seg.config import (
    _YOLO_CONFIG_FIELDS,
    DEFAULT_YOLO_MODEL,
    YoloSegConfig,
    yolo_seg_defaults,
)
from lazyvision.tasks.yolo_seg.net import YoloSegNet

SIZE = 32

ULTRALYTICS_INSTALLED = importlib.util.find_spec("ultralytics") is not None


# ---------------------------------------------------------------------- helpers

def _write_img(path: Path, seed: int = 0) -> None:
    rng = np.random.default_rng(seed)
    img = rng.integers(0, 255, (SIZE, SIZE, 3), dtype=np.uint8)
    cv2.imwrite(str(path), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))


def _write_mask(path: Path, rects: list[tuple[int, int, int, int]]) -> None:
    """Бинарная маска 0/255: список прямоугольников (x0, y0, x1, y1)."""
    mask = np.zeros((SIZE, SIZE), dtype=np.uint8)
    for x0, y0, x1, y1 in rects:
        mask[y0:y1, x0:x1] = 255
    cv2.imwrite(str(path), mask)


def _read_labels(ds_dir: Path) -> dict[str, list[str]]:
    """{ключ: [строки label]}; ключ — путь от labels/<split>/ без расширения.

    Рекурсивно: у вложенных изображений ключ вида ``vol1/024``.
    """
    out: dict[str, list[str]] = {}
    for split in ("train", "val"):
        d = ds_dir / "labels" / split
        if d.is_dir():
            for f in d.rglob("*.txt"):
                key = f.relative_to(d).with_suffix("").as_posix()
                out[key] = f.read_text(encoding="utf-8").splitlines()
    return out


@pytest.fixture
def yolo_pairs(tmp_path):
    """4 пары: 1 инстанс, 2 инстанса, 1 крупный инстанс, пустая маска (негатив)."""
    root = tmp_path / "data"
    (root / "images").mkdir(parents=True)
    (root / "masks").mkdir(parents=True)
    rects_per_img = [[(8, 8, 24, 24)],
                     [(4, 4, 12, 12), (20, 20, 28, 28)],
                     [(2, 2, 30, 30)],
                     []]  # пустая маска — негативный сэмпл
    for i, rects in enumerate(rects_per_img):
        _write_img(root / "images" / f"img_{i}.png", seed=i)
        _write_mask(root / "masks" / f"img_{i}_mask.png", rects)
    return root


# ---------------------------------------------------------------------- конвертер

def test_converter_basic(yolo_pairs, tmp_path):
    """Счётчики, формат строк (класс + нормированный полигон), негативы."""
    ds = tmp_path / "ds"
    stats = masks_to_yolo_dataset([yolo_pairs / "images"], [yolo_pairs / "masks"], ds)
    assert stats["images"] == 4
    assert stats["instances"] == 4  # 1 + 2 + 1 + 0 (пустая маска)

    labels = _read_labels(ds)
    assert set(labels) == {"img_0", "img_1", "img_2", "img_3"}
    assert labels["img_3"] == []  # негативный сэмпл: пустой label-файл
    for lines in labels.values():
        for line in lines:
            parts = line.split()
            assert parts[0] == "0"
            coords = [float(p) for p in parts[1:]]
            assert len(coords) % 2 == 0 and len(coords) >= 6
            assert all(0.0 <= c <= 1.0 for c in coords)

    # полигон img_0: прямоугольник [8:24, 8:24] → нормированные ~0.25..0.72
    coords = [float(p) for p in labels["img_0"][0].split()[1:]]
    xs, ys = coords[0::2], coords[1::2]
    assert abs(min(xs) - 8 / SIZE) < 0.05 and abs(max(xs) - 23 / SIZE) < 0.05
    assert abs(min(ys) - 8 / SIZE) < 0.05 and abs(max(ys) - 23 / SIZE) < 0.05


def test_converter_data_yaml(yolo_pairs, tmp_path):
    """data.yaml: пути train/val + имена классов (по умолчанию — имя папки масок)."""
    ds = tmp_path / "ds"
    stats = masks_to_yolo_dataset([yolo_pairs / "images"], [yolo_pairs / "masks"], ds)
    text = (ds / "data.yaml").read_text(encoding="utf-8")
    assert f"path: {ds}" in text
    assert "train: images/train" in text
    assert "val: images/val" in text
    assert "0: masks" in text  # имя папки масок
    assert stats["data_yaml"] == str(ds / "data.yaml")
    assert stats["classes"] == {0: "masks"}


def test_converter_split(yolo_pairs, tmp_path):
    """Сплит train/val по train_ratio; изображения скопированы в датасет."""
    ds = tmp_path / "ds"
    stats = masks_to_yolo_dataset([yolo_pairs / "images"], [yolo_pairs / "masks"], ds,
                                  train_ratio=0.5)
    assert stats["train_images"] == 2 and stats["val_images"] == 2
    for split in ("train", "val"):
        imgs = list((ds / "images" / split).glob("*.png"))
        labels = list((ds / "labels" / split).glob("*.txt"))
        assert len(imgs) == len(labels) == 2
        assert all(cv2.imread(str(p)) is not None for p in imgs)


def test_converter_min_area_filter(tmp_path):
    """Мелкие контуры отбрасываются; без инстансов вообще — явная ошибка."""
    root = tmp_path / "d"
    (root / "images").mkdir(parents=True)
    (root / "masks").mkdir(parents=True)
    _write_img(root / "images" / "im.png")
    _write_mask(root / "masks" / "im_mask.png", [(4, 4, 8, 8)])  # площадь ~9 px

    ds_ok = tmp_path / "ds_ok"
    stats = masks_to_yolo_dataset([root / "images"], [root / "masks"], ds_ok,
                                  min_area_px=4)
    assert stats["instances"] == 1

    with pytest.raises(ValueError, match="min_area_px"):
        masks_to_yolo_dataset([root / "images"], [root / "masks"], tmp_path / "ds_bad",
                              min_area_px=16)


def test_converter_multi_class(yolo_pairs, tmp_path):
    """Несколько пар (img, mask) = несколько классов; class_names → data.yaml."""
    ds = tmp_path / "ds"
    stats = masks_to_yolo_dataset(
        [yolo_pairs / "images", yolo_pairs / "images"],
        [yolo_pairs / "masks", yolo_pairs / "masks"],
        ds,
        class_names=["bubbles", "panels"],
    )
    assert stats["instances"] == 8  # каждая маска дала инстансы двум классам
    assert stats["classes"] == {0: "bubbles", 1: "panels"}
    labels = _read_labels(ds)
    classes = {line.split()[0] for lines in labels.values() for line in lines}
    assert classes == {"0", "1"}
    text = (ds / "data.yaml").read_text(encoding="utf-8")
    assert "0: bubbles" in text and "1: panels" in text


def test_converter_nested_images_no_collision(tmp_path):
    """Одинаковые stem'ы в разных папках не перезаписывают друг друга."""
    root = tmp_path / "d"
    vol1, vol2 = root / "Raw" / "vol1", root / "Raw" / "vol2"
    m1, m2 = root / "M" / "vol1", root / "M" / "vol2"
    for d in (vol1, vol2, m1, m2):
        d.mkdir(parents=True)
    _write_img(vol1 / "024.png", 0)
    _write_mask(m1 / "024_mask.png", [(8, 8, 24, 24)])
    _write_img(vol2 / "024.png", 1)
    _write_mask(m2 / "024_mask.png", [(4, 4, 16, 16)])

    ds = tmp_path / "ds"
    stats = masks_to_yolo_dataset([vol1, vol2], [m1, m2], ds)
    assert stats["images"] == 2 and stats["instances"] == 2
    # подпапки зеркалятся относительно общего корня (Raw/)
    labels = _read_labels(ds)
    assert set(labels) == {"vol1/024", "vol2/024"}
    # класс = индекс пары: vol1 → 0, vol2 → 1
    assert labels["vol1/024"][0].split()[0] == "0"
    assert labels["vol2/024"][0].split()[0] == "1"
    for split in ("train", "val"):
        rels = {p.relative_to(ds / "images" / split).as_posix()
                for p in (ds / "images" / split).rglob("*.png")}
        assert rels <= {"vol1/024.png", "vol2/024.png"}


def test_converter_missing_mask_counter(tmp_path):
    """Изображения без маски пропускаются со счётчиком."""
    root = tmp_path / "d"
    (root / "images").mkdir(parents=True)
    (root / "masks").mkdir(parents=True)
    _write_img(root / "images" / "a.png")
    _write_img(root / "images" / "b.png")  # без маски
    _write_mask(root / "masks" / "a_mask.png", [(8, 8, 24, 24)])

    stats = masks_to_yolo_dataset([root / "images"], [root / "masks"], tmp_path / "ds")
    assert stats["images"] == 1 and stats["missing_masks"] == 1


def test_converter_hole_is_external_contour(tmp_path):
    """RETR_EXTERNAL: «дырка» не даёт отдельного контура (полигоны YOLO без дырок)."""
    root = tmp_path / "d"
    (root / "images").mkdir(parents=True)
    (root / "masks").mkdir(parents=True)
    _write_img(root / "images" / "im.png")
    mask = np.zeros((SIZE, SIZE), dtype=np.uint8)
    mask[4:28, 4:28] = 255
    mask[12:20, 12:20] = 0  # дырка
    cv2.imwrite(str(root / "masks" / "im_mask.png"), mask)

    stats = masks_to_yolo_dataset([root / "images"], [root / "masks"], tmp_path / "ds")
    assert stats["instances"] == 1
    labels = _read_labels(tmp_path / "ds")
    assert len(labels["im"]) == 1


def test_converter_symlink_mode(yolo_pairs, tmp_path):
    """copy_images=False: изображения в датасете (симлинк или копия-страховка)."""
    ds = tmp_path / "ds"
    masks_to_yolo_dataset([yolo_pairs / "images"], [yolo_pairs / "masks"], ds,
                          copy_images=False)
    imgs = list((ds / "images").rglob("*.png"))
    assert len(imgs) == 4
    assert all(cv2.imread(str(p)) is not None for p in imgs)


def test_converter_validation_errors(yolo_pairs, tmp_path):
    """Несовпадение числа папок, неверный train_ratio/class_names — явные ошибки."""
    imgs = [yolo_pairs / "images"]
    with pytest.raises(ValueError, match="должно совпадать"):
        masks_to_yolo_dataset(imgs, [*imgs, yolo_pairs / "masks"], tmp_path / "ds1")
    with pytest.raises(ValueError, match="train_ratio"):
        masks_to_yolo_dataset(imgs, [yolo_pairs / "masks"], tmp_path / "ds2",
                              train_ratio=0.0)
    with pytest.raises(ValueError, match="class_names"):
        masks_to_yolo_dataset(imgs, [yolo_pairs / "masks"], tmp_path / "ds3",
                              class_names=["a", "b"])
    with pytest.raises(ValueError, match="ни одной"):
        empty = tmp_path / "empty"
        (empty / "images").mkdir(parents=True)
        (empty / "masks").mkdir(parents=True)
        masks_to_yolo_dataset([empty / "images"], [empty / "masks"], tmp_path / "ds4")


# ---------------------------------------------------------------------- схема конфига

def test_yolo_config_fields_in_signature():
    """Каждое поле схемы YoloSegConfig есть в сигнатуре YoloSegNet."""
    sig = inspect.signature(YoloSegNet.__init__)
    missing = [f.name for f in fields(YoloSegConfig) if f.name not in sig.parameters]
    assert not missing, f"Поля YoloSegConfig отсутствуют в YoloSegNet: {missing}"


def test_yolo_effective_defaults_match_config():
    """Дефолты готового объекта == дефолты схемы (единый источник правды)."""
    net = YoloSegNet()
    mismatches = [
        f"{name}: config={default!r} vs net={getattr(net, name, None)!r}"
        for name, default in yolo_seg_defaults().items()
        if getattr(net, name, None) != default
    ]
    assert not mismatches, "Дефолты YoloSegConfig и YoloSegNet разошлись: " + "; ".join(mismatches)
    assert net.model_name == DEFAULT_YOLO_MODEL


def test_yolo_from_config_overrides_and_unknown():
    """from_config: overrides приоритетнее конфига; опечатка в поле — ошибка."""
    cfg = YoloSegConfig(epochs=50, imgsz=320)
    net = YoloSegNet.from_config(cfg, epochs=10)
    assert net.epochs == 10 and net.imgsz == 320
    with pytest.raises(ValueError, match="Неизвестные поля"):
        YoloSegNet.from_config({"epochss": 5})


# ---------------------------------------------------------------------- TaskSpec / фасад

def test_yolo_task_registered():
    """Задача yolo_segmentation в реестре: доступна через lv.available/lv.train."""
    assert "yolo_segmentation" in lv.available("task")
    spec = lv.TASK_REGISTRY.get("yolo_segmentation")
    assert spec.default_model is None  # дефолт модели — в схеме YoloSegConfig
    assert spec.builder is not None


def test_coco_conflicts_with_train_dirs(tmp_path):
    """coco_ann_file взаимоисключен с папками (как в segmentation)."""
    with pytest.raises(ValueError, match="несовместим"):
        YoloSegNet(coco_ann_file=str(tmp_path / "a.json"),
                   train_img_dirs=[str(tmp_path)],
                   train_mask_dirs=[str(tmp_path)])


@pytest.mark.skipif(ULTRALYTICS_INSTALLED,
                    reason="ultralytics установлен — fit() запустил бы настоящее обучение")
def test_fit_without_ultralytics_clear_error(yolo_pairs, tmp_path):
    """Без extras [yolo]: конструктор работает, fit() — понятная ошибка."""
    net = lv.train(task="yolo_segmentation",
                   train_img_dirs=[yolo_pairs / "images"],
                   train_mask_dirs=[yolo_pairs / "masks"],
                   device_id=-1)
    with pytest.raises(RuntimeError, match="ultralytics"):
        net.fit(save_model_path=str(tmp_path / "m" / "best.pt"))


# ---------------------------------------------------------------------- stub ultralytics

@pytest.fixture
def fake_ultralytics(monkeypatch):
    """Stub-модуль ultralytics: пишет «веса» и results.csv, логирует вызовы."""
    calls: dict = {}

    class FakeYOLO:
        def __init__(self, source):
            calls["source"] = source

        def train(self, **kwargs):
            calls["train"] = kwargs
            run_dir = Path(kwargs["project"]) / kwargs["name"]
            (run_dir / "weights").mkdir(parents=True, exist_ok=True)
            (run_dir / "weights" / "best.pt").write_bytes(b"best-weights")
            (run_dir / "weights" / "last.pt").write_bytes(b"last-weights")
            (run_dir / "results.csv").write_text(
                "epoch,train/box_loss,metrics/mAP50(B)\n0,0.5,0.42\n1,0.3,0.61\n",
                encoding="utf-8")
            return SimpleNamespace()

        def predict(self, **kwargs):
            calls["predict"] = kwargs
            results = []
            for src in sorted(Path(kwargs["source"]).glob("*.png")):
                orig = np.zeros((SIZE, SIZE, 3), dtype=np.uint8)
                if src.stem.endswith("_neg"):
                    results.append(SimpleNamespace(path=str(src), orig_img=orig, masks=None))
                else:
                    xy = np.array([[8, 8], [24, 8], [24, 24], [8, 24]], dtype=float)
                    results.append(SimpleNamespace(
                        path=str(src), orig_img=orig, masks=SimpleNamespace(xy=[xy])))
            return results

        def export(self, **kwargs):
            calls["export"] = kwargs
            out = Path(calls["source"]).with_suffix(".onnx")
            out.write_bytes(b"onnx-weights")
            return str(out)

    module = types.ModuleType("ultralytics")
    module.YOLO = FakeYOLO
    monkeypatch.setitem(sys.modules, "ultralytics", module)
    return calls


def test_fit_with_stub(fake_ultralytics, yolo_pairs, tmp_path):
    """fit(): датасет собран, train вызван с параметрами, артефакты рядом с весами."""
    model_dir = tmp_path / "runs" / "exp"
    net = lv.train(task="yolo_segmentation",
                   train_img_dirs=[yolo_pairs / "images"],
                   train_mask_dirs=[yolo_pairs / "masks"],
                   device_id=-1, epochs=3, imgsz=64, batch_size=2)
    net.fit(save_model_path=str(model_dir / "best.pt"),
            save_logs_path=str(tmp_path / "logs.json"),
            save_checkpoint_path=str(tmp_path / "last.pt"))

    # веса ultralytics скопированы в save_model_path / save_checkpoint_path
    assert (model_dir / "best.pt").read_bytes() == b"best-weights"
    assert (tmp_path / "last.pt").read_bytes() == b"last-weights"

    # train вызван с нашими параметрами; data.yaml существует
    kw = fake_ultralytics["train"]
    assert kw["epochs"] == 3 and kw["imgsz"] == 64 and kw["batch"] == 2
    assert kw["device"] == "cpu" and kw["seed"] == 42
    assert Path(kw["data"]).is_file()
    assert (model_dir / "yolo_dataset" / "data.yaml").is_file()

    # контракт метаданных: run_config + run_metadata рядом с весами
    cfg = TrainConfig.load(model_dir / "run_config.json")
    assert cfg.task == "yolo_segmentation"
    assert cfg.params["epochs"] == 3 and cfg.params["model_name"] == DEFAULT_YOLO_MODEL
    meta = json.loads((model_dir / "run_metadata.json").read_text(encoding="utf-8"))
    assert meta["task"] == "yolo_segmentation"
    assert meta["dataset"]["train"] + meta["dataset"]["val"] == 4
    assert meta["epochs"] == 3 and meta["device"] == "cpu"

    # логи: финальная строка results.csv
    logs = json.loads((tmp_path / "logs.json").read_text(encoding="utf-8"))
    assert logs["final_metrics"]["metrics/mAP50(B)"] == 0.61
    assert logs["dataset"]["images"] == 4


def test_fit_relative_paths_resolve_against_cwd(fake_ultralytics, yolo_pairs, tmp_path,
                                                monkeypatch):
    """Регрессия: относительный save_model_path — project/data ultralytics
    передаются абсолютными (иначе ultralytics резолвит их от своего глобального
    runs_dir из ~/.config/Ultralytics/settings.json, а не от CWD)."""
    monkeypatch.chdir(tmp_path)
    net = lv.train(task="yolo_segmentation",
                   train_img_dirs=[yolo_pairs / "images"],
                   train_mask_dirs=[yolo_pairs / "masks"],
                   device_id=-1, epochs=1)
    net.fit(save_model_path="runs/best.pt")

    kw = fake_ultralytics["train"]
    assert Path(kw["project"]).is_absolute() and Path(kw["data"]).is_absolute()
    assert (tmp_path / "runs" / "best.pt").is_file()
    assert (tmp_path / "runs" / "yolo_runs" / "train" / "weights" / "best.pt").is_file()
    assert (tmp_path / "runs" / "run_config.json").is_file()


def test_predict_folder_with_stub(fake_ultralytics, tmp_path):
    """predict_folder(): бинарные маски PNG (объединение инстансов), счётчики."""
    inp = tmp_path / "in"
    inp.mkdir()
    _write_img(inp / "page_0.png")
    _write_img(inp / "page_1_neg.png", seed=1)
    net = YoloSegNet(device_id=-1)

    stats = net.predict_folder(inp, tmp_path / "out", conf=0.4)
    assert stats["images"] == 2
    assert stats["saved_masks"] == 2 and stats["empty_masks"] == 1
    assert fake_ultralytics["predict"]["conf"] == 0.4

    mask = cv2.imread(str(tmp_path / "out" / "page_0_mask.png"), cv2.IMREAD_GRAYSCALE)
    assert mask is not None
    assert (mask[8:24, 8:24] > 127).all()  # полигон закрасить
    assert (mask[0:4, 0:4] == 0).all()     # снаружи — фон
    neg = cv2.imread(str(tmp_path / "out" / "page_1_neg_mask.png"), cv2.IMREAD_GRAYSCALE)
    assert (neg == 0).all()  # кадр без инстансов → нулевая маска


def test_predict_via_fastmodel_contract(fake_ultralytics, tmp_path):
    """lv.predict-контракт: FastModel.predict делегирует в predict_folder."""
    inp = tmp_path / "in"
    inp.mkdir()
    _write_img(inp / "page.png")
    net = YoloSegNet(device_id=-1)
    net.predict(inp, output_dir=str(tmp_path / "out"))
    assert (tmp_path / "out" / "page_mask.png").is_file()
    assert fake_ultralytics["predict"]["source"] == str(inp)


def test_export_to_onnx_with_stub(fake_ultralytics, tmp_path):
    """export(): .onnx рядом с весами; onnx_path — файл переносится туда."""
    model_pt = tmp_path / "m" / "best.pt"
    model_pt.parent.mkdir()
    model_pt.write_bytes(b"pt-weights")
    net = YoloSegNet(model_path=str(model_pt), device_id=-1, imgsz=64)

    out = net.export_to_onnx()
    assert out == model_pt.with_suffix(".onnx")
    assert out.read_bytes() == b"onnx-weights"
    kw = fake_ultralytics["export"]
    assert kw["format"] == "onnx" and kw["imgsz"] == 64
    assert "opset" not in kw  # не задан → дефолт ultralytics

    moved = net.export_to_onnx(onnx_path=str(tmp_path / "model.onnx"))
    assert moved == tmp_path / "model.onnx"
    assert moved.read_bytes() == b"onnx-weights"
    assert not model_pt.with_suffix(".onnx").exists()  # перенос, не копия


def test_export_to_onnx_opset_version_and_alias(fake_ultralytics, tmp_path):
    """opset_version — каноническое имя (единое с SegmentationNet); opset — алиас."""
    model_pt = tmp_path / "m" / "best.pt"
    model_pt.parent.mkdir()
    model_pt.write_bytes(b"pt-weights")
    net = YoloSegNet(model_path=str(model_pt), device_id=-1, imgsz=64)

    net.export_to_onnx(opset_version=11)
    assert fake_ultralytics["export"]["opset"] == 11

    net.export_to_onnx(opset=12)  # устаревший алиас -> то же значение ultralytics
    assert fake_ultralytics["export"]["opset"] == 12

    with pytest.raises(ValueError):
        net.export_to_onnx(opset_version=11, opset=12)  # конфликт значений


def test_config_roundtrip_via_facade(yolo_pairs, tmp_path):
    """run_config.json → TrainConfig.build(): запуск восстанавливается фасадом."""
    net = YoloSegNet(train_img_dirs=[yolo_pairs / "images"],
                     train_mask_dirs=[yolo_pairs / "masks"],
                     epochs=7, imgsz=128, device_id=-1)
    path = tmp_path / "run_config.json"
    net.config.save(path)
    net2 = TrainConfig.load(path).build()
    assert isinstance(net2, YoloSegNet)
    assert net2.task == "yolo_segmentation"
    assert net2.epochs == 7 and net2.imgsz == 128
    assert net2.model_name == DEFAULT_YOLO_MODEL
    assert net2.train_img_dirs == [Path(yolo_pairs / "images")]


def test_serialize_fields_cover_config(yolo_pairs):
    """_config_params() сериализует все поля схемы (контракт _YOLO_CONFIG_FIELDS)."""
    net = YoloSegNet(device_id=-1)
    params = net._config_params()
    assert set(params) == set(_YOLO_CONFIG_FIELDS)
    # конфиг JSON-совместим (пути → str через TrainConfig._jsonable)
    cfg = TrainConfig.from_params(net.task, params)
    json.dumps(cfg.to_dict())
