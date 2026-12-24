"""Тесты жирного чекпоинта v1: веса + задача + конфиг + метаданные в одном файле.

Юнит-часть: разбор форматов (жирный/resume/обёртки/голый state_dict),
roundtrip save/load, зонд ``peek_checkpoint``, ``checkpoint_to_train_config``.
Интеграционная: ``fit()`` сохраняет самодостаточный ``best.pth``; ``lv.predict``
восстанавливает запуск из одного файла (без ``run_config.json`` рядом);
JSON-артефакты по умолчанию остаются для читаемости.
"""
import cv2
import numpy as np
import torch
import torch.nn as nn

import lazyvision as lv
from lazyvision.checkpoint import (
    FAT_FORMAT,
    FAT_VERSION,
    build_fat_checkpoint,
    checkpoint_to_train_config,
    extract_model_state,
    is_fat_checkpoint,
    peek_checkpoint,
    save_fat_checkpoint,
)
from lazyvision.config import TrainConfig


class TinyModel(nn.Module):
    """Крошечная 1-канальная сегментационная модель (для реестра и юнит-тестов)."""

    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 8, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(8, 1, kernel_size=1)

    def forward(self, x):
        return self.conv2(torch.relu(self.conv1(x)))


def _tiny_factory(ctx):
    return TinyModel()


# Регистрация под именем — чтобы архитектура сериализовалась в конфиг
# чекпоинта (model_name) и восстанавливалась при «магии весов»
lv.register_model("tiny_fat_seg", factory=_tiny_factory, task="segmentation",
                  in_channels=1, overwrite=True)

MODEL_NAME = "tiny_fat_seg"


def _state() -> dict:
    return TinyModel().state_dict()


# --- юнит-тесты --------------------------------------------------------------

def test_is_fat_checkpoint():
    state = _state()
    fat = build_fat_checkpoint(state, task="segmentation", config={"a": 1},
                               metadata={"b": 2})
    assert is_fat_checkpoint(fat)
    # не жирный: голый state_dict, resume, чужой маркер, не-словари
    assert not is_fat_checkpoint(state)
    assert not is_fat_checkpoint({"model_state_dict": state})
    assert not is_fat_checkpoint({"format": "other-checkpoint"})
    assert not is_fat_checkpoint({"format": FAT_FORMAT})  # без model_state
    assert not is_fat_checkpoint(None)
    assert not is_fat_checkpoint([1, 2])


def test_extract_model_state_all_formats():
    state = _state()
    fat = build_fat_checkpoint(state, task="segmentation", config={}, metadata={})
    assert extract_model_state(fat) is state
    # resume-чекпоинт
    assert extract_model_state({"model_state_dict": state}) is state
    # старые обёртки
    assert extract_model_state({"model": state}) is state
    assert extract_model_state({"state_dict": state}) is state
    assert extract_model_state({"model_state": state}) is state
    # голый state_dict — как есть
    assert extract_model_state(state) is state
    # не-словари — без изменений
    assert extract_model_state("not-a-dict") == "not-a-dict"


def test_build_fat_checkpoint_schema():
    state = _state()
    fat = build_fat_checkpoint(state, task="segmentation",
                               config={"epochs": 5}, metadata={"x": 1})
    assert fat["format"] == FAT_FORMAT
    assert fat["version"] == FAT_VERSION
    assert fat["model_state"] is state
    assert fat["task"] == "segmentation"
    assert fat["config"] == {"epochs": 5}
    assert fat["metadata"] == {"x": 1}
    assert fat["created_utc"]  # ISO-строка


def test_save_fat_checkpoint_roundtrip(tmp_path):
    state = _state()
    path = save_fat_checkpoint(tmp_path / "sub" / "best.pth", state,
                               task="segmentation",
                               config={"image_size": [64, 64]},
                               metadata={"library_version": "test"})
    assert path.exists()
    # weights_only=True — чекпоинт совместим с безопасным режимом загрузки
    obj = torch.load(path, map_location="cpu", weights_only=True)
    assert is_fat_checkpoint(obj)
    assert obj["task"] == "segmentation"
    assert obj["config"] == {"image_size": [64, 64]}
    assert obj["metadata"] == {"library_version": "test"}
    assert set(obj["model_state"].keys()) == set(state.keys())
    for key in state:
        assert torch.equal(obj["model_state"][key], state[key])


def test_peek_checkpoint(tmp_path):
    state = _state()
    fat_path = tmp_path / "fat.pth"
    save_fat_checkpoint(fat_path, state, task="segmentation", config={},
                        metadata={})
    probed = peek_checkpoint(fat_path)
    assert probed is not None and is_fat_checkpoint(probed)

    # голый state_dict и resume — не жирные (конфиг лежит рядом в JSON)
    plain_path = tmp_path / "plain.pth"
    torch.save(state, plain_path)
    assert peek_checkpoint(plain_path) is None

    resume_path = tmp_path / "resume.pth"
    torch.save({"model_state_dict": state, "epoch": 3}, resume_path)
    assert peek_checkpoint(resume_path) is None

    # мусор и отсутствующий файл — без исключений
    assert peek_checkpoint(tmp_path / "missing.pth") is None
    junk = tmp_path / "junk.txt"
    junk.write_text("not a torch file")
    assert peek_checkpoint(junk) is None


def test_checkpoint_to_train_config():
    state = _state()
    fat = build_fat_checkpoint(state, task="segmentation",
                               config={"model_name": MODEL_NAME, "epochs": 5},
                               metadata={})
    cfg = checkpoint_to_train_config(fat)
    assert isinstance(cfg, TrainConfig)
    assert cfg.task == "segmentation"
    assert cfg.params["model_name"] == MODEL_NAME
    assert cfg.params["epochs"] == 5

    # не жирные объекты — None (legacy: конфиг рядом в run_config.json)
    assert checkpoint_to_train_config(state) is None
    assert checkpoint_to_train_config({"model_state_dict": state}) is None
    assert checkpoint_to_train_config(None) is None


# --- интеграционные тесты ----------------------------------------------------

def _make_data(tmp_path, n=4, size=(64, 64)):
    """Пара RGB-изображений с масками (половина — негативы, половина — позитивы)."""
    img_dir = tmp_path / "imgs"
    mask_dir = tmp_path / "masks"
    img_dir.mkdir()
    mask_dir.mkdir()
    rng = np.random.default_rng(42)
    for i in range(n):
        img = rng.integers(0, 60, (*size, 3), dtype=np.uint8)
        mask = np.zeros(size, dtype=np.uint8)
        if i % 2 == 0:
            mask[10:-10, 10:-10] = 255
        cv2.imwrite(str(img_dir / f"img_{i}.png"), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
        cv2.imwrite(str(mask_dir / f"img_{i}_mask.png"), mask)
    return str(img_dir), str(mask_dir)


def _train_kwargs(img_dir, mask_dir):
    return dict(
        task="segmentation",
        model=MODEL_NAME,
        loss="dice_bce",
        train_img_dirs=[img_dir],
        train_mask_dirs=[mask_dir],
        mask_suffix="_mask",
        image_size=(64, 64),
        epochs=1,
        batch_size=2,
        train_ratio=0.75,
        stratify_by_mask=False,
        device_id=-1,
        num_workers=0,
        verbose=False,
    )


def _train_tiny(tmp_path):
    img_dir, mask_dir = _make_data(tmp_path)
    net = lv.train(**_train_kwargs(img_dir, mask_dir))
    best = tmp_path / "best.pth"
    net.fit(save_model_path=str(best), save_logs_path=str(tmp_path / "logs.json"))
    return net, best, img_dir


def test_fit_saves_fat_checkpoint(tmp_path):
    """fit() по умолчанию пишет самодостаточный best.pth; JSON-артефакты остаются."""
    net, best, _ = _train_tiny(tmp_path)

    assert best.exists()
    obj = torch.load(best, map_location="cpu", weights_only=True)
    assert is_fat_checkpoint(obj)
    assert obj["task"] == "segmentation"
    assert obj["config"]["model_name"] == MODEL_NAME
    assert obj["metadata"].get("library_version")
    assert obj["created_utc"]
    # веса — те же ключи, что у обученной модели
    assert set(obj["model_state"].keys()) == set(net.model.state_dict().keys())
    # JSON-артефакты по умолчанию не отключаются (читаемость/совместимость)
    assert (tmp_path / "run_config.json").exists()
    assert (tmp_path / "run_metadata.json").exists()


def test_fit_fat_checkpoint_disabled(tmp_path):
    """fat_checkpoint=False — на диске остаётся обычный state_dict (старый формат)."""
    img_dir, mask_dir = _make_data(tmp_path)
    net = lv.train(**_train_kwargs(img_dir, mask_dir))
    best = tmp_path / "best.pth"
    net.fit(save_model_path=str(best), save_logs_path=str(tmp_path / "logs.json"),
            fat_checkpoint=False)

    obj = torch.load(best, map_location="cpu", weights_only=True)
    assert not is_fat_checkpoint(obj)
    # это именно state_dict модели: ключи совпадают, маркеров формата нет
    assert "format" not in obj
    assert set(obj.keys()) == set(net.model.state_dict().keys())


def test_predict_restores_from_fat_checkpoint_without_json(tmp_path):
    """lv.predict восстанавливает запуск из одного жирного чекпоинта (без JSON)."""
    _, best, img_dir = _train_tiny(tmp_path)
    # однофайловый режим: убираем JSON рядом с весами
    (tmp_path / "run_config.json").unlink()
    (tmp_path / "run_metadata.json").unlink()

    out_dir = tmp_path / "out"
    lv.predict(str(best), img_dir, str(out_dir),
               predict_kwargs={"num_workers": 0})
    masks = sorted((out_dir / "masks").glob("*"))
    assert masks  # маски предсказаны — архитектура и параметры восстановлены


def test_load_weights_from_fat_checkpoint(tmp_path):
    """load_weights принимает жирный чекпоинт наравне с голым state_dict."""
    _, best, _ = _train_tiny(tmp_path)

    net2 = lv.train(task="segmentation", model=MODEL_NAME, loss="dice_bce",
                    image_size=(64, 64), device_id=-1, num_workers=0,
                    verbose=False, model_path=str(best))
    obj = torch.load(best, map_location="cpu", weights_only=True)
    ref = {k: v.clone() for k, v in obj["model_state"].items()}
    got = net2.model.state_dict()
    assert set(got.keys()) == set(ref.keys())
    for key in ref:
        assert torch.equal(got[key], ref[key])
