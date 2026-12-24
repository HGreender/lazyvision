"""Тесты ONNX-экспорта сегментации (прямой torch.onnx.export).

Экспорт YOLO делегирует ultralytics — его тесты со стабом в test_yolo.py.
Здесь проверяется: валидность графа (onnx.checker), форма dummy-входа
(input_shape), разрешение относительного пути от base_dir и возврат
разрешённого пути (единый контракт с YoloSegNet.export_to_onnx).
"""
import cv2
import numpy as np
import pytest
import torch
import torch.nn as nn

import lazyvision as lv

onnx = pytest.importorskip("onnx")


class TinySegModel(nn.Module):
    """Крошечная сегментационная модель (лёгкий граф для экспорта)."""

    def __init__(self, in_channels: int = 3):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, 1, kernel_size=3, padding=1)

    def forward(self, x):
        return torch.relu(self.conv(x))


def _make_net(tmp_path, in_channels: int = 3, base_dir=None):
    """SegmentationNet на мини-данных (конструктора достаточно для экспорта)."""
    img_dir = tmp_path / "imgs"
    mask_dir = tmp_path / "masks"
    img_dir.mkdir(exist_ok=True)
    mask_dir.mkdir(exist_ok=True)
    rng = np.random.default_rng(42)
    for i in range(4):
        img = rng.integers(0, 60, (64, 64, 3), dtype=np.uint8)
        cv2.imwrite(str(img_dir / f"img_{i}.png"), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
        mask = np.zeros((64, 64), dtype=np.uint8)
        if i % 2 == 0:
            mask[10:-10, 10:-10] = 255
        cv2.imwrite(str(mask_dir / f"img_{i}_mask.png"), mask)
    return lv.train(
        task="segmentation",
        model=TinySegModel(in_channels),
        loss="dice_bce",
        base_dir=base_dir,
        train_img_dirs=[str(img_dir)],
        train_mask_dirs=[str(mask_dir)],
        mask_suffix="_mask",
        image_size=(64, 64),
        epochs=1,
        train_ratio=0.75,
        stratify_by_mask=False,
        device_id=-1,
        num_workers=0,
        verbose=False,
    )


def test_export_to_onnx_valid_graph(tmp_path):
    """Экспорт: файл на диске, граф валиден по onnx.checker."""
    net = _make_net(tmp_path)
    out = net.export_to_onnx(str(tmp_path / "model.onnx"))
    assert out == tmp_path / "model.onnx"  # возврат — разрешённый путь
    model = onnx.load(str(out))
    onnx.checker.check_model(model)


def test_export_to_onnx_custom_input_shape(tmp_path):
    """input_shape задаёт форму dummy-входа: 1-канальная модель, 32x32."""
    net = _make_net(tmp_path, in_channels=1)
    out = net.export_to_onnx(str(tmp_path / "m1ch.onnx"), input_shape=(1, 1, 32, 32))
    model = onnx.load(str(out))
    onnx.checker.check_model(model)
    dims = [d.dim_value or d.dim_param for d in model.graph.input[0].type.tensor_type.shape.dim]
    assert dims == [1, 1, 32, 32]


def test_export_to_onnx_resolves_base_dir(tmp_path):
    """Относительный onnx_path резолвится от base_dir; возврат — тот же путь."""
    run_dir = tmp_path / "run"
    net = _make_net(tmp_path, base_dir=run_dir)
    out = net.export_to_onnx("model.onnx")
    assert out == run_dir / "model.onnx"
    assert out.is_file()
