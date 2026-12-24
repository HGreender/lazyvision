"""Инференс с грубым приором (вариант 2, шаги 5-6): stub-модели без smp.

Проверяются: сборка 2-канальных тайлов в tiled_predict_probs, оркестрация
приора в SegmentationPredictor (глобальная модель → сжатая страница →
нативный масштаб) и ясные ошибки без приора.
"""
import numpy as np
import pytest
import torch

from lazyvision.inference import SegmentationPredictor
from lazyvision.ml.utils.tiling import tiled_predict_probs


class _Stub2ch(torch.nn.Module):
    """2-канальная модель: логит = приор * 4 - 2 (приор 1 → sigmoid ~0.88).

    Conv2d-атрибут нужен только для детекции каналов (get_model_in_channels:
    fallback — первый Conv2d в обходе modules()).
    """

    def __init__(self):
        super().__init__()
        self.stem = torch.nn.Conv2d(2, 1, 1)

    def forward(self, x):
        return x[:, 1:2] * 4 - 2


class _StubCoarse(torch.nn.Module):
    """Глобальная модель: тёмный пиксель (норм. gray < 0) → высокий приор."""

    def forward(self, x):
        return (1.0 - x) * 4 - 2


class _StubCoarseStrict(torch.nn.Module):
    """Глобальная модель, требующая кратность 32 (как свёрточные smp-модели):
    регрессия на padding в _coarse_prior_map (ресайз страницы не обязан
    давать кратные 32 размеры)."""

    def forward(self, x):
        h, w = x.shape[-2:]
        assert h % 32 == 0 and w % 32 == 0, f"размер {h}x{w} не кратен 32"
        return (1.0 - x) * 4 - 2


def _page():
    img = np.full((128, 96, 3), 255, np.uint8)
    img[40:80, 30:60] = 0
    return img


def test_tiled_predict_probs_2ch_with_prior():
    """prior_map режется по окнам тайлов: внутри приора — высокая вероятность."""
    zeros = np.zeros((128, 96), np.float32)
    probs = tiled_predict_probs(_Stub2ch(), _page(), tile_size=64,
                                prior_map=zeros)
    assert probs.shape == (128, 96)
    assert probs.max() < 0.2  # приор 0 → sigmoid(-2) ~0.12 везде

    prior = np.zeros((128, 96), np.float32)
    prior[40:80, 30:60] = 1.0
    probs = tiled_predict_probs(_Stub2ch(), _page(), tile_size=64,
                                prior_map=prior)
    assert probs[60, 45] > 0.8  # внутри приора
    assert probs[0, 0] < 0.2    # снаружи


def test_tiled_predict_probs_2ch_without_prior_raises():
    """2-канальная модель без prior_map — ясная ошибка."""
    with pytest.raises(ValueError, match="prior_map"):
        tiled_predict_probs(_Stub2ch(), _page(), tile_size=64)


def test_tiled_predict_probs_1ch_ignores_prior():
    """1-канальная модель: prior_map не требуется и не ломает прогон."""
    probs = tiled_predict_probs(_StubCoarse(), _page(), tile_size=64,
                                prior_map=None)
    assert probs.shape == (128, 96)


def test_predictor_coarse_prior_orchestration():
    """Глобальная модель видит сжатую страницу; приор доходит до тайлов."""
    pred = SegmentationPredictor(model=_Stub2ch(), device=torch.device("cpu"),
                                 val_augmentation=None, tile_size=64,
                                 coarse_model=_StubCoarse(), coarse_size=64)
    mask, prob, _ = pred.predict_array(_page(), return_probabilities=True)
    assert prob.shape == (128, 96)
    assert prob[60, 45] > 0.8
    assert prob[0, 0] < 0.2


def test_predictor_coarse_prior_pads_to_multiple_of_32():
    """Ресайз страницы не кратен 32 → _coarse_prior_map дополняет края и
    срезает padding обратно (регрессия: smp-модели падали на 48x64)."""
    pred = SegmentationPredictor(model=_Stub2ch(), device=torch.device("cpu"),
                                 val_augmentation=None, tile_size=64,
                                 coarse_model=_StubCoarseStrict(), coarse_size=64)
    # страница 128x96 → ресайз до long_side=64 → 64x48: ширина не кратна 32
    mask, prob, _ = pred.predict_array(_page(), return_probabilities=True)
    assert prob.shape == (128, 96)
    assert prob[60, 45] > 0.8


def test_predictor_without_coarse_model_falls_back():
    """coarse_model=None → prior_map None → ошибка от 2-канальной модели."""
    pred = SegmentationPredictor(model=_Stub2ch(), device=torch.device("cpu"),
                                 val_augmentation=None, tile_size=64)
    with pytest.raises(ValueError, match="prior_map"):
        pred.predict_array(_page())
