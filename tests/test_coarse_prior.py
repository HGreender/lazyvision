"""Тесты грубого приор-канала (вариант 2): утилиты, 2-канальный датасет,
пайплайн аугментаций и согласованность каналов модели.

Модель smp не instantiate'им (imagenet-веса): реестр проверяется метаданными,
пайплайн — пробником, датасет — синтетической парой.
"""
import cv2
import numpy as np
import pytest
import torch

import lazyvision as lv
from lazyvision.ml.augmentations import get_coarse_prior_augmentation
from lazyvision.ml.datasets.base import TiledPairsDataset
from lazyvision.ml.utils.coarse import (
    make_coarse_prior,
    resize_pair,
    upsample_prior,
)
from lazyvision.tasks.segmentation.augmentations import resolve_augmentation


def _synthetic_pair(tmp_path, h=128, w=96):
    """Пара «страница/маска» с баблом в центре."""
    img_dir = tmp_path / "imgs"
    mask_dir = tmp_path / "masks"
    img_dir.mkdir()
    mask_dir.mkdir()
    image = np.full((h, w, 3), 255, np.uint8)
    mask = np.zeros((h, w), np.uint8)
    cv2.ellipse(mask, (w // 2, h // 2), (20, 30), 0, 0, 360, 255, -1)
    cv2.imwrite(str(img_dir / "page.png"), image)
    cv2.imwrite(str(mask_dir / "page_mask.png"), mask)
    return [(str(img_dir / "page.png"), str(mask_dir / "page_mask.png"))]


# --- утилиты -------------------------------------------------------------

def test_resize_pair_shape_and_binarization(tmp_path):
    """Длинная сторона = long_side; маска бинаризована; апскейла нет."""
    image = np.full((1000, 800, 3), 200, np.uint8)
    mask = np.zeros((1000, 800), np.uint8)
    mask[100:200, 100:200] = 128  # intermediate → после бинаризации 0
    img_r, mask_r = resize_pair(image, mask, 500)
    assert img_r.shape == (500, 400, 3) and mask_r.shape == (500, 400)
    assert set(np.unique(mask_r)) <= {0, 255}
    # маска не апскейлит: длинная сторона уже >= long_side
    same_img, same_mask = resize_pair(image, mask, 2000)
    assert same_img is image and same_mask is mask
    # маска опциональна
    assert resize_pair(image, None, 500).shape == (500, 400, 3)
    with pytest.raises(ValueError):
        resize_pair(image, mask, 0)


def test_make_coarse_prior_coverage_and_range():
    """Приор покрывает бабл, вне его ~0; float32 в [0, 1]."""
    h, w = 400, 300
    mask = np.zeros((h, w), np.uint8)
    cv2.ellipse(mask, (w // 2, h // 2), (60, 80), 0, 0, 360, 255, -1)
    prior = make_coarse_prior(mask, 64, seed=0)
    assert prior.shape == (h, w) and prior.dtype == np.float32
    assert prior.min() >= 0.0 and prior.max() <= 1.0
    assert prior[h // 2, w // 2] > 0.5          # внутри бабла
    assert prior[0, 0] < 0.2                    # угол страницы
    # детерминированность по seed
    again = make_coarse_prior(mask, 64, seed=0)
    other = make_coarse_prior(mask, 64, seed=1)
    assert np.array_equal(prior, again)
    assert not np.array_equal(prior, other)     # джиттер/шум различают seed
    # dropout=1 → полностью обнулённый приор (промах модели)
    assert make_coarse_prior(mask, 64, seed=0, dropout_prob=1.0).max() == 0.0
    with pytest.raises(ValueError):
        make_coarse_prior(np.zeros((4, 4, 3), np.uint8), 32)
    with pytest.raises(ValueError):
        make_coarse_prior(mask, 0)


def test_upsample_prior():
    """Грубая карта → нативный масштаб; совпадение размеров — passthrough."""
    coarse = np.linspace(0, 1, 32 * 40, dtype=np.float32).reshape(32, 40)
    up = upsample_prior(coarse, (400, 300))
    assert up.shape == (400, 300) and up.dtype == np.float32
    assert up.min() >= 0.0 and up.max() <= 1.0
    assert np.array_equal(upsample_prior(coarse, (32, 40)), coarse)


# --- датасет --------------------------------------------------------------

@pytest.fixture
def no_dropout(monkeypatch):
    """Выключает dropout приора (симуляция промаха) — детерминированные тесты."""
    import lazyvision.ml.datasets.base as base_mod
    orig = base_mod.make_coarse_prior
    monkeypatch.setattr(
        base_mod, "make_coarse_prior",
        lambda mask, size, seed=None: orig(mask, size, seed=seed, dropout_prob=0.0))


def test_dataset_coarse_prior_2ch(tmp_path, no_dropout):
    """coarse_prior=True → (2, tile, tile) в [0, 1]; приор-канал nonzero на бабле."""
    samples = _synthetic_pair(tmp_path)
    ds = TiledPairsDataset(samples, tile_size=64, tile_mode="grid",
                           coarse_prior=True, coarse_size=32)
    image, mask = ds[0]
    assert image.shape == (2, 64, 64) and mask.shape == (1, 64, 64)
    assert image.dtype == torch.float32
    assert image.min() >= 0.0 and image.max() <= 1.0
    prior_ch = image[1]
    gray_ch = image[0]
    assert prior_ch.max() > 0.0        # бабл попал в тайл
    assert not torch.allclose(gray_ch, prior_ch)  # каналы различны
    # приор-канал не нормализован imagenet-статистикой: без аугментаций
    # значения кратны 1/255 (uint8-квантование)
    assert torch.allclose(prior_ch * 255.0, (prior_ch * 255.0).round(), atol=1e-3)


def test_dataset_default_3ch(tmp_path):
    """coarse_prior=False (default) → RGB-датасет как прежде."""
    samples = _synthetic_pair(tmp_path)
    ds = TiledPairsDataset(samples, tile_size=64, tile_mode="grid")
    image, _ = ds[0]
    assert image.shape == (3, 64, 64)


def test_dataset_prior_seed_per_epoch(tmp_path, no_dropout):
    """Деградация приора меняется между эпохами (set_epoch) и стабильна внутри."""
    samples = _synthetic_pair(tmp_path)
    ds = TiledPairsDataset(samples, tile_size=64, tile_mode="grid",
                           coarse_prior=True, coarse_size=32)
    ds.set_epoch(0)
    e0 = ds[0][0][1].clone()
    e0_again = ds[0][0][1]
    assert torch.equal(e0, e0_again)          # внутри эпохи детерминирован
    ds.set_epoch(1)
    assert not torch.allclose(e0, ds[0][0][1])  # между эпохами различается


# --- пайплайн и реестр ----------------------------------------------------

def test_coarse_prior_augmentation_pipeline():
    """2-канальный пробник → (2, H, W); приор-канал — passthrough нормализации."""
    img = np.zeros((64, 64, 2), np.uint8)
    img[..., 1] = 128  # приор 0.5 в [0, 1]
    out = get_coarse_prior_augmentation(phase='valid', size=(32, 32))(image=img)['image']
    assert out.shape == (2, 32, 32)
    # grayscale-канал (0): (0 - 0.485) / 0.229; приор-канал (128/255): passthrough
    assert out[1].max() == pytest.approx(128 / 255, abs=1e-6)
    assert out[0].max() == pytest.approx((0.0 - 0.485) / 0.229, abs=1e-5)
    train_out = get_coarse_prior_augmentation(phase='train', size=(32, 32))(image=img)['image']
    assert train_out.shape == (2, 32, 32)


def test_resolve_augmentation_2ch():
    """2-канальная модель → автоматический выбор 2-канального пайплайна."""
    from lazyvision.ml.augmentations import (
        get_grayscale_imagenet_augmentation,
        get_imagenet_encoder_augmentation,
    )
    assert resolve_augmentation(get_imagenet_encoder_augmentation, 2) is get_coarse_prior_augmentation
    assert resolve_augmentation(get_grayscale_imagenet_augmentation, 2) is get_coarse_prior_augmentation
    # 1-канальная логика не сломана
    assert resolve_augmentation(get_imagenet_encoder_augmentation, 1) is get_grayscale_imagenet_augmentation
    assert resolve_augmentation(get_imagenet_encoder_augmentation, 3) is get_imagenet_encoder_augmentation


def test_registry_2ch_metadata():
    """Реестр знает 2-канальную модель (метаданные без instantiate)."""
    info = lv.info("efficientnetb4_unet++_2ch")
    assert info["in_channels"] == 2 and info["task"] == "segmentation"


# --- согласованность каналов модели и coarse_prior ------------------------

class _Tiny(torch.nn.Module):
    """Крошечная модель: первый Conv2d задаёт каналы (fallback get_model_in_channels)."""

    def __init__(self, ch: int):
        super().__init__()
        self.conv = torch.nn.Conv2d(ch, 1, 3, padding=1)

    def forward(self, x):
        return self.conv(x)


def test_net_coarse_prior_channel_mismatch():
    """coarse_prior и каналы модели обязаны совпадать (ранняя понятная ошибка)."""
    with pytest.raises(ValueError, match="coarse_prior"):
        lv.SegmentationNet(model=_Tiny(1), coarse_prior=True, verbose=False)
    with pytest.raises(ValueError, match="coarse_prior"):
        lv.SegmentationNet(model=_Tiny(2), coarse_prior=False, verbose=False)
    # согласованная пара строится (данных нет — лоадеры None)
    net = lv.SegmentationNet(model=_Tiny(2), coarse_prior=True, verbose=False)
    assert net.coarse_prior and net.coarse_size == 256
