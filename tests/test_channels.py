"""Тесты согласованности каналов модели и пайплайна аугментаций.

Регрессия на баг: 1-канальные модели (efficientnet*_unet_1ch) не обучались
«из коробки» — датасет отдаёт RGB, дефолтная аугментация 3-канальная, а stem
такой модели ждёт 1 канал. SegmentationNet теперь сам определяет каналы модели
(get_model_in_channels) и переключается на grayscale-пайплайн; несовпадение
каналов даёт понятную ValueError.

Канальный контракт живёт в ``lazyvision.ml.channels``: пайплайны объявляют
``output_channels``, ``resolve_augmentation`` подбирает пайплайн по объявлению
и каналам модели, а пробник (``_check_augmentation_channels``) бросает
ValueError для несовместимого кастомного пайплайна сразу при создании запуска
(регрессия инцидента с манга-пайплайном: ToGray на 2-канальном входе
coarse_prior раньше падал непонятным TypeError в середине обучения).
"""
import cv2
import numpy as np
import pytest
import torch
import torch.nn as nn

import lazyvision as lv
from lazyvision.ml.augmentations import (
    get_classification_augmentation,
    get_coarse_prior_augmentation,
    get_grayscale_imagenet_augmentation,
    get_imagenet_encoder_augmentation,
    get_lungs_imagenet_encoder_augmentation,
    get_manga_panel_bubble_augmentation,
)
from lazyvision.ml.channels import (
    check_prior_consistency,
    get_model_in_channels,
    resolve_augmentation,
)


class Tiny1chModel(nn.Module):
    """Крошечная 1-канальная сегментационная модель (без smp-шаблона — проверяет fallback)."""

    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 8, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(8, 1, kernel_size=1)

    def forward(self, x):
        return self.conv2(torch.relu(self.conv1(x)))


def _make_data(tmp_path, n=4, size=(64, 64)):
    """Пара RGB-изображений с масками (половина — негативы, половина —позитивы)."""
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


def test_get_model_in_channels():
    """Определение каналов: None, первый Conv2d, smp-шаблон."""
    assert get_model_in_channels(None) is None
    assert get_model_in_channels(nn.Identity()) is None
    assert get_model_in_channels(Tiny1chModel()) == 1
    assert get_model_in_channels(nn.Sequential(nn.Conv2d(3, 8, 3, padding=1))) == 3


def test_pipeline_output_channels_declared():
    """Все пайплайны библиотеки объявляют output_channels — канальный контракт."""
    assert get_manga_panel_bubble_augmentation.output_channels == 1
    assert get_grayscale_imagenet_augmentation.output_channels == 1
    assert get_coarse_prior_augmentation.output_channels == 2
    assert get_imagenet_encoder_augmentation.output_channels == 3
    assert get_lungs_imagenet_encoder_augmentation.output_channels == 3
    assert get_classification_augmentation.output_channels == 3


def test_resolve_augmentation_switches_defaults():
    """Дефолтные пайплайны автопереключаются под число каналов модели."""
    assert resolve_augmentation(None, 1) is None
    assert resolve_augmentation(None, 2) is get_coarse_prior_augmentation
    assert resolve_augmentation(None, 3) is None
    assert resolve_augmentation(get_imagenet_encoder_augmentation,
                                1) is get_grayscale_imagenet_augmentation
    assert resolve_augmentation(get_imagenet_encoder_augmentation,
                                2) is get_coarse_prior_augmentation
    assert resolve_augmentation(get_grayscale_imagenet_augmentation,
                                2) is get_coarse_prior_augmentation
    # Объявленные каналы совпадают с каналами модели -> пайплайн без изменений
    assert resolve_augmentation(get_imagenet_encoder_augmentation,
                                3) is get_imagenet_encoder_augmentation
    assert resolve_augmentation(get_grayscale_imagenet_augmentation,
                                1) is get_grayscale_imagenet_augmentation


def test_resolve_augmentation_keeps_custom():
    """Кастомные пайплайны проходят как есть — их совместимость проверяет пробник."""
    def custom(phase='train', size=(512, 512)):
        raise NotImplementedError

    assert resolve_augmentation(custom, 1) is custom
    assert resolve_augmentation(custom, 2) is custom
    assert resolve_augmentation(custom, None) is custom


def test_check_prior_consistency():
    """coarse_prior ⇔ 2-канальная модель; текст ошибки содержит 'coarse_prior'."""
    check_prior_consistency(2, True)
    check_prior_consistency(1, False)
    check_prior_consistency(3, False)
    check_prior_consistency(None, True)  # каналы неизвестны — не мешаем
    with pytest.raises(ValueError, match="coarse_prior"):
        check_prior_consistency(1, True)
    with pytest.raises(ValueError, match="coarse_prior"):
        check_prior_consistency(2, False)


def test_grayscale_augmentation_from_rgb():
    """Grayscale-пайплайн включает ToGray: RGB-вход -> 1-канальный тензор."""
    aug = get_grayscale_imagenet_augmentation(phase='valid', size=(64, 64))
    out = aug(image=np.zeros((100, 120, 3), dtype=np.uint8))['image']
    assert isinstance(out, torch.Tensor)
    assert out.shape[0] == 1


def test_segmentation_net_1ch_smp_model_trains(tmp_path):
    """efficientnetb4_unet_1ch на RGB-данных: авто-grayscale, обучение, инференс."""
    img_dir, mask_dir = _make_data(tmp_path)
    net = lv.train(model="efficientnetb4_unet_1ch", **_train_kwargs(img_dir, mask_dir))

    image, _ = net.train_dataset[0]
    assert image.shape[0] == 1  # датасет отдаёт 1-канальные сэмплы

    net.fit(save_model_path=str(tmp_path / "best_model.pth"),
            save_logs_path=str(tmp_path / "logs.json"))

    img = np.random.default_rng(0).integers(0, 60, (64, 64, 3), dtype=np.uint8)
    mask = net.predict_image(img, threshold=0.5)
    assert mask.shape == (64, 64)


def test_segmentation_net_1ch_custom_model_trains(tmp_path):
    """Кастомная 1-канальная nn.Module через lv.train тоже получает grayscale."""
    img_dir, mask_dir = _make_data(tmp_path)
    net = lv.train(model=Tiny1chModel(), **_train_kwargs(img_dir, mask_dir))

    image, _ = net.train_dataset[0]
    assert image.shape[0] == 1

    net.fit(save_model_path=str(tmp_path / "best_model.pth"),
            save_logs_path=str(tmp_path / "logs.json"))


def test_channel_mismatch_clear_error(tmp_path):
    """3-канальная модель + grayscale-аугментация -> понятная ValueError при создании."""
    img_dir, mask_dir = _make_data(tmp_path)
    model = nn.Sequential(nn.Conv2d(3, 8, kernel_size=3, padding=1),
                          nn.Conv2d(8, 1, kernel_size=1))
    with pytest.raises(ValueError):
        lv.train(model=model,
                  augmentation_fn=get_grayscale_imagenet_augmentation,
                  **_train_kwargs(img_dir, mask_dir))


def test_incompatible_custom_pipeline_raises_at_train(tmp_path):
    """Регрессия инцидента: кастомный ToGray-пайплайн (ждёт RGB) на 2-канальной
    модели (coarse_prior) — ValueError сразу при lv.train, а не TypeError
    в середине обучения."""
    img_dir, mask_dir = _make_data(tmp_path)
    model = nn.Sequential(nn.Conv2d(2, 8, kernel_size=3, padding=1),
                          nn.Conv2d(8, 1, kernel_size=1))

    def togray_pipeline(phase='train', size=(512, 512)):
        import albumentations as A
        from albumentations.pytorch import ToTensorV2
        return A.Compose([
            A.ToGray(num_output_channels=1, p=1.0),
            A.Resize(size[0], size[1]),
            A.Normalize(mean=[0.485], std=[0.229]),
            ToTensorV2(),
        ])

    with pytest.raises(ValueError, match="ToGray"):
        lv.train(model=model,
                 augmentation_fn=togray_pipeline,
                 coarse_prior=True,
                 **_train_kwargs(img_dir, mask_dir))


def test_legacy_import_paths():
    """Шимы на старых путях импорта продолжают работать (обратная совместимость)."""
    from lazyvision.ml.utils.model_channels import (
        get_model_in_channels as gmic_from_module,
    )
    from lazyvision.tasks.segmentation.augmentations import build_augmentations as build_from_shim
    from lazyvision.tasks.segmentation.augmentations import resolve_augmentation as resolve_from_shim

    assert gmic_from_module is get_model_in_channels
    assert resolve_from_shim is resolve_augmentation
    assert callable(build_from_shim)
