"""Шим: ``get_model_in_channels`` переехал в ``lazyvision.ml.channels``.

Модуль сохранён для обратной совместимости импортов
(``lazyvision.ml.utils`` / ``lazyvision.ml.utils.model_channels``);
канальный контракт теперь описан в ``lazyvision/ml/channels.py``.
"""
from lazyvision.ml.channels import get_model_in_channels  # noqa: F401

__all__ = ["get_model_in_channels"]
