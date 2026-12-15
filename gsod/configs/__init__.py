"""Configuration: base config and dataset profiles."""

from gsod.configs.base import BaseConfig, LossConfig, latest_run_dir
from gsod.configs.datasets import (
    DATASETS,
    Clevr567Config,
    KitchenMatteConfig,
    KitchenShinyConfig,
    RoomChairConfig,
    RoomDiverseConfig,
    RoomTextureConfig,
    config_for,
    run_config,
    split_root,
)

__all__ = [
    "BaseConfig",
    "LossConfig",
    "DATASETS",
    "Clevr567Config",
    "RoomChairConfig",
    "RoomDiverseConfig",
    "RoomTextureConfig",
    "KitchenMatteConfig",
    "KitchenShinyConfig",
    "config_for",
    "run_config",
    "split_root",
    "latest_run_dir",
]
