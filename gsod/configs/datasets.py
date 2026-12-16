"""Dataset profiles: data paths, slot count and schedule overrides."""

from __future__ import annotations

import json
from dataclasses import dataclass, field, replace
from pathlib import Path

from gsod.configs.base import BaseConfig, LossConfig


@dataclass
class Clevr567Config(BaseConfig):
    """CLEVR-567: 5-7 objects + the background."""

    dataset_mode: str = "clevr567"
    data_root: str = "data/clevr/clevr_567_train"
    test_root: str | None = "data/clevr/clevr_567_test"
    num_slots: int = 8


@dataclass
class RoomChairConfig(BaseConfig):
    """Room-Chair: 4 chairs + the background."""

    dataset_mode: str = "room_chair"
    data_root: str = "data/room_chair/room_chair_train"
    test_root: str | None = "data/room_chair/room_chair_test"
    num_slots: int = 5


@dataclass
class RoomDiverseConfig(BaseConfig):
    """Room-Diverse: 4 chairs + the background; 5x Room-Chair's scenes."""

    dataset_mode: str = "room_diverse"
    data_root: str = "data/room_diverse/room_diverse_train"
    test_root: str | None = "data/room_diverse/room_diverse_test"
    num_slots: int = 5
    input_size: int = 128
    loss: LossConfig = field(default_factory=lambda: LossConfig(adv=0.05, r1=1.0))  # GAN as uORF on Room-Diverse


@dataclass
class RoomTextureConfig(BaseConfig):
    """Room-Texture: up to 4 chairs on textured floors and walls + the background."""

    dataset_mode: str = "room_texture"
    data_root: str = "data/room_texture/room_texture_train"
    test_root: str | None = "data/room_texture/room_texture_test"
    num_slots: int = 5
    input_size: int = 128


@dataclass
class KitchenMatteConfig(BaseConfig):
    """Kitchen-Matte: real kitchen photos, matte tableware on a table + the background."""

    dataset_mode: str = "kitchen_matte"
    data_root: str = "data/kitchen_matte/kitchen_matte_train"
    test_root: str | None = "data/kitchen_matte/kitchen_matte_test"
    num_slots: int = 5
    input_size: int = 128


@dataclass
class KitchenShinyConfig(BaseConfig):
    """Kitchen-Shiny: as Kitchen-Matte, with shiny (specular) tableware."""

    dataset_mode: str = "kitchen_shiny"
    data_root: str = "data/kitchen_shiny/kitchen_shiny_train"
    test_root: str | None = "data/kitchen_shiny/kitchen_shiny_test"
    num_slots: int = 5
    input_size: int = 128


PROFILES: dict[str, type[BaseConfig]] = {
    profile.dataset_mode: profile
    for profile in (
        Clevr567Config,
        RoomChairConfig,
        RoomDiverseConfig,
        RoomTextureConfig,
        KitchenMatteConfig,
        KitchenShinyConfig,
    )
}
DATASETS = tuple(PROFILES)


def config_for(dataset_mode: str) -> BaseConfig:
    """The profile of a dataset."""
    try:
        return PROFILES[dataset_mode]()
    except KeyError:
        raise ValueError(f"dataset_mode must be one of {DATASETS}, got {dataset_mode!r}") from None


MODEL_FIELDS = (
    "input_size",
    "z_dim",
    "num_slots",
    "attn_iter",
    "gaussians_per_slot",
    "decoder_hidden_dim",
    "near",
)


def split_root(cfg: BaseConfig, split: str, override: str | None = None) -> str:
    """The data directory of a split: override if given, else the profile's test_root for test (if it has
    one), else its data_root."""
    return override or (cfg.test_root if split == "test" and cfg.test_root else cfg.data_root)


def run_config(cfg: BaseConfig, checkpoint: str | Path) -> BaseConfig:
    """cfg with the model fields of the run's config.json, if any."""
    path = Path(checkpoint) / "config.json"
    if not path.is_file():
        print(f"no {path}: building the model from the {cfg.dataset_mode} profile")
        return cfg
    saved = json.loads(path.read_text())
    return replace(cfg, **{k: saved[k] for k in MODEL_FIELDS if k in saved})
