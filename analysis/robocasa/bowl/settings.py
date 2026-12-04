"""Shared bowl study paths and frozen inputs."""

import os
from pathlib import Path

from ..paths import BOWL as ROOT, robocasa_assets


HERE = Path(__file__).resolve().parent
COHORT = HERE / "study-cohort.json"
CHECKPOINTS = HERE / "checkpoints.json"
ASSET_CACHE = ROOT / "assets"
PACKAGE_ASSETS = robocasa_assets()
BASE_ASSETS = Path(os.environ.get("ROBOCASA_ASSET_ROOT", PACKAGE_ASSETS or ASSET_CACHE)).expanduser()
BOWL_MODEL = "objects/objaverse/bowl/bowl_0/model.xml"


def find_asset(name):
    for root in (ASSET_CACHE, BASE_ASSETS):
        path = root / name
        if path.is_file():
            return path
    return ASSET_CACHE / name
