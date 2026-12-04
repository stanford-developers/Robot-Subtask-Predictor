"""Use an ignored run directory by default for inputs and generated artifacts."""

from importlib.util import find_spec
import os
from pathlib import Path


WORK = Path(os.environ.get("ROBOCASA_ANALYSIS_DIR", "runs/robocasa-analysis")).expanduser().resolve()
BOWL = WORK / "bowl"
AWS = WORK / "aws"
OUTPUT = WORK / "results"


def robocasa_assets():
    package = find_spec("robocasa")
    if package is None or package.origin is None:
        return None
    return Path(package.origin).parent / "models" / "assets"
