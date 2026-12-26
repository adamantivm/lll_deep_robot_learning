"""The scripts here moved to shared/so101/. These shortcuts run them with --task lego_box."""

import runpy
import sys
from pathlib import Path


def run(name: str, *extra_args: str) -> None:
    script = Path(__file__).resolve().parents[1] / "so101" / name
    sys.argv = [str(script), *extra_args, *sys.argv[1:]]
    runpy.run_path(str(script), run_name="__main__")
