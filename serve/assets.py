"""Download a pinned release at build time. Fail closed on missing or changed files."""
import argparse
import json
import os
from pathlib import Path
from urllib.request import urlopen
import shutil

from .runtime import file_digest, ASSETS

ROOT = Path(__file__).resolve().parent
DEFAULT = ROOT.parent / "models" / "serve"
RELEASE = "https://github.com/Ryvey/scam-text-detector/releases/download/inference-v1"


def prepare(folder=DEFAULT, download=False):
    manifest = json.loads((ROOT / "manifest.json").read_text(encoding="utf-8"))
    if set(manifest) != ASSETS:
        raise RuntimeError("The inference manifest is incomplete")
    if download:
        folder.mkdir(exist_ok=True, parents=True)
    for name, expected in manifest.items():
        target = folder / name
        if target.is_file() and file_digest(target) == expected:
            continue
        if not download:
            raise RuntimeError(f"Missing or invalid model asset: {name}")
        temp = target.with_suffix(".part")
        try:
            with urlopen(f"{RELEASE}/{name}", timeout=180) as response, temp.open("wb") as out:
                shutil.copyfileobj(response, out, 1024 * 1024)
            if file_digest(temp) != expected:
                raise RuntimeError(f"Unexpected model digest for {name}")
            os.replace(temp, target)
            print("Verified", name, flush=True)
        finally:
            temp.unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--folder", type=Path, default=DEFAULT)
    options = parser.parse_args()
    prepare(options.folder, options.download)
