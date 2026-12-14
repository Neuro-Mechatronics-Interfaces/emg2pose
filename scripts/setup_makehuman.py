"""Fetch and verify the optional CC0 MakeHuman graphical assets outside Git."""

import hashlib
import json
from pathlib import Path
from urllib.request import urlopen


PROJECT = Path(__file__).resolve().parents[1]
MANIFEST = json.loads((PROJECT / "models/manifests/makehuman.json").read_text())
REVISION = MANIFEST["commit"]
ROOT = PROJECT.parent / "External_Resources" / f"makehuman-{REVISION[:8]}"


def resources(download=False):
    if download:
        ROOT.mkdir(exist_ok=True, parents=True)
    for relative, digest in MANIFEST["sha256"].items():
        path = ROOT / Path(relative).name
        missing = not path.is_file()
        if missing and download:
            url = f"https://raw.githubusercontent.com/makehumancommunity/makehuman/{REVISION}/{relative}"
            with urlopen(url, timeout=30) as response:
                data = response.read(4_000_000)
        elif missing:
            return None
        else:
            data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f"MakeHuman asset failed SHA-256 verification: {path}")
        if missing:
            path.write_bytes(data)
    return ROOT


if __name__ == "__main__":
    print(resources(download=True))
