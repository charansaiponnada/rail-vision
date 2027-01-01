"""Download the small openly licensed files this project uses.

Fetches the detector weights and the cab-view clip listed in configs/downloads.yaml, about 70 MB
in total. OSDaR23 is not included because its server requires a person to use a browser.
"""

import hashlib
import json
import urllib.parse
import urllib.request
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
HEADERS = {"User-Agent": "railvision-research/0.1"}


def commons_url(title: str) -> str:
    """Look up the original file address of a Wikimedia Commons file."""
    query = urllib.parse.urlencode(
        {
            "action": "query",
            "format": "json",
            "titles": f"File:{title}",
            "prop": "imageinfo",
            "iiprop": "url",
        }
    )
    request = urllib.request.Request(
        f"https://commons.wikimedia.org/w/api.php?{query}", headers=HEADERS
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        pages = json.load(response)["query"]["pages"]
    return next(iter(pages.values()))["imageinfo"][0]["url"]


def fetch(url: str, target: Path, sha256: str | None) -> None:
    """Download to a temporary name first, so an interrupted run never leaves a broken file."""
    if target.exists():
        print(f"already present: {target.relative_to(ROOT)}")
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_suffix(target.suffix + ".part")
    digest = hashlib.sha256()
    request = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(request, timeout=60) as response, partial.open("wb") as file:
        while block := response.read(1 << 20):
            digest.update(block)
            file.write(block)
    if sha256 and digest.hexdigest() != sha256:
        partial.unlink()
        raise SystemExit(f"{target.name}: checksum {digest.hexdigest()} does not match")
    partial.replace(target)
    print(f"{target.relative_to(ROOT)}  {target.stat().st_size / 1e6:.1f} MB  {digest.hexdigest()}")


def main() -> None:
    config = yaml.safe_load((ROOT / "configs/downloads.yaml").read_text(encoding="utf-8"))
    for item in config["files"]:
        url = item.get("url") or commons_url(item["commons_title"])
        fetch(url, ROOT / item["path"], item.get("sha256"))


if __name__ == "__main__":
    main()
