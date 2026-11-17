"""Download rank archives of featurecat/go-dataset (Fox games) for `build-external`.

    python scripts/download_fox.py --ranks 1k 1d 2d 3d 4d 5d 6d --out data/external/fox

Each rank folder of https://github.com/featurecat/go-dataset holds one or more
7z archives, the large ones split into 100 MB volumes (``3d.7z.001``,
``3d.7z.002``, ...). Files already on disk with the right size are skipped, so
an interrupted download can simply be rerun. Compressed sizes (GB): 1k 0.41,
1d 0.60, 2d 0.76, 3d 0.91, 4d 0.59, 5d 0.39, 6d 0.17; all 28 folders 10.6.

The GitHub API allows 60 unauthenticated requests an hour, one per rank here;
set ``GITHUB_TOKEN`` to lift that.
"""

from __future__ import annotations

import argparse
import json
import os
import urllib.request
from pathlib import Path

API = "https://api.github.com/repos/featurecat/go-dataset/contents/{rank}"
RANKS = [f"{k}k" for k in range(18, 0, -1)] + [f"{d}d" for d in range(1, 10)] + ["Pro"]


def _request(url: str) -> urllib.request.Request:
    headers = {"User-Agent": "gowho-download"}
    token = os.environ.get("GITHUB_TOKEN")
    if token and url.startswith("https://api.github.com/"):
        headers["Authorization"] = f"Bearer {token}"
    return urllib.request.Request(url, headers=headers)


def list_files(rank: str) -> list[dict]:
    with urllib.request.urlopen(_request(API.format(rank=rank)), timeout=60) as response:
        entries = json.load(response)
    return [e for e in entries if e["type"] == "file"]


def download(url: str, dest: Path, size: int) -> None:
    if dest.exists() and dest.stat().st_size == size:
        print(f"  {dest.name}: already there")
        return
    part = dest.with_name(dest.name + ".part")
    with urllib.request.urlopen(_request(url), timeout=120) as response, part.open("wb") as fh:
        while chunk := response.read(1 << 20):
            fh.write(chunk)
    if part.stat().st_size != size:
        raise SystemExit(f"{dest.name}: got {part.stat().st_size} bytes, expected {size}")
    part.replace(dest)
    print(f"  {dest.name}: {size / 1e6:.0f} MB")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--ranks", nargs="+", required=True, choices=RANKS, metavar="RANK")
    ap.add_argument("--out", type=Path, default=Path("data/external/fox"))
    args = ap.parse_args()
    for rank in args.ranks:
        folder = args.out / rank
        folder.mkdir(parents=True, exist_ok=True)
        files = list_files(rank)
        print(f"{rank}: {len(files)} files, {sum(f['size'] for f in files) / 1e9:.2f} GB")
        for entry in files:
            download(entry["download_url"], folder / entry["name"], entry["size"])


if __name__ == "__main__":
    main()
