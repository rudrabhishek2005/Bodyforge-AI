"""Download and inspect UI-PRMD segmented 3D skeleton dataset (Zenodo record 23104965)."""

from __future__ import annotations

import shutil
import urllib.request
import zipfile
from pathlib import Path

OUT_DIR = Path(__file__).resolve().parent / "data" / "ui_prmd"
OUT_DIR.mkdir(parents=True, exist_ok=True)

ARCHIVES = {
    "Segmented_Movements.zip": "https://zenodo.org/api/records/23104965/files/Segmented%20Movements.zip/content",
    "Incorrect_Segmented_Movements.zip": "https://zenodo.org/api/records/23104965/files/Incorrect%20Segmented%20Movements.zip/content",
}


def download_and_extract() -> None:
    for fname, url in ARCHIVES.items():
        zpath = OUT_DIR / fname
        if not zpath.exists() or zpath.stat().st_size < 10_000_000:
            tmp = zpath.with_suffix(".tmp")
            print(f"Downloading {fname}...", flush=True)
            req = urllib.request.Request(url, headers={"User-Agent": "BodyForge/1.0"})
            with urllib.request.urlopen(req, timeout=180) as resp, tmp.open("wb") as out:
                shutil.copyfileobj(resp, out, length=1024 * 1024)
            tmp.replace(zpath)
            print(f"  Saved {fname}: {zpath.stat().st_size / 1e6:.1f} MB", flush=True)
        else:
            print(f"Already downloaded {fname}: {zpath.stat().st_size / 1e6:.1f} MB", flush=True)

        tag = "correct" if fname.startswith("Segmented") else "incorrect"
        target_dir = OUT_DIR / tag
        if not target_dir.exists() or not any(target_dir.rglob("*.txt")):
            print(f"Extracting {fname} -> {target_dir}...", flush=True)
            target_dir.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(zpath) as zf:
                zf.extractall(target_dir)

    for tag in ("correct", "incorrect"):
        txts = list((OUT_DIR / tag).rglob("*.txt"))
        kinect = [p for p in txts if "kinect" in str(p).lower()]
        vicon = [p for p in txts if "vicon" in str(p).lower()]
        print(f"{tag:10s}: total={len(txts)} | kinect={len(kinect)} | vicon={len(vicon)}", flush=True)


if __name__ == "__main__":
    download_and_extract()
