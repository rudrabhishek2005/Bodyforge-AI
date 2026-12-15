"""Download and verify the Mendeley v3 Multi-View Fitness Video Dataset and MediaPipe Pose model."""

from __future__ import annotations

import hashlib
import json
import socket
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from zipfile import ZipFile

DATASET_URL = (
    "https://prod-dcd-datasets-public-files-eu-west-1.s3.eu-west-1.amazonaws.com/"
    "17882996-ee32-4d0c-b53b-bcaa7a5f8bb3"
)
EXPECTED_BYTES = 3_113_452_092
EXPECTED_SHA256 = "6d927246dbd2ed8a314b41201c94ebdcbd1b4abec0851d1ca39f82afda8a5eed"

POSE_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
    "pose_landmarker_full/float16/1/pose_landmarker_full.task"
)
POSE_MODEL_BYTES = 9_398_198

_DNS_CACHE: dict[str, str] = {}
_ORIG_GETADDRINFO = socket.getaddrinfo


def _doh_resolve(host: str) -> str | None:
    if host in _DNS_CACHE:
        return _DNS_CACHE[host]
    try:
        req = urllib.request.Request(
            f"https://1.1.1.1/dns-query?name={host}&type=A",
            headers={"Accept": "application/dns-json"},
        )
        with urllib.request.urlopen(req, timeout=10) as resp:
            data = json.loads(resp.read())
        for ans in data.get("Answer", []):
            if ans.get("type") == 1:
                _DNS_CACHE[host] = ans["data"]
                return ans["data"]
    except Exception:
        return None
    return None


def _patched_getaddrinfo(host, port, family=0, type=0, proto=0, flags=0):
    try:
        return _ORIG_GETADDRINFO(host, port, family, type, proto, flags)
    except socket.gaierror:
        ip = _doh_resolve(str(host))
        if ip:
            return _ORIG_GETADDRINFO(ip, port, family, type, proto, flags)
        raise


socket.getaddrinfo = _patched_getaddrinfo


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            buf = f.read(8 * 1024 * 1024)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def _fetch_range(url: str, start: int, end: int) -> bytes:
    size = end - start + 1
    for attempt in range(10):
        try:
            req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}"})
            with urllib.request.urlopen(req, timeout=45) as resp:
                data = resp.read()
            if len(data) != size:
                raise IOError(f"Expected {size} bytes, got {len(data)}")
            return data
        except Exception as exc:
            wait = min(2 ** attempt, 15)
            print(f"  Chunk {start}-{end} retry {attempt + 1}/10 ({exc}); waiting {wait}s", flush=True)
            time.sleep(wait)
    raise RuntimeError(f"Failed downloading range {start}-{end}")


def download_resumable(url: str, dest: Path, expected_bytes: int, chunk_mb: int = 8, workers: int = 4) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size == expected_bytes:
        print(f"Already downloaded: {dest}")
        return
    part = dest.with_suffix(dest.suffix + ".part")
    if part.exists() and part.stat().st_size > expected_bytes:
        part.unlink()
    block = chunk_mb * 1024 * 1024
    start = part.stat().st_size if part.exists() else 0
    print(f"Downloading {dest.name} from byte {start}/{expected_bytes} ({expected_bytes / 1e9:.2f} GB)...", flush=True)
    t0 = time.time()
    # Batch parallel range requests in waves of `workers` chunks and write sequentially
    with ThreadPoolExecutor(max_workers=workers) as pool:
        while start < expected_bytes:
            ranges = []
            cur = start
            for _ in range(workers):
                if cur >= expected_bytes:
                    break
                end = min(cur + block, expected_bytes) - 1
                ranges.append((cur, end))
                cur = end + 1
            futures = [pool.submit(_fetch_range, url, s, e) for s, e in ranges]
            with part.open("ab") as f:
                for fut in futures:
                    data = fut.result()
                    f.write(data)
                    start += len(data)
            elapsed = max(time.time() - t0, 1e-3)
            pct = 100.0 * start / expected_bytes
            mb_s = (start / 1e6) / elapsed
            print(f"  {pct:5.1f}% ({start / 1e6:7.1f} / {expected_bytes / 1e6:.1f} MB) | {mb_s:.2f} MB/s", flush=True)
    part.replace(dest)


def ensure_dataset(data_dir: Path, saved_models_dir: Path) -> tuple[Path, Path]:
    archive = data_dir / "Dataset Exercise-wise.zip"
    if archive.exists():
        if archive.stat().st_size == EXPECTED_BYTES and sha256_file(archive) == EXPECTED_SHA256:
            print("Verified existing archive:", archive)
        else:
            print("Existing archive invalid/incomplete; redownloading...")
            if archive.stat().st_size != EXPECTED_BYTES:
                archive.unlink()
            download_resumable(DATASET_URL, archive, EXPECTED_BYTES)
    else:
        download_resumable(DATASET_URL, archive, EXPECTED_BYTES)

    actual_sha = sha256_file(archive)
    if actual_sha != EXPECTED_SHA256:
        raise RuntimeError(f"Archive SHA-256 mismatch: {actual_sha} != {EXPECTED_SHA256}")

    with ZipFile(archive) as z:
        total_mp4 = sum(1 for n in z.namelist() if n.lower().endswith(".mp4"))
    print(f"Verified Mendeley v3 archive ({total_mp4} mp4 files, SHA-256 OK)")

    pose_model = saved_models_dir / "pose_landmarker_full.task"
    if not pose_model.exists() or pose_model.stat().st_size != POSE_MODEL_BYTES:
        download_resumable(POSE_MODEL_URL, pose_model, POSE_MODEL_BYTES, chunk_mb=4, workers=2)
    print("Verified MediaPipe Pose model:", pose_model, pose_model.stat().st_size)
    return archive, pose_model


if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    ensure_dataset(root / "data", root / "saved_models")
