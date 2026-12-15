"""Fetch real stratified target clips directly from Mendeley v3 ZIP on S3 via parallel HTTP Range + Keep-Alive."""

from __future__ import annotations

import http.client
import json
import re
import socket
import struct
import threading
import time
import zlib
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

HOST = "prod-dcd-datasets-public-files-eu-west-1.s3.eu-west-1.amazonaws.com"
PATH = "/17882996-ee32-4d0c-b53b-bcaa7a5f8bb3"
TOTAL_BYTES = 3_113_452_092

NAMES = {"squat": "bodyweight-squat", "push_up": "push-up", "bicep_curl": "biceps-curl"}
PATTERN = re.compile(r"(subject_[0-9]+)_(squat|push_up|bicep_curl|bicep)_(good|bad)_(front|side|diagonal)\.mp4", re.I)

_ORIG_GAI = socket.getaddrinfo
_IP_CACHE: dict[str, str] = {}
_TLS = threading.local()


def _gai_with_fallback(host, port, family=0, type=0, proto=0, flags=0):
    try:
        res = _ORIG_GAI(host, port, family, type, proto, flags)
        if res and str(host) == HOST:
            _IP_CACHE[HOST] = res[0][4][0]
        return res
    except socket.gaierror:
        ip = _IP_CACHE.get(str(host), "3.5.99.236")
        return _ORIG_GAI(ip, port, family, type, proto, flags)


socket.getaddrinfo = _gai_with_fallback


class KeepAliveS3:
    def __init__(self) -> None:
        self.conn: http.client.HTTPSConnection | None = None

    def _connect(self) -> http.client.HTTPSConnection:
        if self.conn is None:
            self.conn = http.client.HTTPSConnection(HOST, 443, timeout=90)
        return self.conn

    def fetch_range(self, start: int, end: int) -> bytes:
        for attempt in range(8):
            try:
                conn = self._connect()
                conn.request("GET", PATH, headers={"Range": f"bytes={start}-{end}", "Connection": "keep-alive"})
                resp = conn.getresponse()
                data = resp.read()
                if resp.status not in (200, 206):
                    raise IOError(f"HTTP {resp.status}")
                return data
            except Exception as exc:
                if self.conn is not None:
                    try:
                        self.conn.close()
                    except Exception:
                        pass
                    self.conn = None
                time.sleep(min(1.5 * (attempt + 1), 8.0))
        raise RuntimeError(f"Failed fetching range {start}-{end}")

    def close(self) -> None:
        if self.conn is not None:
            try:
                self.conn.close()
            except Exception:
                pass
            self.conn = None


def _thread_client() -> KeepAliveS3:
    if not hasattr(_TLS, "client"):
        _TLS.client = KeepAliveS3()
    return _TLS.client


def parse_target_catalog(client: KeepAliveS3) -> pd.DataFrame:
    tail_start = TOTAL_BYTES - 262144
    tail = client.fetch_range(tail_start, TOTAL_BYTES - 1)
    eocd = tail.rfind(b"PK\x05\x06")
    cd_size, cd_offset = struct.unpack("<II", tail[eocd + 12 : eocd + 20])
    if cd_offset >= tail_start:
        cd_bytes = tail[cd_offset - tail_start : cd_offset - tail_start + cd_size]
    else:
        cd_bytes = client.fetch_range(cd_offset, cd_offset + cd_size - 1)

    pos = 0
    rows = []
    while pos < len(cd_bytes):
        if cd_bytes[pos : pos + 4] != b"PK\x01\x02":
            break
        hdr = struct.unpack("<4sHHHHHHIIIHHHHHII", cd_bytes[pos : pos + 46])
        method, crc, comp_sz, uncomp_sz, fn_len, ex_len, cm_len, rel_off = (
            hdr[3], hdr[7], hdr[8], hdr[9], hdr[10], hdr[11], hdr[12], hdr[16]
        )
        fn = cd_bytes[pos + 46 : pos + 46 + fn_len].decode("utf-8", errors="replace")
        pos += 46 + fn_len + ex_len + cm_len
        parts = Path(fn).parts
        if len(parts) < 4 or parts[-4] not in NAMES or not fn.lower().endswith(".mp4"):
            continue
        m = PATTERN.fullmatch(parts[-1])
        if not m:
            continue
        person, ex, lbl, view = m.groups()
        ex_norm = "bicep_curl" if ex == "bicep" else ex
        rows.append({
            "clip_id": Path(fn).stem,
            "participant": person,
            "exercise": NAMES[ex_norm],
            "label": "good" if lbl.lower() == "good" else "incorrect",
            "view": view.lower(),
            "member": fn,
            "method": method,
            "crc": crc,
            "comp_size": comp_sz,
            "uncomp_size": uncomp_sz,
            "fingerprint": f"{uncomp_sz}:{crc:08x}",
            "local_header_offset": rel_off,
        })
    df = pd.DataFrame(rows).sort_values("clip_id").reset_index(drop=True)
    df["duplicate_excluded"] = df["fingerprint"].duplicated(keep=False)
    return df


def extract_zip_member(client: KeepAliveS3, row: dict, out_path: Path) -> bool:
    if out_path.exists() and out_path.stat().st_size == int(row["uncomp_size"]):
        return False
    off = int(row["local_header_offset"])
    comp_sz = int(row["comp_size"])
    method = int(row["method"])
    blob = client.fetch_range(off, off + 30 + 256 + comp_sz - 1)
    if blob[:4] != b"PK\x03\x04":
        raise ValueError(f"Bad local header for {row['clip_id']}")
    fn_len, ex_len = struct.unpack("<HH", blob[26:30])
    data_start = 30 + fn_len + ex_len
    comp_data = blob[data_start : data_start + comp_sz]
    if method == 0:
        raw = comp_data
    elif method == 8:
        raw = zlib.decompress(comp_data, -zlib.MAX_WBITS)
    else:
        raise ValueError(f"Unsupported ZIP method {method}")
    if (zlib.crc32(raw) & 0xFFFFFFFF) != int(row["crc"]):
        raise ValueError(f"CRC mismatch for {row['clip_id']}")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".tmp")
    tmp.write_bytes(raw)
    tmp.replace(out_path)
    return True


def fetch_stratified_clips(
    out_dir: Path,
    max_per_stratum: int = 10,
    max_total_mb: float = 280.0,
    workers: int = 6,
) -> pd.DataFrame:
    out_dir.mkdir(parents=True, exist_ok=True)
    catalog_path = out_dir.parent / "mendeley_catalog.csv"
    if catalog_path.exists():
        df = pd.read_csv(catalog_path)
    else:
        c = KeepAliveS3()
        try:
            df = parse_target_catalog(c)
            df.to_csv(catalog_path, index=False)
        finally:
            c.close()

    clean = df.loc[~df["duplicate_excluded"]].copy()
    selected = []
    for (_ex, _lbl, _vw), grp in clean.groupby(["exercise", "label", "view"], sort=True):
        selected.append(grp.sort_values("comp_size").head(max_per_stratum))
    sub = pd.concat(selected, ignore_index=True).sort_values("comp_size")

    # Enforce total MB cap while keeping balance across exercises
    chosen_rows = []
    tot_mb = 0.0
    for _, row in sub.iterrows():
        sz_mb = float(row["comp_size"]) / 1e6
        dest = out_dir / row["exercise"] / f"{row['clip_id']}.mp4"
        already = dest.exists() and dest.stat().st_size == int(row["uncomp_size"])
        if already or tot_mb + sz_mb <= max_total_mb:
            chosen_rows.append({**row.to_dict(), "local_path": str(dest)})
            if not already:
                tot_mb += sz_mb

    print(f"Downloading up to {len(chosen_rows)} stratified clips ({tot_mb:.1f} MB remaining) with {workers} workers...", flush=True)

    def _job(r: dict):
        dest = Path(r["local_path"])
        t0 = time.time()
        fresh = extract_zip_member(_thread_client(), r, dest)
        return r["clip_id"], r["comp_size"], time.time() - t0, fresh, r

    done_rows = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = [pool.submit(_job, r) for r in chosen_rows]
        for idx, fut in enumerate(as_completed(futs), 1):
            try:
                cid, csz, dt, fresh, r = fut.result()
                done_rows.append(r)
                if fresh or idx % 20 == 0:
                    print(f"  [{idx}/{len(chosen_rows)}] {cid}.mp4 ({csz/1e3:.0f} KB in {dt:.1f}s)", flush=True)
            except Exception as exc:
                print(f"  [warn] clip failed: {exc}", flush=True)

    res = pd.DataFrame(done_rows).sort_values("clip_id").reset_index(drop=True)
    res.to_csv(out_dir.parent / "downloaded_clips_manifest.csv", index=False)
    return res


if __name__ == "__main__":
    base = Path(__file__).resolve().parent / "data"
    df = fetch_stratified_clips(base / "clips", max_per_stratum=999, max_total_mb=1500.0, workers=8)
    print("Ready stratified clips:", len(df))
    print(df.groupby(["exercise", "label"]).size())
