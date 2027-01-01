import concurrent.futures
import io
import json
import struct
import time
import urllib.request
import zlib
from math import gcd
from pathlib import Path

import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly

ROOT = Path(__file__).resolve().parents[1]
URL = "https://web.eecs.umich.edu/~ahowens/vis/vis-data.zip"
RATE = 16000
N = 8192
CLASSES = ["metal", "wood", "cloth"]


def member(d):
    start = d["offset"]
    total = d["size"] + 512
    req = urllib.request.Request(
        URL, headers={"Range": f"bytes={start}-{start + total - 1}"}
    )
    with urllib.request.urlopen(req, timeout=80) as r:
        if r.status != 206 or not r.headers.get("Content-Range", "").startswith(
            f"bytes {start}-"
        ):
            raise OSError("Expected partial ZIP response. Use bundled clips instead.")
        data = r.read(total)
    assert data[:4] == b"PK\x03\x04"
    offset = 30 + sum(struct.unpack_from("<HH", data, 26))
    raw = zlib.decompress(data[offset : offset + d["size"]], -15)
    if zlib.crc32(raw) != d["crc"]:
        raise OSError("Archive member checksum mismatch")
    return raw


def process(d, cache):
    path = cache / (d["id"] + ".npz")
    if path.exists():
        return
    for attempt in range(3):
        try:
            raw = member(d)
            break
        except Exception:
            if attempt == 2:
                raise
            time.sleep(2**attempt)
    sr, x = wavfile.read(io.BytesIO(raw))
    x = x.astype(float)
    if x.ndim == 2:
        x = x.mean(1)
    g = gcd(sr, RATE)
    x = resample_poly(x, RATE // g, sr // g)
    clips = []
    times = []
    for t in sorted(d["times"]):
        if times and t - times[-1] < N / RATE:
            continue
        p = round(t * RATE)
        if p < 1200 or p + N + 900 > len(x):
            continue

        peak = p - 800 + int(abs(x[p - 800 : p + 800]).argmax())
        y = x[peak - 320 : peak - 320 + N].copy()
        y -= y.mean()
        if abs(y).max() < 1e-8:
            continue
        y[-320:] *= np.linspace(1, 0, 320)
        y[:40] *= np.linspace(0, 1, 40)
        clips.append(np.round(y / abs(y).max() * 30000).astype("int16"))
        times.append(t)
    if not clips:
        raise ValueError("No valid events in " + d["id"])
    np.savez_compressed(path, x=np.stack(clips), time=times)


def prepare(cache=ROOT / "cache", workers=4):
    cache = Path(cache)
    cache.mkdir(exist_ok=True, parents=True)
    records = json.loads((ROOT / "manifest.json").read_text())
    with concurrent.futures.ThreadPoolExecutor(workers) as pool:
        jobs = {pool.submit(process, d, cache): d for d in records}
        for i, j in enumerate(concurrent.futures.as_completed(jobs)):
            j.result()
            if i % 10 == 0:
                print(i + 1, "of", len(records), flush=True)
    chunks = []
    for d in records:
        with np.load(cache / (d["id"] + ".npz")) as file:
            chunks.extend(
                (x, CLASSES.index(d["label"]), d["split"], d["id"], t)
                for x, t in zip(file["x"], file["time"])
            )
    np.savez_compressed(
        ROOT / "clips.npz",
        **dict(
            zip(["x", "y", "split", "source", "time"], map(np.asarray, zip(*chunks)))
        ),
    )


def load():
    with np.load(ROOT / "clips.npz") as data:
        x = data["x"].astype("float32") / 30000
        tr = data["split"] == "train"
        assert not set(data["source"][tr]) & set(data["source"][~tr])
        return x, data["y"], tr, data["source"]


if __name__ == "__main__":
    prepare()
