"""Make a downscaled copy of SPEED+ (images + camera) for much faster training I/O.

Full-res images are 1920x1200; decoding them dominates training time on
Kaggle's 4 CPUs. Halving the resolution and scaling the camera matrix keeps
every label valid (poses are resolution-independent).

--src may be the extracted folder OR the downloaded speedplusv2.zip itself.
Reading straight from the zip avoids unpacking ~17 GB to disk.

    python scripts/downscale_speedplus.py --src /kaggle/tmp/speedplusv2.zip --dst /kaggle/tmp/sp_half
    python scripts/downscale_speedplus.py --src /data/speedplusv2 --dst /data/sp_half --factor 0.5
"""
from __future__ import annotations

import argparse
import json
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path, PurePosixPath

import cv2
import numpy as np

_ZIP = None  # per-worker handle


def _init_zip(path):
    global _ZIP
    _ZIP = zipfile.ZipFile(path)


def _read_bytes(src):
    if _ZIP is not None:
        return _ZIP.read(src)
    return Path(src).read_bytes()


def _one(args):
    src, dst, f = args
    img = cv2.imdecode(np.frombuffer(_read_bytes(src), np.uint8), cv2.IMREAD_GRAYSCALE)
    if img is None:
        return str(src)
    out = cv2.resize(img, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(dst), out, [cv2.IMWRITE_JPEG_QUALITY, 95])
    return None


class _Source:
    """Uniform view over an extracted folder or a .zip archive."""

    def __init__(self, src: Path):
        self.is_zip = src.suffix.lower() == ".zip"
        self.src = src
        if self.is_zip:
            self.z = zipfile.ZipFile(src)
            cams = [n for n in self.z.namelist() if n.endswith("camera.json")]
            if not cams:
                raise ValueError("camera.json not found in archive")
            self.prefix = str(PurePosixPath(min(cams, key=len)).parent)
            self.prefix = "" if self.prefix == "." else self.prefix + "/"
            self.names = set(self.z.namelist())

    def read_text(self, rel: str) -> str:
        if self.is_zip:
            return self.z.read(self.prefix + rel).decode()
        return (self.src / rel).read_text()

    def list(self, rel_dir: str, suffix: str):
        """Yield (key_for_reading, filename) for files directly in rel_dir."""
        if self.is_zip:
            base = self.prefix + rel_dir.rstrip("/") + "/"
            for n in sorted(self.names):
                if n.startswith(base) and n.endswith(suffix) and "/" not in n[len(base):]:
                    yield n, n[len(base):]
        else:
            d = self.src / rel_dir
            if d.exists():
                for p in sorted(d.glob(f"*{suffix}")):
                    yield str(p), p.name

    def has_dir(self, rel_dir: str) -> bool:
        if self.is_zip:
            base = self.prefix + rel_dir.rstrip("/") + "/"
            return any(n.startswith(base) for n in self.names)
        return (self.src / rel_dir).exists()


def scale_camera(cam: dict, f: float) -> dict:
    K = cam["cameraMatrix"]
    # pixel-center-consistent scaling of intrinsics
    K = [[K[0][0] * f, 0, (K[0][2] + 0.5) * f - 0.5], [0, K[1][1] * f, (K[1][2] + 0.5) * f - 0.5], [0, 0, 1]]
    cam = dict(cam, cameraMatrix=K, Nu=int(round(cam["Nu"] * f)), Nv=int(round(cam["Nv"] * f)))
    for k in ("fx", "fy"):  # SPEED+ stores these in metres (< 1): leave those untouched
        if k in cam and cam[k] > 1:
            cam[k] = cam[k] * f
    return cam


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="extracted folder or speedplusv2.zip")
    ap.add_argument("--dst", required=True)
    ap.add_argument("--factor", type=float, default=0.5)
    ap.add_argument("--domains", nargs="+", default=["synthetic", "lightbox", "sunlamp"])
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args(argv)
    src, dst, f = _Source(Path(a.src)), Path(a.dst), a.factor
    dst.mkdir(parents=True, exist_ok=True)
    (dst / "camera.json").write_text(json.dumps(scale_camera(json.loads(src.read_text("camera.json")), f), indent=2))

    jobs = []
    for d in a.domains:
        if not src.has_dir(d):
            continue
        (dst / d).mkdir(parents=True, exist_ok=True)
        for key, name in src.list(d, ".json"):
            (dst / d / name).write_text(src.read_text(f"{d}/{name}"))
        jobs += [(key, str(dst / d / "images" / name), f) for key, name in src.list(f"{d}/images", ".jpg")]

    init = (_init_zip, (str(src.src),)) if src.is_zip else (None, ())
    with ProcessPoolExecutor(a.workers, initializer=init[0], initargs=init[1]) as ex:
        bad = [r for r in ex.map(_one, jobs, chunksize=64) if r]
    print(f"done: {len(jobs) - len(bad)} images -> {dst}" + (f", {len(bad)} unreadable" if bad else ""))
    return len(jobs) - len(bad)


if __name__ == "__main__":
    main()
