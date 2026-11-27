"""Download SPEED+ (resumable) for use inside a Kaggle/Colab notebook.

    python scripts/fetch_speedplus.py --dest /kaggle/tmp/speedplusv2.zip
    python scripts/fetch_speedplus.py --dest /kaggle/tmp/speedplusv2.zip --url "<direct link>"

Without --url it tries the standard Stanford Digital Repository file
addresses for item wv398fc4383 (the 2023 version that includes lightbox and
sunlamp labels). If none works, open https://purl.stanford.edu/wv398fc4383 in
a browser, right-click the speedplusv2.zip download button, copy the link,
and pass it with --url.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

CANDIDATES = [
    "https://stacks.stanford.edu/file/druid:wv398fc4383/speedplusv2.zip",
    "https://stacks.stanford.edu/file/wv398fc4383/speedplusv2.zip",
]
CHUNK = 8 * 1024 * 1024


def _remote_size(url: str, timeout: float = 30) -> int | None:
    req = urllib.request.Request(url, method="HEAD")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        n = r.headers.get("Content-Length")
        return int(n) if n else None


def download(url: str, dest: Path, retries: int = 20, timeout: float = 60) -> Path:
    """Stream to `dest`, resuming with HTTP Range after any interruption."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")
    total = None
    try:
        total = _remote_size(url, timeout)
    except Exception:
        pass
    for attempt in range(retries):
        have = part.stat().st_size if part.exists() else 0
        if total and have >= total:
            break
        req = urllib.request.Request(url, headers={"Range": f"bytes={have}-"} if have else {})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                if have and r.status != 206:  # server ignored Range: start over
                    have = 0
                    part.unlink(missing_ok=True)
                mode = "ab" if have else "wb"
                with open(part, mode) as f:
                    t0, done = time.time(), 0
                    while True:
                        buf = r.read(CHUNK)
                        if not buf:
                            break
                        f.write(buf)
                        done += len(buf)
                        if total and done % (CHUNK * 64) < CHUNK:
                            got = have + done
                            rate = done / max(time.time() - t0, 1e-6) / 1e6
                            print(f"  {got / 1e9:6.2f} / {total / 1e9:.2f} GB  ({rate:5.1f} MB/s)", flush=True)
            if total is None or part.stat().st_size >= total:
                break
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as e:
            if isinstance(e, urllib.error.HTTPError) and e.code in (401, 403, 404):
                raise
            wait = min(60, 2 ** attempt)
            print(f"  interrupted ({e}); resuming in {wait}s [{attempt + 1}/{retries}]", flush=True)
            time.sleep(wait)
    else:
        raise RuntimeError("download did not complete")
    os.replace(part, dest)
    return dest


def verify_zip(path: Path) -> list[str]:
    with zipfile.ZipFile(path) as z:
        names = z.namelist()
    if not any(n.endswith("camera.json") for n in names):
        raise ValueError(f"{path} has no camera.json: not a SPEED+ archive")
    return names


def has_lab_labels(path: Path) -> bool:
    """True if lightbox/test.json contains pose labels (2023 release)."""
    import json
    with zipfile.ZipFile(path) as z:
        cand = [n for n in z.namelist() if n.endswith("lightbox/test.json")]
        if not cand:
            return False
        labels = json.loads(z.read(cand[0]))
    return bool(labels) and "q_vbs2tango_true" in labels[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dest", default="/kaggle/tmp/speedplusv2.zip")
    ap.add_argument("--url", default=None)
    a = ap.parse_args()
    dest = Path(a.dest)
    if dest.exists():
        print(f"already downloaded: {dest}")
    else:
        urls = [a.url] if a.url else CANDIDATES
        last = None
        for u in urls:
            print(f"trying {u}")
            try:
                download(u, dest)
                break
            except Exception as e:  # noqa: BLE001
                last = e
                print(f"  failed: {e}")
        else:
            sys.exit(f"\nNo working link ({last}).\nOpen https://purl.stanford.edu/wv398fc4383, copy the "
                     f"download link of speedplusv2.zip, and rerun with --url \"<link>\".")
    names = verify_zip(dest)
    print(f"ok: {dest} ({dest.stat().st_size / 1e9:.2f} GB, {len(names)} files)")
    print("lab-domain labels present:", has_lab_labels(dest))


if __name__ == "__main__":
    main()
