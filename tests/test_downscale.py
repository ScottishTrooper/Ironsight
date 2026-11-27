import functools
import http.server
import shutil
import subprocess
import sys
import threading
from pathlib import Path

import numpy as np

from ironsight.data import SpeedPlusDataset

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def _run(script, *args):
    subprocess.run([sys.executable, str(SCRIPTS / script), *map(str, args)], check=True)


def _check_half(full_root, half_root):
    full = SpeedPlusDataset(full_root, "synthetic", "train", train=False)
    half = SpeedPlusDataset(half_root, "synthetic", "train", train=False)
    assert len(full) == len(half)
    assert half.image(0).shape == (full.image(0).shape[0] // 2, full.image(0).shape[1] // 2)
    # same pose labels, scaled camera -> projected keypoints scale by ~0.5
    assert np.allclose((full.keypoints_2d(0) + 0.5) * 0.5 - 0.5, half.keypoints_2d(0), atol=1e-6)
    assert (half_root / "lightbox" / "test.json").exists()


def test_downscale_from_folder(fake_root, tmp_path):
    _run("downscale_speedplus.py", "--src", fake_root, "--dst", tmp_path / "half", "--workers", "1")
    _check_half(fake_root, tmp_path / "half")


def test_downscale_straight_from_zip(fake_root, tmp_path):
    # archive with a top-level folder, like the real speedplusv2.zip
    staged = tmp_path / "stage" / "speedplusv2"
    shutil.copytree(fake_root, staged)
    zpath = Path(shutil.make_archive(str(tmp_path / "speedplusv2"), "zip", tmp_path / "stage"))
    _run("downscale_speedplus.py", "--src", zpath, "--dst", tmp_path / "half", "--workers", "2")
    _check_half(fake_root, tmp_path / "half")


def test_fetch_downloads_and_verifies(fake_root, tmp_path):
    staged = tmp_path / "srv" / "speedplusv2"
    shutil.copytree(fake_root, staged)
    shutil.make_archive(str(tmp_path / "srv" / "speedplusv2"), "zip", tmp_path / "srv", "speedplusv2")
    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(tmp_path / "srv"))
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        url = f"http://127.0.0.1:{srv.server_port}/speedplusv2.zip"
        dest = tmp_path / "dl" / "speedplusv2.zip"
        dest.parent.mkdir(parents=True)
        # leftover partial file from an "interrupted" run; this server ignores Range -> must restart cleanly
        dest.with_suffix(".zip.part").write_bytes(b"garbage-partial-bytes")
        _run("fetch_speedplus.py", "--dest", dest, "--url", url)
        assert dest.exists() and not dest.with_suffix(".zip.part").exists()
        sys.path.insert(0, str(SCRIPTS))
        from fetch_speedplus import has_lab_labels
        assert has_lab_labels(dest)  # fake lab domains carry labels
    finally:
        srv.shutdown()
