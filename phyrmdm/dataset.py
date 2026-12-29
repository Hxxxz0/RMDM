"""Validate RadioMapSeer and pack it once into a few compact arrays.

python -m phyrmdm.dataset --raw RadioMapSeer.zip --out DIR
"""

import argparse
import hashlib
import io
import json
import shutil
import tempfile
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np
from PIL import Image

HERE = Path(__file__).parent
SPLITS = json.loads((HERE / "splits.json").read_text())
URL = "https://drive.usercontent.google.com/download?id=1_EHrS-Sp25nzmbJKbwnNVzbSR57jb6_8&export=download&confirm=t"
ARCHIVE_SHA256 = "c80672cea3b3693d4a0a57eefb36a1a7e3ef78e04a99e6842d5a96afb6cc072f"
VERSION = 2
N_MAPS = 700
N_TX = 80
SIDE = 256
REGIONS = 4  # blocks per side for the unbalanced sparse sampling


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(2**20), b""):
            h.update(block)
    return h.hexdigest()


def observations(m, t, epoch, seed, rate=None):
    """Sparse task measurement mask of map m, transmitter t.

    The map is divided into REGIONS x REGIONS blocks. Each block is sampled at its own
    rate between 1% and 10%, uniformly inside the block, so the measurements are
    unbalanced across the map. A given rate applies to every block.
    """
    if rate is not None and not 0 < rate <= 1:
        raise ValueError("Observation fraction must be in (0,1]")
    rng = np.random.default_rng([seed, m, epoch, t, 1])
    rates = rng.uniform(0.01, 0.1, (REGIONS, REGIONS)) if rate is None else None
    side = SIDE // REGIONS
    mask = np.zeros((SIDE, SIDE), dtype=np.uint8)
    for i in range(REGIONS):
        for j in range(REGIONS):
            count = round((rate if rates is None else rates[i, j]) * side * side)
            block = np.zeros(side * side, dtype=np.uint8)
            block[rng.choice(block.size, count, replace=False)] = 1
            mask[i * side : (i + 1) * side, j * side : (j + 1) * side] = block.reshape(side, side)
    return mask


def download(folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    dest = folder / "RadioMapSeer.zip"
    if dest.exists():
        return dest
    partial = dest.with_suffix(".part")
    offset = partial.stat().st_size if partial.exists() else 0
    if not offset or not zipfile.is_zipfile(partial):
        request = Request(URL, headers={"Range": f"bytes={offset}-"} if offset else {})
        with urlopen(request, timeout=180) as response:
            if "text/html" in response.headers.get("Content-Type", ""):
                raise ValueError("Drive returned an HTML page. Download the archive by hand.")
            append = response.status == 206
            if append and not response.headers.get("Content-Range", "").startswith(
                f"bytes {offset}-"
            ):
                raise ValueError("Unexpected download range")
            with partial.open("ab" if append else "wb") as f:
                shutil.copyfileobj(response, f, 2**20)
    if not zipfile.is_zipfile(partial):
        raise ValueError("Incomplete archive. Run the command again to resume.")
    if digest(partial) != ARCHIVE_SHA256:
        raise ValueError("Unexpected archive checksum. Verify the dataset version.")
    partial.replace(dest)
    return dest


class Source:
    """Read PNGs directly from the archive or an extracted data root."""

    def __init__(self, root):
        root = Path(root).resolve()
        if root.is_dir() and (root / "RadioMapSeer.zip").exists():
            root = root / "RadioMapSeer.zip"
        self.root = root
        self.archive = None
        if root.is_file():
            self.archive = zipfile.ZipFile(root)
            suffix = "png/buildings_complete/1.png"
            prefixes = [p[: -len(suffix)] for p in self.archive.namelist() if p.endswith(suffix)]
            if len(prefixes) != 1:
                raise ValueError(f"Expected one RadioMapSeer root in {root}")
            self.prefix = prefixes[0]
        elif (root / "RadioMapSeer").is_dir():
            self.root = root / "RadioMapSeer"

    def read(self, name):
        path = (
            io.BytesIO(self.archive.read(self.prefix + name)) if self.archive else self.root / name
        )
        with Image.open(path) as im:
            if im.size != (SIDE, SIDE):
                raise ValueError(f"{name} has shape {im.size}, expected 256x256")
            return np.asarray(im.convert("L"))

    def masks(self, m):
        return np.stack([self.read(f"png/{k}/{m}.png") > 0 for k in ("buildings_complete", "cars")])

    def tx(self, m, t):
        mask = self.read(f"png/antennas/{m}_{t}.png") > 0
        if not mask.any():
            raise ValueError(f"Empty transmitter at {m}_{t}")
        return mask

    def gain(self, m, t, cars):
        return self.read(f"gain/{'carsDPM' if cars else 'DPM'}/{m}_{t}.png")

    def close(self):
        if self.archive:
            self.archive.close()


def prepare(raw, out, workers=8):
    src = Source(raw)
    path = Path(out).resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(f"{path} exists")
    if sorted(i for group in SPLITS.values() for i in group) != list(range(1, N_MAPS + 1)):
        raise ValueError("Unexpected map ids")
    try:
        with tempfile.TemporaryDirectory(dir=path.parent, prefix=".pack-") as tmp:
            staged = Path(tmp)

            def array(name, *dims):
                return np.lib.format.open_memmap(
                    staged / (name + ".npy"), mode="w+", dtype=np.uint8, shape=(N_MAPS, *dims)
                )

            masks = array("masks", 2, SIDE, SIDE)
            tx = array("tx", N_TX, SIDE, SIDE // 8)
            clean = array("DPM", N_TX, SIDE, SIDE)
            cars = array("carsDPM", N_TX, SIDE, SIDE)

            def pack(m):
                masks[m - 1] = src.masks(m)
                for t in range(N_TX):
                    tx[m - 1, t] = np.packbits(src.tx(m, t), axis=1)
                    clean[m - 1, t] = src.gain(m, t, False)
                    cars[m - 1, t] = src.gain(m, t, True)
                return hashlib.sha256(masks[m - 1, 0]).hexdigest()

            seen = {}
            owner = {i: name for name, group in SPLITS.items() for i in group}
            with ThreadPoolExecutor(max_workers=workers) as pool:
                for m, key in enumerate(pool.map(pack, range(1, N_MAPS + 1)), 1):
                    if key in seen and owner[seen[key]] != owner[m]:
                        raise ValueError(f"Duplicate maps across splits: {seen[key]} and {m}")
                    seen[key] = m
                    if m % 50 == 0:
                        print(f"Packed {m}/{N_MAPS} maps", flush=True)
            for a in (masks, tx, clean, cars):
                a.flush()
            meta = {
                "version": VERSION,
                "split": digest(HERE / "splits.json"),
                "source_sha256": digest(src.root) if src.archive else None,
                "files": {p.name: digest(p) for p in sorted(staged.glob("*.npy"))},
            }
            (staged / "manifest.json").write_text(json.dumps(meta, indent=2))
            staged.rename(path)
            print(f"Prepared {path}")
    finally:
        src.close()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--raw", type=Path, help="RadioMapSeer archive or extracted folder")
    p.add_argument("--download", type=Path, help="download the archive into this folder first")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args(argv)
    raw = download(args.download) if args.download else args.raw
    if raw is None:
        p.error("Give --raw or --download")
    prepare(raw, args.out, args.workers)


if __name__ == "__main__":
    main()
