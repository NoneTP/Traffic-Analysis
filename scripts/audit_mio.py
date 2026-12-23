"""Index MIO-TCD Localization without unpacking 137k images. Python 3.11+, Pillow."""
import csv
import hashlib
import io
import re
import tarfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image

DATA = Path(__file__).resolve().parents[1] / "data"
ARCHIVE = DATA / "raw/MIO-TCD-Localization.tar"
OUT = DATA / "reports/mio"


def inspect(job):
    split, key, offset, data = job
    try:
        with Image.open(io.BytesIO(data)) as im:
            im.load()
            w, h = im.size
    except (OSError, ValueError):
        w = h = 0
    return split, key, w, h, hashlib.sha256(data).hexdigest(), offset, len(data)


def scan():
    OUT.mkdir(parents=True, exist_ok=True)
    with ARCHIVE.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    print("SHA256", digest, flush=True)
    counts = Counter()
    pending = []
    gt = None
    with tarfile.open(ARCHIVE, "r:", bufsize=1024*1024) as tar, ThreadPoolExecutor(4) as pool, (
        OUT / "images.csv"
    ).open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["split", "id", "width", "height", "sha256", "offset", "bytes"])
        for member in tar:
            if not member.isfile():
                continue
            match = re.fullmatch(r"MIO-TCD-Localization/(train|test)/(\d+)\.jpg", member.name)
            if match:
                split, key = match.groups()
                counts[split] += 1
                pending.append((split, key, member.offset_data, tar.extractfile(member).read()))
                if len(pending) >= 256:
                    writer.writerows(pool.map(inspect, pending))
                    pending.clear()
            elif member.name == "MIO-TCD-Localization/gt_train.csv":
                gt = tar.extractfile(member).read()
            else:
                print("Excluded", member.name)
        writer.writerows(pool.map(inspect, pending))
    if not gt or sum(counts.values()) != 137743:
        raise ValueError(f"Check archive completeness: {counts}")
    (OUT / "gt_train.csv").write_bytes(gt)
    (OUT / "archive.sha256").write_text(digest + "  " + ARCHIVE.name + "\n")
    print(counts)


if __name__ == "__main__":
    scan()
