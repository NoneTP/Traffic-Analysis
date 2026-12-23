"""Audit the original TR1 release locally. Requires Pillow and PyYAML."""
import csv
import hashlib
import io
import json
import re
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from zipfile import ZipFile

import yaml
from PIL import Image

DATA = Path(__file__).resolve().parents[1] / "data"
ZIP = DATA / "raw/Thai_vehicle_classification_dataset_TR1.zip"
RAW = DATA / "raw/TR1"
OUT = DATA / "reports/tr1"
SPLITS = ("train", "valid", "test")


def unpack():
    """Keep the upstream names, excluding hidden metadata and unexpected paths."""
    with ZipFile(ZIP) as archive:
        for item in archive.infolist():
            if item.is_dir():
                continue
            data = archive.read(item)  # checks the ZIP entry CRC
            name = item.filename.removeprefix(ZIP.stem + "/")
            if not re.fullmatch(r"traffic\.yaml|(?:train|valid|test)/(?:images/\w+\.jpg|labels/\w+\.txt)", name):
                print("Skipped", name)
                continue
            path = RAW / name
            path.parent.mkdir(exist_ok=True, parents=True)
            if path.exists():
                if path.read_bytes() != data:
                    raise ValueError(f"Local changes in {path}")
            else:
                path.write_bytes(data)


def audit_image(path):
    split, _, filename = path.relative_to(RAW).parts
    camera = re.match(r"(cam\d+)_", filename)
    raw = path.read_bytes()
    flags = set()
    try:
        with Image.open(io.BytesIO(raw)) as im:
            im.load()
            width, height = im.size
    except OSError:
        width = height = 0
        flags.add("decode_error")
    label = RAW / split / "labels" / (path.stem + ".txt")
    text = label.read_text(encoding="utf-8-sig") if label.exists() else ""
    if not text.strip():
        flags.add("empty" if label.exists() else "missing")
    boxes = []
    for line in text.splitlines():
        if not line.strip():
            continue
        try:
            cls, *values = line.split()
            cls = int(cls)
            x, y, w, h = map(float, values)
            if cls not in range(7) or not (0 <= x <= 1 and 0 <= y <= 1 and 0 < w <= 1 and 0 < h <= 1):
                raise ValueError
        except ValueError:
            flags.add("invalid")
            continue
        if min(x-w/2, y-h/2, 1-x-w/2, 1-y-h/2) < -0.00001:
            flags.add("outside")
        boxes.append([cls, x, y, w, h])
    return dict(split=split, file=filename, camera=camera[1] if camera else "unknown",
                width=width, height=height, sha256=hashlib.sha256(raw).hexdigest(),
                flags=sorted(flags), boxes=boxes)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    with ZIP.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    unpack()
    classes = yaml.safe_load((RAW / "traffic.yaml").read_text())["names"]
    if classes != ["car", "bus", "taxi", "bike", "pickup", "truck", "trailer"]:
        raise ValueError("Unexpected TR1 class order")
    images = [p for s in SPLITS for p in sorted((RAW / s / "images").glob("*.jpg"))]
    with ThreadPoolExecutor(4) as pool:
        rows = list(pool.map(audit_image, images))
    hashes = defaultdict(list)
    cameras = defaultdict(Counter)
    totals = {s: Counter() for s in SPLITS}
    paths = {(r["split"], Path(r["file"]).stem) for r in rows}
    orphans = [str(p.relative_to(RAW)) for s in SPLITS
               for p in (RAW / s / "labels").glob("*.txt") if (s, p.stem) not in paths]
    with (OUT / "images.csv").open("w", newline="", encoding="utf-8") as out:
        writer = csv.writer(out)
        keys = ["split", "file", "camera", "width", "height", "sha256"]
        writer.writerow(keys + ["flags"] + classes)
        for row in rows:
            counts = Counter(classes[b[0]] for b in row["boxes"])
            totals[row["split"]].update(counts)
            cameras[row["camera"]][row["split"]] += 1
            hashes[row["sha256"]].append(row["split"] + "/" + row["file"])
            writer.writerow([row[k] for k in keys] + [" ".join(row["flags"])] + [counts[c] for c in classes])
    summary = dict(archive_sha256=digest, images=len(rows), boxes=totals, cameras=cameras,
                   flags=Counter(f for r in rows for f in r["flags"]), orphan_labels=orphans,
                   duplicate_files=[v for v in hashes.values() if len(v) > 1])
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))
    print(len(rows), "images", sum(sum(c.values()) for c in totals.values()), "boxes")
    for row in rows:
        del row["sha256"]
    template = Path(__file__).with_name("tr1_viewer.html").read_text(encoding="utf8")
    payload = json.dumps([classes, rows], separators=(",", ":")).replace("<", r"\u003c")
    (OUT / "index.html").write_text(template.replace("/*DATA*/null", payload), encoding="utf8")


if __name__ == "__main__":
    main()
