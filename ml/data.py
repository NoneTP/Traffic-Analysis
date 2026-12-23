"""Camera and content boundaries for TR1 review pools."""
import csv
from collections import Counter
from dataclasses import dataclass
from pathlib import Path


@dataclass
class SplitAuditReport:
    counts: dict
    errors: list[str]


def validate_splits(manifest_path: Path, splits_path: Path) -> SplitAuditReport:
    """Check sequence ownership, camera isolation and SHA-256 overlap."""
    errors, counts = [], Counter()
    groups, cameras, hashes, ids = {}, {}, {}, set()
    with splits_path.open(encoding='utf-8-sig', newline='') as f:
        for r in csv.DictReader(f):
            key = (r['source'], r['sequence_id'])
            cam = (r['source'], r['camera_id'])
            split = r['split']
            if split not in ('train','val','test') or cam[1] in ('','unknown') or not key[1]:
                errors.append(f'Invalid group {key}')
            if key in groups:
                errors.append(f'Duplicate sequence {key}')
            groups[key] = (cam[1],split)
            if cameras.setdefault(cam,split) != split:
                errors.append(f'Camera leakage {cam}')
    used = set()
    with manifest_path.open(encoding='utf-8-sig', newline='') as f:
        for r in csv.DictReader(f):
            key = (r['source'],r['sequence_id'])
            used.add(key)
            if key not in groups or groups[key][0] != r['camera_id']:
                errors.append(f'Unassigned camera/sequence {key}')
                continue
            split = groups[key][1]
            fingerprint = r['sha256']
            if not fingerprint or hashes.setdefault(fingerprint,split)!=split:
                errors.append(f'Content leakage or missing hash {r["image_id"]}')
            if r['image_id'] in ids:
                errors.append(f'Duplicate image ID {r["image_id"]}')
            ids.add(r['image_id'])
            counts[split]+=1
    if set(groups)!=used:
        errors.append('Unused or missing groups')
    return SplitAuditReport(dict(counts),errors)
