"""Compare original TRAIN labels. No remapping, splitting or training is performed."""
import base64
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import pandas as pd

DATA = Path(__file__).resolve().parents[1] / "data"
REPORTS = DATA / "reports"
OUT = REPORTS / "comparison"
TAR = DATA / "raw/MIO-TCD-Localization.tar"
TR1 = ["car", "bus", "taxi", "bike", "pickup", "truck", "trailer"]


def tr1_boxes():
    records = []
    with ZipFile(DATA / "raw/Thai_vehicle_classification_dataset_TR1.zip") as z:
        for name in z.namelist():
            if "/train/labels/" not in name or not name.endswith(".txt"):
                continue
            for line in z.read(name).decode("utf-8-sig").splitlines():
                if line.strip():
                    cls, x, y, w, h = line.split()
                    records.append([Path(name).stem+".jpg", TR1[int(cls)], *map(float, (x,y,w,h))])
    return pd.DataFrame(records, columns=["id", "label", "x", "y", "w", "h"])


def summarize(source, images, labels):
    train = images.loc[images.split == "train"].copy()
    assert train.id.is_unique and labels.id.isin(train.id).all()
    boxes = labels.merge(train, on="id", validate="many_to_one")
    boxes["area_pct"] = 100 * boxes.w * boxes.h
    repeated = train.sha256.duplicated(keep=False)
    # Exact comparisons of sorted annotation rows for identical JPEG bytes.
    dup_rows = labels[labels.id.isin(train.loc[repeated, "id"])]
    signatures = {}
    for key, group in dup_rows.groupby("id"):
        rows = sorted(group.drop(columns="id").itertuples(index=False, name=None))
        signatures[key] = hashlib.sha256(repr(rows).encode()).hexdigest()
    copies = train.loc[repeated, ["id", "sha256"]].copy()
    copies["signature"] = copies.id.map(signatures).fillna("unlabelled")
    different = copies.groupby("sha256").signature.nunique().gt(1)
    copies["different_labels"] = copies.sha256.map(different)
    copies.to_csv(OUT / f"{source}_duplicates.csv", index=False)
    by_class = boxes.groupby("label").agg(boxes=("id","size"), images=("id","nunique"),
        unique_images=("sha256","nunique"), median_area_pct=("area_pct","median"))
    by_class["share_pct"] = 100 * by_class.boxes / len(boxes)
    by_class["source"] = source
    by_class["frequency_pct"] = 100 * by_class.images / len(train)
    counts = boxes.groupby("id").size().reindex(train.id, fill_value=0)
    other = images.loc[images.split != "train", "sha256"]
    stats = dict(total_files=len(images), train=len(train), labelled=labels.id.nunique(),
                 unique_train=train.sha256.nunique(), duplicate_groups=len(different),
                 conflicting_groups=int(different.sum()), train_other_shared_hashes=len(set(train.sha256)&set(other)),
                 train_boxes=len(boxes), mean_count=counts.mean(), median_count=counts.median(),
                 p95_count=counts.quantile(.95), median_area_pct=boxes.area_pct.median(),
                 decode_errors=int((images.width == 0).sum()))
    return by_class.reset_index(), stats


def gallery(images, boxes):
    """Use a small deterministic sample of original JPEGs with separate SVG overlays."""
    indexed = images[images.split == "train"].set_index("id")
    cards = []
    with TAR.open("rb") as f:
        for label in sorted(boxes.label.unique()):
            candidates = boxes.loc[boxes.label == label].sort_values("w")
            for q in (.25, .5, .8, .95):
                target = candidates.iloc[int(len(candidates)*q)]
                key = target.id
                im = indexed.loc[key]
                f.seek(int(im.offset))
                data = f.read(int(im.bytes))
                assert hashlib.sha256(data).hexdigest() == im.sha256
                src = base64.b64encode(data).decode()
                left, top = target.x1, target.y1
                w, h = target.x2-left, target.y2-top
                cards.append(f'''<article><b>{label}</b> · {key} · {w} × {h} px
<svg viewBox="0 0 {im.width} {im.height}"><image href="data:image/jpeg;base64,{src}" width="100%" height="100%"/>
<rect x="{left}" y="{top}" width="{w}" height="{h}" fill="none" stroke="#fc3" stroke-width="2"/></svg></article>''')
    html = """<!doctype html><meta charset="utf-8"><title>MIO-TCD | Train</title>
<style>body{background:#13232d;color:white;font:16px system-ui;margin:3%}main{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,390px),1fr));gap:18px}svg{display:block;width:100%;margin-top:6px}a,b{color:#74dfc5}body:has(input:checked) rect{display:none}</style>
<h1>MIO-TCD Localization · Train</h1>
<a href="https://tcd.miovision.com/challenge/dataset.html">Miovision · MIO-TCD</a> · <a href="https://creativecommons.org/licenses/by-nc-sa/4.0/">CC BY-NC-SA 4.0</a>
<p>ภาพต้นฉบับพร้อมกรอบที่เลือกเพียงกรอบเดียวต่อภาพ เรียงตามความกว้างกรอบที่เปอร์เซ็นไทล์ 25, 50, 80 และ 95 ของแต่ละคลาส</p>
<p><label><input type="checkbox"> ซ่อนกรอบ</label></p><main>"""
    (OUT / "mio_samples.html").write_text(html+"".join(cards)+"</main>", encoding="utf8")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    t = pd.read_csv(REPORTS/"tr1/images.csv").rename(columns={"file":"id"})
    m = pd.read_csv(REPORTS/"mio/images.csv", dtype={"id":str})
    g = pd.read_csv(REPORTS/"mio/gt_train.csv", names=["id","label","x1","y1","x2","y2"], dtype={"id":str})
    sizes = m[m.split=="train"].set_index("id")
    w, h = g.id.map(sizes.width), g.id.map(sizes.height)
    outside = (g.x1<0)|(g.y1<0)|(g.x2>=w)|(g.y2>=h)
    degenerate = (g.x2<=g.x1)|(g.y2<=g.y1)
    g[outside|degenerate].to_csv(OUT/"review_boxes.csv",index=False)
    # Inclusive integer endpoints for this descriptive pixel footprint only.
    g["w"] = (g.x2-g.x1+1)/w
    g["h"] = (g.y2-g.y1+1)/h
    t_boxes = tr1_boxes()
    assert len(t_boxes) == t.loc[t.split=="train",TR1].sum().sum()
    tc, ts = summarize("TR1", t, t_boxes)
    mc, ms = summarize("MIO", m, g)
    pd.concat([tc,mc]).to_csv(OUT/"classes.csv",index=False)
    summary = {"TR1":ts, "MIO":ms, "shared_hashes":len(set(t.sha256)&set(m.sha256)),
               "mio_outside":int(outside.sum()), "mio_equal_or_reversed_edges":int(degenerate.sum())}
    (OUT/"summary.json").write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary, indent=2))
    gallery(m,g)


if __name__ == "__main__":
    main()
