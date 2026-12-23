"""Freeze camera ownership. Export unlabeled review images, never pseudo-labels."""
import csv
import hashlib
import json
import re
import sys
from collections import Counter,defaultdict
from pathlib import Path
from zipfile import ZipFile

BASE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(BASE))
from ml.data import validate_splits

CONFIG=BASE/'config/ml'
DATA=BASE/'data'
OUT=DATA/'working/tr1-camera-v1'
CAMERAS={'cam13':'train','cam16':'train','cam18':'train','cam23':'train',
         'cam20':'val','cam19':'test'}
UPSTREAM={'train':'train','val':'valid','test':'test'}
LABELS='car bus taxi bike pickup truck trailer'.split()


def table(path,fields,rows,freeze=False):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.csv.tmp')
    with tmp.open('w',encoding='utf8',newline='') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow(fields.split())
        w.writerows(rows)
    if freeze and path.exists() and len(path.read_bytes().splitlines())>1:
        if tmp.read_bytes()!=path.read_bytes():
            raise ValueError(f'Frozen membership differs: {path}')
    tmp.replace(path)


def priority(rows):
    """Interleave recording groups, then cover each timeline by midpoint bisection."""
    by_seq=defaultdict(list)
    for r in rows:
        by_seq[r['seq']].append(r)
    queues=[]
    for seq,group in sorted(by_seq.items()):
        group.sort(key=lambda r:r['frame'])
        intervals=[group]
        queue=[]
        while intervals:
            part=intervals.pop(0)
            mid=len(part)//2
            queue.append(part[mid])
            intervals.extend(a for a in (part[:mid],part[mid+1:]) if a)
        queues.append(queue)
    return [q[i] for i in range(max(map(len,queues))) for q in queues if i<len(q)]


def run():
    with (DATA/'reports/tr1/images.csv').open(encoding='utf-8-sig') as f:
        rows=list(csv.DictReader(f))
    reserved={r['sha256'] for r in rows if r['split']!='train'}
    archive=DATA/'raw/Thai_vehicle_classification_dataset_TR1.zip'
    groups=set()
    ledger=[]
    manifest=[]
    pools=defaultdict(list)
    owners={}
    with ZipFile(archive) as z:
        for r in rows:
            name,cam,original,sha=r['file'],r['camera'],r['split'],r['sha256']
            split=CAMERAS.get(cam,'hold')
            reason=''
            if split=='hold':
                reason='unverified_camera'
            elif r['flags']:
                reason=r['flags']
            elif original!=UPSTREAM[split]:
                reason='reserve_camera_and_upstream_boundary'
            elif split=='train' and sha in reserved:
                reason='upstream_overlap'
            elif cam=='cam13' and name.startswith('cam13_f11_'):
                reason='night_sequence'
            if reason:
                ledger.append([original,name,cam,split,'hold',reason,sha])
                continue
            seq,num=re.fullmatch(r'(cam\d+_f\d+)_frame(\d+)\.jpg',name).groups()
            assert seq.split('_')[0]==cam and sha not in owners
            owners[sha]=split
            r.update(seq=seq,frame=int(num))
            pools[split].append(r)
            groups.add(('TR1',cam,seq,split))
            raw=Path('data/raw/TR1')/original
            image=(raw/'images'/name).as_posix()
            label=(raw/'labels'/Path(name).with_suffix('.txt')).as_posix()
            assert (BASE/image).is_file() and (BASE/label).is_file()
            if split!='train':
                content=z.read(f'{archive.stem}/{original}/images/{name}')
                assert hashlib.sha256(content).hexdigest()==sha
                dest=OUT/split/'images'/name
                dest.parent.mkdir(parents=True,exist_ok=True)
                if not dest.exists():
                    dest.write_bytes(content)
                assert hashlib.sha256(dest.read_bytes()).hexdigest()==sha
                label=''
            manifest.append(['TR1_'+Path(name).stem,'TR1',sha,image,label,cam,seq])
            ledger.append([original,name,cam,split,'train_candidate' if split=='train' else 'pending_gt','',sha])
    table(CONFIG/'data-manifest.csv','image_id source sha256 image_path annotation_path camera_id sequence_id',sorted(manifest),True)
    table(CONFIG/'splits.csv','source camera_id sequence_id split',sorted(groups),True)
    audit=validate_splits(CONFIG/'data-manifest.csv',CONFIG/'splits.csv')
    assert not audit.errors,audit.errors
    table(OUT/'inventory.csv','original_split file camera camera_owner state reason sha256',ledger)
    table(OUT/'train_candidates.csv','file camera sequence sha256',[(r['file'],r['camera'],r['seq'],r['sha256']) for r in pools['train']])
    queue=[]
    for split in ('val','test'):
        ordered=priority(pools[split])
        assert {p.name for p in (OUT/split/'images').glob('*.jpg')}=={r['file'] for r in ordered}
        for rank,r in enumerate(ordered,1):
            queue.append([split,rank,r['camera'],r['seq'],f"{split}/images/{r['file']}",r['sha256']])
    table(CONFIG/'tr1-gt-queue.csv','split priority camera_id sequence_id review_image sha256',queue,True)
    progress=OUT/'review_status.csv'
    if not progress.exists():
        table(progress,'split priority camera_id sequence_id review_image sha256 status reviewer notes',
              [row+['pending','',''] for row in queue])
    summary={'counts':audit.counts,'camera_owners':CAMERAS,'hold':Counter(r[5] for r in ledger if r[5]),
             'source_boxes':{k:{label:sum(int(r[label]) for r in v) for label in LABELS} for k,v in pools.items()}}
    assert sum(audit.counts.values())+sum(summary['hold'].values())==len(rows)
    (OUT/'summary.json').write_text(json.dumps(summary,indent=2))
    print(summary)


if __name__=='__main__':
    run()
