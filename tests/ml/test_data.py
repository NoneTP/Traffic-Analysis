"""TR1 split regression tests with tiny metadata fixtures."""
from pathlib import Path
import csv
from ml.data import validate_splits


def check(tmp_path, camera='cam20', digest='b', sequence='s2'):
    manifest=tmp_path/'manifest.csv'
    splits=tmp_path/'split.csv'
    manifest.write_text('image_id,source,sha256,camera_id,sequence_id\n'
                        'a,TR1,a,cam13,s1\n'
                        f'b,TR1,{digest},{camera},{sequence}\n')
    splits.write_text('source,camera_id,sequence_id,split\n'
                      'TR1,cam13,s1,train\n'
                      f'TR1,{camera},{sequence},test\n')
    return validate_splits(manifest,splits)


def test_separate_cameras(tmp_path):
    assert not check(tmp_path).errors


def test_no_duplicate_content_across_splits(tmp_path):
    assert any('Content leakage' in e for e in check(tmp_path,digest='a').errors)


def test_sequence_group_stays_in_one_split(tmp_path):
    assert any('Duplicate sequence' in e for e in check(tmp_path,sequence='s1').errors)


def test_camera_stays_in_one_split(tmp_path):
    assert any('Camera leakage' in e for e in check(tmp_path,camera='cam13').errors)


def test_unverified_camera(tmp_path):
    assert check(tmp_path,camera='unknown').errors


def test_review_is_blind_and_separate():
    root=Path(__file__).resolve().parents[2]/'config/ml'
    report=validate_splits(root/'data-manifest.csv',root/'splits.csv')
    assert not report.errors and report.counts=={'train':1228,'val':66,'test':56}
    with (root/'tr1-gt-queue.csv').open() as f:
        queue=list(csv.DictReader(f))
    with (root/'data-manifest.csv').open() as f:
        rows=list(csv.DictReader(f))
    assert len({r['sha256'] for r in rows})==len(rows)
    assert len(queue)==122
    assert {r['sha256'] for r in queue}=={r['sha256'] for r in rows if not r['annotation_path']}
    for r in rows:
        if r['camera_id'] in {'cam20','cam19'}:
            upstream='valid' if r['camera_id']=='cam20' else 'test'
            assert f'/{upstream}/images/' in r['image_path'] and not r['annotation_path']
        else:
            assert '/train/images/' in r['image_path'] and r['annotation_path']
