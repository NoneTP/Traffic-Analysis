"""Verify review exports without promoting any frame into training."""
import unittest
from collections import Counter
from scripts.prepare_review import OUT, REPORTS, TR, read


@unittest.skipUnless((OUT/'summary.json').exists(), 'Requires local review exports')
class ReviewExports(unittest.TestCase):
    def test_pool(self):
        for prefix,folder in [('tr1',TR),('mio',REPORTS/'mio')]:
            reserved = {r['sha256'] for r in read(folder/'images.csv') if r['split']!='train'}
            key = 'file' if prefix=='tr1' else 'id'
            originals = {r[key]:r['sha256'] for r in read(folder/'images.csv') if r['split']=='train'}
            frames = list(read(OUT/f'{prefix}_frames.csv'))
            self.assertEqual(len(originals),len(frames))
            self.assertEqual(originals,{r[key]:r['sha256'] for r in frames})
            active = {r[key]:r for r in frames if r['state']!='exclude'}
            hashes = {r['sha256'] for r in active.values()}
            self.assertTrue(hashes.isdisjoint(reserved))
            self.assertEqual(len(active),len(hashes))
            counts = Counter()
            for box in read(OUT/f'{prefix}_boxes.csv'):
                name=box[key]
                self.assertIn(name,active)
                counts[name]+=1
                self.assertIn(box['draft_class'],['','Car','Pickup','Truck','Van','Motorcycle','Bus'])
                if box['original']=='taxi':
                    self.assertEqual(box['tag'],'taxi')
                if box['original']=='bike' and box['draft_class']=='Motorcycle':
                    self.assertEqual(box['action'],'keep')
                if box['action'] in ('change','add','review'):
                    self.assertEqual(active[name]['state'],'hold')
            self.assertEqual(set(counts),set(active))

    def test_detector_coverage(self):
        frames = list(read(OUT/'tr1_frames.csv'))
        self.assertFalse(any(r['detector']=='pending' for r in frames))
        self.assertEqual({r['file'] for r in frames if r['state']!='exclude'},
                         {r['file'] for r in read(TR/'ssdlite.csv')})

    def test_reviewed_changes(self):
        changes=Counter((r['original'],r['draft_class']) for r in read(OUT/'tr1_boxes.csv')
                        if r['action']=='change')
        self.assertEqual(changes,{('bike','Pickup'):3,('bus','Van'):1})
