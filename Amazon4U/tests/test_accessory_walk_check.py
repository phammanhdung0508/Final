import json
import subprocess
import sys
import unittest
from pathlib import Path

from scripts.accessory_walk_check import near_products, slot_stats

ROOT = Path(__file__).resolve().parents[1]


def row(user, target, top, ndcg):
    return {'user_id': user, 'target_item': target, 'top_10': top, 'metrics': {'NDCG@10': ndcg}}


class NearProducts(unittest.TestCase):
    def test_links_count_both_ways_and_skip_rated_and_cold_products(self):
        pairs = {('strap', 'guitar'), ('pick', 'guitar'), ('cable', 'amp')}
        near = near_products({'u1': {'guitar'}, 'u2': {'strap'}, 'u3': {'drum'}},
                             {'u1': {'guitar', 'pick'}, 'u2': {'strap'}, 'u3': {'drum'}},
                             pairs, warm={'strap', 'guitar', 'pick', 'drum'})
        self.assertEqual(near, {'u1': {'strap'}, 'u2': {'guitar'}})


class SlotStats(unittest.TestCase):
    def test_counts_near_slots_hits_and_splits_ndcg(self):
        rows = [row('u1', 'strap', ['strap', 'x', 'y'], 1.0),
                row('u2', 'z', ['guitar', 'z'], 0.63),
                row('u3', 'q', ['x'], 0.0)]
        s = slot_stats(rows, {'u1': {'strap'}, 'u2': {'guitar'}})
        self.assertEqual((s['near_slots'], s['near_hits'], s['other_slots'], s['other_hits']), (2, 1, 4, 1))
        self.assertEqual(s['near_slot_hit_rate'], 0.5)
        self.assertEqual(s['other_slot_hit_rate'], 0.25)
        self.assertEqual(s['users_with_near_in_top_10'], 2)
        self.assertEqual(s['users_whose_target_is_near'], 1)
        self.assertEqual(s['shoppers'], {'with_near': 2, 'without_near': 1})
        self.assertAlmostEqual(s['NDCG@10']['with_near'], 0.815)
        self.assertEqual(s['NDCG@10']['without_near'], 0.0)


class RetiredV2(unittest.TestCase):
    def test_loads_no_retired_v2_module(self):
        record = json.loads((ROOT / 'configs/retire-v2-amendment.json').read_text())
        code = 'import json, sys, scripts.accessory_walk_check; print(json.dumps(sorted(sys.modules)))'
        out = subprocess.run([sys.executable, '-c', code], cwd=ROOT, capture_output=True, text=True, check=True)
        self.assertEqual(sorted(set(json.loads(out.stdout)) & set(record['retired_modules'])), [])


if __name__ == '__main__':
    unittest.main()
