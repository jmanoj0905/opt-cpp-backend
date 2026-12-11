"""Unit tests for vg_to_opt_trace.py helpers. Run: python3 test_vg_to_opt_trace.py"""
import json
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from vg_to_opt_trace import _dup_aware_pairs  # noqa: E402


class DupAwarePairsTest(unittest.TestCase):
    def test_repeated_anonymous_bases_are_all_kept(self):
        # libstdc++ 13's _Hash_node has two base classes; both arrive as
        # "<anon_field>" members of the same struct.
        rec = ('{"<anon_field>": {"n": 1}, "<anon_field>": {"v": 2},'
               ' "x": 3}')
        d = json.loads(rec, object_pairs_hook=_dup_aware_pairs)
        self.assertEqual(list(d.items()), [
            ("<anon_field>", {"n": 1}),
            ("<anon_field>#2", {"v": 2}),
            ("x", 3),
        ])

    def test_shadowed_named_key_keeps_last_and_records_first(self):
        d = json.loads('{"i": 1, "i": 2}', object_pairs_hook=_dup_aware_pairs)
        self.assertEqual(d["i"], 2)
        self.assertEqual(d.first_dups, {"i": 1})


if __name__ == "__main__":
    unittest.main()
