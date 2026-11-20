"""Regression checks for the streamed audit, using only the standard library."""
import gzip
import itertools
import json
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "vera_all30/src"))
import audit_original as audit


def reference_anls(a, b):
    a, b = audit.norm(a), audit.norm(b)
    costs = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        new = [i]
        for j, y in enumerate(b, 1):
            new.append(min(new[-1] + 1, costs[j] + 1, costs[j - 1] + (x != y)))
        costs = new
    score = 1 - costs[-1] / max(1, len(a), len(b))
    return score if score > 0.5 else 0.0


class AuditTests(unittest.TestCase):
    def test_metric_equivalence(self):
        strings = ["", "  Mixed   case", "mixed case", "文A", "aa xyz bb", "aa 123 bb"]
        for n in range(1, 5):
            strings.extend("".join(xs) for xs in itertools.product("ab", repeat=n))
        for a, b in itertools.product(strings, repeat=2):
            self.assertEqual(audit.similarity(a, b), reference_anls(a, b), (a, b))

    def test_corrupt_duplicate_score(self):
        # Change only a later score for a string pair the audit already computed.
        def corrupted(path):
            seen = set()
            with gzip.open(path, "rt") as stream:
                for line in stream:
                    row = json.loads(line)
                    key = row["prediction"], row["truth"]
                    if key in seen:
                        row["anls"] += 0.25
                    seen.add(key)
                    yield row

        with patch.object(audit, "jsonl_rows", corrupted):
            with self.assertRaisesRegex(AssertionError, "ANLS"):
                audit.main()
