"""Recalculate the released exact-match and localization counts. Python standard library only."""
import json
from math import fsum
from pathlib import Path
from collections import defaultdict

root = Path(__file__).resolve().parent
rows = [json.loads(s) for s in (root / "field_results.jsonl").read_text(encoding="utf-8").splitlines()]
assert len(rows) == len({(r["part"], r["doc"], str(r["q"])) for r in rows})
expected = {"dev": 337, "test": 522, "external": 135}
assert {part:sum(r["part"] == part for r in rows) for part in expected} == expected

def by_group(part):
    return [r for r in rows if r["part"] == part]

def paired(rs, left, right, count=5000, seed=9931):
    groups = {}
    for row in rs:
        group = groups.setdefault(row["doc"], [0.,0])
        group[0] += right(row) - left(row)
        group[1] += 1
    groups = list(groups.values())
    samples = []
    for _ in range(count):
        s = n = 0
        for _ in groups:
            seed = (1664525*seed + 1013904223) & 0xffffffff
            i = int(((seed + .5)/4294967296) * len(groups))
            s += groups[i][0]
            n += groups[i][1]
        samples.append(s/n)
    samples.sort()
    return (sum(right(r)-left(r) for r in rs)/len(rs),
            samples[int(.025*len(samples))], samples[int(.975*len(samples))])

for part in expected:
    rs = by_group(part)
    print(part, "eligible",len(rs),"pages",len({r["doc"] for r in rs}))
    for name in rs[0]["ocr"]:
        print(" ",name, sum(r["ocr"][name][0] for r in rs))
    print(" directional to geometry", paired(rs,lambda r:r["ocr"]["directional"][0],lambda r:r["ocr"]["geom"][0]))
    if part in ("test","external"):
        for name in rs[0]["interventions"]:
            print(" intervention",name,sum(r["interventions"][name] for r in rs))
        for name in rs[0]["rerank"]:
            print(" shortlist",name,sum(r["rerank"][name] for r in rs))
ts=by_group("test")
for name in ts[0]["controlled"]:
    print("given proposals",name,sum(r["controlled"][name][0] for r in ts),fsum(r["controlled"][name][1] for r in ts)/len(ts))
for name in ts[0]["scan"]:
    print("raw scan",name, [sum(r["scan"][name][i] for r in ts) for i in (1,2,3)])
print("correct CTC oracle crop",sum(r["reader_oracle"][0] for r in ts))
assert sum(r["ocr"]["geom"][0] for r in ts)==115
assert sum(r["interventions"]["natural"] for r in ts)==125
assert sum(r["reader_oracle"][0] for r in ts)==14
assert sum(r["interventions"]["natural"] for r in by_group("external"))==10
