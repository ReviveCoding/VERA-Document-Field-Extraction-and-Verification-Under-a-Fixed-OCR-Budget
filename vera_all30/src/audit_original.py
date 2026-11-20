"""Re-score archived field decisions and reconcile them with physical OCR calls."""
import collections
import csv
import gzip
import json
import math
from pathlib import Path

from decision_fingerprint import decision_line, digest_lines

r = Path(__file__).resolve().parents[1] / "results"


def norm(text):
    return " ".join(text.lower().split())


def similarity(left, right):
    """Normalized Levenshtein similarity, scored only when strictly above 0.5."""
    left, right = norm(left), norm(right)
    if left == right:
        return 1.0
    if len(left) < len(right):
        left, right = right, left
    length = len(left)
    if len(right) * 2 <= length:
        return 0.0

    # Equal boundary characters cannot contribute edit operations.
    start = 0
    while start < len(right) and left[start] == right[start]:
        start += 1
    left, right = left[start:], right[start:]
    end = 0
    while end < len(right) and left[-1-end] == right[-1-end]:
        end += 1
    if end:
        left, right = left[:-end], right[:-end]

    previous = list(range(len(right) + 1))
    for i, char in enumerate(left, 1):
        current = [i]
        for j, other in enumerate(right, 1):
            current.append(min(previous[j] + 1, current[-1] + 1, previous[j - 1] + (char != other)))
        previous = current
    score = 1 - previous[-1] / length
    return score if score > 0.5 else 0.0


def jsonl_rows(path):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)


def verify_full_grid(questions, primary, primary_reads):
    receipt=json.loads((r/'joint_full_grid_done.json').read_text())
    with gzip.open(r/'full_grid_extra_reads.csv.gz','rt') as stream:
        new=list(csv.DictReader(stream))
    with gzip.open(r/'full_grid_extra_batches.csv.gz','rt') as stream:
        batches=list(csv.DictReader(stream))
    extra={(a['page'],a['crop_px'],a['reader']):a for a in new}
    assert set(extra).isdisjoint(primary_reads)
    assert len(extra)==len(new)==receipt['unique_additional_inferences']==sum(int(b['n']) for b in batches)
    assert len(batches)==receipt['additional_batches']
    extra_seconds=sum(float(b['seconds']) for b in batches)
    assert math.isclose(extra_seconds,receipt['additional_batch_seconds'],rel_tol=1e-9)
    assert math.isclose(extra_seconds,sum(float(a['batch_attributed_seconds']) for a in new),rel_tol=1e-9)
    candidates={}
    with gzip.open(r/'full_grid_candidate_fields.csv.gz','rt') as stream:
        for row in csv.DictReader(stream):
            i=row['id'];q=questions[i]
            assert (q['page'],q['split'])==(row['page'],row['split'])
            key=(q['page'],row['crop_px'],row['reader'])
            physical=extra[key] if key in extra else primary_reads[key]
            assert row['raw']==physical['raw']
            assert math.isclose(float(row['confidence']),float(physical['confidence']),abs_tol=1e-7)
            assert math.isclose(float(row['seconds']),float(physical.get('wall_seconds',physical.get('batch_attributed_seconds'))),abs_tol=1e-8)
            assert int(row['raw_exact'])==int(norm(row['raw'])==norm(q['answer']))
            assert int(row['first_exact'])==int(norm(row['first'])==norm(q['answer']))
            index=(i,row['location'],row['reader'])
            assert index not in candidates
            candidates[index]=row
    modes=[(loc,reader) for loc in ('02','15') for reader in ('psm7','psm6','ctc','trocr')]
    assert len(candidates)==8*len(questions)
    records=list(jsonl_rows(r/'joint_full_grid_records.jsonl.gz'))
    assert {a['id'] for a in records}==set(questions) and len(records)==len(questions)==receipt['n']
    groups=collections.defaultdict(list)
    for a in records:
        i=a['id'];q=questions[i];base=primary[i,'02']
        assert (q['page'],q['split'],q['answer'],base['truth_boxes_px'])==(a['page'],a['split'],a['truth'],a['truth_boxes'])
        source=candidates[i,a['location'],a['reader']]
        assert (a['raw'],a['first'],','.join(map(str,a['crop'])))==(source['raw'],source['first'],source['crop_px'])
        assert float(source['confidence'])==a['confidence'] and float(source['seconds'])==a['seconds']
        assert a['physical_calls_when_served']==1 and a['prediction']==(a['raw'] if a['accepted'] else a['first'])
        assert int(norm(q['answer'])==norm(a['prediction']))==a['em']
        assert abs(similarity(a['prediction'],q['answer'])-a['anls'])<1e-10
        assert (a['baseline02'],a['primary29'])==(base['em'],primary[i,'29']['em'])
        oracle=max(max(int(candidates[(i,*m)][k]) for k in ('raw_exact','first_exact')) for m in modes)
        assert a['full_grid_oracle']==oracle
        groups[q['split']].append(a)
        if q['split'] in ('original','additional'):groups['FUNSD522'].append(a)
    expected={(sp,b) for sp in groups for b in ('baseline02','primary29')}
    with (r/'joint_full_grid_comparison.csv').open() as stream:
        for row in csv.DictReader(stream):
            sp,b=row['split'],row['baseline'];expected.remove((sp,b));items=groups[sp]
            got=[len(items),sum(x['em'] for x in items),sum(x[b] for x in items),sum(x['em']>x[b] for x in items),sum(x['em']<x[b] for x in items),sum((x['location'],x['reader'])==('15','trocr') for x in items),sum(x['full_grid_oracle'] for x in items)]
            assert got==[int(row[k]) for k in ('n','exact','baseline_exact','fix','loss','chosen_added_action','oracle_any')]
            assert abs(float(row['delta_pp'])-100*(got[1]-got[2])/got[0])<1e-8
    assert not expected
    return dict(verified_secondary_full_grid_records=len(records),verified_secondary_eight_action_field_rows=len(candidates),verified_additional_official_trocr_regions=len(extra),verified_additional_official_trocr_batches=len(batches))

def main():
    manifests = [json.loads((r / name).read_text()) for name in ("funsd_manifest.json", "external_manifest.json")]
    questions = {q["id"]: q for manifest in manifests for q in manifest if q["split"] != "fit"}
    counts = collections.Counter(q["split"] for q in questions.values())
    assert counts == {"gate": 60, "select": 58, "original": 93, "additional": 429, "external": 287}

    reads = {}
    with gzip.open(r / "physical_reads.csv.gz", "rt", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            key = row["page"], row["crop_px"], row["reader"]
            assert key not in reads, ("duplicate physical read", key)
            reads[key] = row

    predictions = {}
    reference_rows = {}
    baseline_scores = {}
    scores = {}
    tally = collections.defaultdict(lambda: [0, 0, 0, 0])
    fingerprint = []
    for row in jsonl_rows(r / "field_records.jsonl.gz"):
        item, arm = row["id"], row["arm"]
        q = questions[item]
        assert (row["page"], row["split"], row["truth"]) == (q["page"], q["split"], q["answer"])
        assert (item, arm) not in predictions
        prediction = row["prediction"]
        predictions[item, arm] = prediction
        if arm in ("02", "29"):
            reference_rows[item, arm] = row
        if arm not in ("04", "30"):
            fingerprint.append(decision_line(row))
        if arm == "05":
            assert abs(row["field_iou"] - 1) < 1e-6

        exact = int(norm(prediction) == norm(row["truth"]))
        assert exact == row["em"]
        pair = prediction, row["truth"]
        if pair not in scores:
            scores[pair] = similarity(*pair)
        assert abs(scores[pair] - row["anls"]) < 1e-10, ("ANLS", item, arm)

        crop = ",".join(map(str, row["read_box_px"]))
        actual = reads[row["page"], crop, row["reader"]]
        assert row["raw"] == actual["raw"]
        assert abs(row["confidence"] - float(actual["confidence"])) < 1e-7
        assert row["reader_seconds"] >= 0 and abs(row["reader_seconds"] - float(actual["wall_seconds"])) < 1e-8
        assert prediction == (row["raw"] if row["accepted"] else row["first_text"])
        base = baseline_scores.setdefault(item, row["fixed_right_em"])
        assert (row["fixed_right_em"], row["fix_vs02"], row["loss_vs02"]) == (base, int(exact > base), int(exact < base))
        assert row["logical_region_calls"] == row["logical_page_calls_per_document"] == 1
        splits = [q["split"]]
        if q["split"] in ("original", "additional"):
            splits.append("FUNSD522")
        for split in splits:
            values = tally[arm, split]
            values[0] += 1
            values[1] += exact
            values[2] += row["fix_vs02"]
            values[3] += row["loss_vs02"]

    assert len(questions) == 927 and len(predictions) == 27170
    arms = {f"{k:02}" for k in range(1, 30)} - {"03"} | {"03R"}
    winner = json.loads((r / "policy_selection.json").read_text())["transfer_policy"]
    for item, q in questions.items():
        assert all((item, arm) in predictions for arm in arms)
        assert baseline_scores[item] == reference_rows[item, "02"]["em"]
        for a, b in [("02", "27"), ("21", "26"), ("06", "16"), ("18", "20")]:
            assert predictions[item, a] == predictions[item, b]
        if q["split"] == "external":
            assert predictions[item, "30"] == predictions[item, winner]

    with (r / "arm_summary.csv").open(encoding="utf-8-sig") as stream:
        summaries = list(csv.DictReader(stream))
    assert len(summaries) == len(tally)
    assert {(v["arm"], v["split"]) for v in summaries} == set(tally)
    for row in summaries:
        assert tally[row["arm"], row["split"]] == [int(row[k]) for k in ("n", "exact", "net_fixes", "losses")]

    prior = json.loads((r / "pre_geo_decisions_digest.json").read_text())
    count, digest = digest_lines(fingerprint)
    assert (count, digest) == (prior["records"], prior["sha256"])
    for source, arm_key in (("tesseract_reader_crosscheck.csv", "arm"), ("fixed_crop_neural_crosscheck.csv", "reader")):
        with (r / source).open() as stream:
            for row in csv.DictReader(stream):
                arm = {"ctc": "23", "trocr": "24"}.get(row[arm_key], row[arm_key])
                key = "correct" if "correct" in row else "em"
                assert int(row[key]) == tally[arm, row["split"]][1]
    info = dict(
        preverified_decisions=count, verified_fields=len(questions),
        verified_field_arm_records=len(predictions), verified_physical_region_keys=len(reads),
        verified_summary_rows=len(summaries), verified_exact=True, verified_anls_unique_pairs=len(scores),
        reference="02", external_policy=winner,
        unrecovered_historical_arm="03 original field ledger, separate 03R observed reconstruction",
    )
    if (r / "joint_full_grid_done.json").is_file():
        info.update(verify_full_grid(questions, reference_rows, reads))
    print(json.dumps(info, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run the audit without Python's -O option so that verification is enabled.")
    main()
