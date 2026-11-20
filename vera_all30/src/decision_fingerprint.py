"""Hash canonical decision lines independently of the order of input records."""
import datetime
import gzip
import hashlib
import json
from pathlib import Path

RESULTS = Path(__file__).resolve().parents[1] / "results"
FIELDS = ("id", "page", "arm", "loc", "reader", "read_box_px", "raw", "accepted", "prediction", "em")


def decision_line(row):
    payload = json.dumps([row[key] for key in FIELDS], ensure_ascii=False, separators=(",", ":"))
    return row["id"], row["arm"], (payload + "\n").encode("utf-8")


def digest_lines(lines):
    digest = hashlib.sha256()
    count = 0
    for _, _, payload in sorted(lines):
        digest.update(payload)
        count += 1
    return count, digest.hexdigest()


def signature(rows):
    return digest_lines(decision_line(row) for row in rows if row["arm"] not in ("04", "30"))


if __name__ == "__main__":
    with gzip.open(RESULTS / "field_records_before_geo.jsonl.gz", "rt", encoding="utf-8") as stream:
        count, digest = signature(json.loads(line) for line in stream)
    assert count == 927 * 28
    stamp = datetime.datetime.now(datetime.timezone.utc).isoformat()
    (RESULTS / "pre_geo_decisions_digest.json").write_text(
        json.dumps(dict(records=count, sha256=digest, recorded_at=stamp), indent=2)
    )
    print(count, digest[:16])
