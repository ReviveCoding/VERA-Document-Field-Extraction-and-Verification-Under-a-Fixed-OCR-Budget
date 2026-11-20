"""Verify the immutable measurements and run the three independent record audits."""
import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROVENANCE = ROOT / "provenance"


def main():
    paths = (PROVENANCE / "measurements.sha256").read_text().splitlines()
    for entry in paths:
        expected, relative = entry.split("  ", 1)
        path = ROOT / relative
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != expected:
            raise ValueError(f"Measurement checksum mismatch: {relative}")
    print(f"Verified SHA-256 for {len(paths)} archived measurement files.", flush=True)

    for label, script, receipt in (
        ("Primary and full-grid field study", "vera_all30/src/audit_original.py", "audit_primary.json"),
        ("Earlier supplied-OCR study", "studies/deployed_ocr/audit.py", "audit_prior.txt"),
        ("Follow-up and code selection", "vera_next/src/verify.py", "audit_followup.json"),
    ):
        # Child processes isolate each study's imports. Ignore inherited -O flags.
        result = subprocess.run([sys.executable, "-E", str(ROOT / script)], stdout=subprocess.PIPE,
                                text=True, check=True, cwd=ROOT)
        reference = (PROVENANCE / receipt).read_text()
        if receipt.endswith(".json"):
            matched = json.loads(result.stdout) == json.loads(reference)
        else:
            matched = result.stdout.splitlines() == reference.splitlines()
        if not matched:
            raise ValueError(f"{label}: archived and computed receipts differ")
        print(f"{label}: matched", flush=True)


if __name__ == "__main__":
    main()
