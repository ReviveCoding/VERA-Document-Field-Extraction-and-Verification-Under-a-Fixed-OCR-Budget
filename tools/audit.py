"""Verify the immutable measurements and run the three independent record audits."""
import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROVENANCE = ROOT / "provenance"
# Pin the published inventory as well as the individual files it identifies.
MEASUREMENT_MANIFEST_SHA256 = "7f464a5e3f6fa1c4e43e9202ce7cbd703b2a764d958b6dab126a70b5264281df"


def verify_measurements(root, manifest):
    inventory = manifest.read_text(encoding="utf-8")
    if hashlib.sha256(inventory.encode("utf-8")).hexdigest() != MEASUREMENT_MANIFEST_SHA256:
        raise ValueError("Archived measurement inventory checksum mismatch")
    paths = inventory.splitlines()
    for entry in paths:
        expected, relative = entry.split("  ", 1)
        path = root / relative
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != expected:
            raise ValueError(f"Measurement checksum mismatch: {relative}")
    return len(paths)


def main():
    count = verify_measurements(ROOT, PROVENANCE / "measurements.sha256")
    print(f"Verified SHA-256 for {count} archived measurement files.", flush=True)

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
