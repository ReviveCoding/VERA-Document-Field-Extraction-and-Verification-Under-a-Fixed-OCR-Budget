"""Freeze the model menu, selection rules, and reference data before opening final accuracies."""
from pathlib import Path
import json,hashlib
r=Path(__file__).resolve().parents[1]
payload=dict(primary_reference="02 frozen HGB locator, same page OCR, right extension, PSM7 x3 and threshold 75",splits=dict(fit=397,gate=60,select=58,original=93,additional=429,external=287),unit="document bootstrap, 4000 draws, seed 40631",pre_reader=["02:PSM7","02:PSM6","02:CTC","02:TrOCR"],joint_extra=["15:PSM7","15:PSM6","15:CTC"],test_right_reused=True,primary_budget="one shared page OCR and one logical region read per question",secondary_cost="actual page and region timings, retrospectively capped incremental wall time per field 0.10/0.25/0.50/1/2 seconds",model_grid="gate train and select freeze, score_arms.py",transfer_selection="on select only; 05 and perturbation diagnostics excluded",seed=31,geo_weights="325a61be739a11c3937b28d425120ede16073b2e8985bc88aa5ab2a04e35be21",trocr_revision="04e994ab854b0089d4929f48c2b4dbe2ce78a340",reconstructed03="03R real paired-intervention three-crop controller, historical 03 reported separately; exact earlier parameters and per-ID outcomes unavailable")
files=['score_arms.py','learn.py','ctc.py','neural_reads.py','assemble.py','analyze.py','external.py']
payload['frozen_sources']={f:hashlib.sha256((r/'src'/f).read_bytes()).hexdigest() for f in files}
(r/'results/protocol.json').write_text(json.dumps(payload,indent=2))
