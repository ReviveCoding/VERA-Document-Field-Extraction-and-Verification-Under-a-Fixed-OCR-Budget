# VERA

Document field extraction and verification under a fixed read budget. Given a form label, the system links it to a value, selects a crop, reads it and decides whether to replace the first answer. Each record ties that decision to a field, its evidence box and the physical reader calls it used.

## Run the record audits

From the repository root with Python 3.11 or later:

```sh
python3 tools/audit.py
python3 -m unittest discover -s tests -v
```

These commands run offline using the standard library. The audit verifies the archived measurement files against SHA-256, re-scores the primary field records, reconciles the OCR calls, and checks the independent earlier OCR and follow-up studies against their saved receipts.

## Continuous integration

[VERA CI](https://github.com/ReviveCoding/VERA-Document-Field-Extraction-and-Verification-Under-a-Fixed-OCR-Budget/actions/workflows/ci.yml) runs on pushes to `main`, pull requests and manual dispatch. It checks the archived outputs and regression tests on Python 3.11, 3.12 and 3.13. A separate CPU job runs the pilot integrity suite with the pinned scientific dependencies. Full OCR and model inference can be reproduced separately using the instructions below.

## Measured results

| Comparison | Cohort | Outcome |
| --- | --- | --- |
| GeoLayoutLM relation extraction vs. fixed-right cropping with the same Tesseract reader | 287 fields across 60 held-out VRDU forms | 82 vs. 30 exact matches (28.57% vs. 10.45%) |
| Learned geometric linker vs. directional alignment using identical supplied OCR candidates | 522 FUNSD fields, earlier supplied-OCR study | 115 vs. 32 exact matches (22.03% vs. 6.13%) |
| Early-stopping vs. exhaustive test selection at 223 reference calls | 128 synthetic integer-list tasks from eight held-out families | 716 vs. 1,368 candidate executions, with all 128 selected solutions passing their 64 hidden checks under both methods |

The primary audit covers 118 development fields, 522 FUNSD test fields and 287 external VRDU fields. Its 27,170 field-by-condition rows include a measured reconstruction labeled `03R`. Only the aggregate survives for historical arm `03`. The earlier supplied-OCR cohort contains 994 field records across its own splits. Its baselines and denominators are separate.

## Project layout

| Path | Contents |
| --- | --- |
| `vera_all30/` | Original Tesseract experiment suite, GeoLayoutLM and TrOCR integration, ABC crop correction, PHT state supervision, physical OCR logs, field-level decisions and full-grid reader comparisons |
| `vera_next/` | Follow-up OCR, DocVQA retrieval, risk calibration, adaptive test selection, protocols and per-item records |
| `vera_execution/`, `vera_session/` | Baseline generation, CPU experiments, frozen protocols, source manifests and results |
| `studies/deployed_ocr/`, `studies/pilots/` | Earlier supplied-OCR study and pilot experiments, each with its own evaluation scope |
| `analysis/slices/`, `analysis/positive/` | Paired comparisons across 128 overlapping slices, resampling and multiplicity adjustment, and reported positive-result tables |
| `provenance/` | Archive digests, measurement digests and independent audit receipts |

## Reproducing inference and slice analysis

The record audits operate on stored outputs. To regenerate pixel-based results, use a separate working copy with the original scans, OCR database and fitted weights from the separately held comprehensive evidence archive. Its seven component hashes are listed in the [source checksum list](provenance/sources.sha256). For the primary run, extract the original-records component into that working copy and overlay the repository's `vera_all30/src/`, `vera_next/src/` and `vera_all30/run_python.sh` before replay. The original archive also holds the archived source version for comparison.

The experiment order and cache restoration procedure are in [the original run instructions](docs/original_run.txt). For the follow-up study see [the follow-up instructions](docs/followup_run_ko.md). Model revisions, weight digests and measured dependency versions are recorded in [source_audit.json](vera_all30/results/source_audit.json) and [runtime.json](vera_all30/results/runtime.json). The CPU launcher uses the active Python environment. Set `VERA_PYTHON` or `VERA_EXTRA_PYTHONPATH` to select another interpreter or dependency directory.

On Linux the CPU launcher reuses one English Tesseract 5 engine per worker for 3× region reads in PSM 6 and 7. Each crop starts with cleared recognition state. The automatic backend uses the native library when its version matches the CLI and `OMP_THREAD_LIMIT=1`. Other configurations use the CLI. Set `VERA_OCR_BACKEND=cli` to replay the original per-crop process path when comparing timings.

To reproduce the post hoc slices from an extracted original-records archive with NumPy, pandas and SciPy:

```sh
python3 analysis/slices/analyze.py /path/to/extracted-original-records /path/to/new-slice-output
python3 analysis/slices/extend.py /path/to/extracted-original-records /path/to/new-slice-output
```

The separate English technical report documents model revisions, historical baselines, statistical intervals and limitations.

## Technical report

[PDF, 10 pages](TECHNICAL_REPORT.pdf) · [LaTeX source](TECHNICAL_REPORT.tex) · [Short report](TECHNICAL_REPORT.md)

## Pretrained weights and inference

The field models are available for CPU inference on prepared candidates and cropped text lines. The release contains eight rankers, three geometry networks and the CTC reader.

[Download the weights](https://github.com/ReviveCoding/VERA-Document-Field-Extraction-and-Verification-Under-a-Fixed-OCR-Budget/releases/tag/field-weights-v1) · [Run inference and reproduce the checks](WEIGHTS.md) · [Inference code](infer_fields.py)
