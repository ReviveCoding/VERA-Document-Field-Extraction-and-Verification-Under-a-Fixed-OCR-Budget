# Finding a field before spending another OCR call

Technical report · VERA-Document-Field-Extraction-and-Verification-Under-a-Fixed-OCR-Budget

VERA asks whether a wrong answer comes from looking in the wrong place or reading the right place incorrectly. Replacing the field locator while holding Tesseract fixed isolates the first mechanism. A separate policy selects a reader before seeing the final labels.

## Paired field evidence

The primary audit covers 118 development fields, 522 FUNSD test fields and 287 external fields from 60 VRDU forms. Arm 02 reads a fixed-right crop. Arm 04 uses GeoLayoutLM relations to locate the value. Count a fix only when the baseline was wrong and the alternative was correct. Count a loss for the reverse transition. The exact-match change is fixes minus losses divided by all fields.

| Dataset | Fixed right | GeoLayoutLM | Fixes / losses | Change in points, paired 95% interval |
| --- | ---: | ---: | ---: | ---: |
| FUNSD | 87/522 | 89/522 | 16 / 14 | +0.38 [−1.76, 2.91] |
| VRDU | 30/287 | 82/287 | 59 / 7 | +18.12 [12.16, 25.38] |

The intervals follow the original document-paired comparison. Registration numbers and registrant names account for 44 of the 52 net additional correct fields on VRDU. The small FUNSD difference shows that improvement depends on form structure.

## What the selected policy achieved

The development-selected reader policy scored 74/522 on FUNSD and 25/287 on VRDU. Both fall below fixed-right. The favorable locator result belongs to a separately specified arm. In the earlier supplied-OCR experiment, the learned geometric linker achieved 115/522 versus 32/522 for directional alignment. That comparison holds candidate text fixed and cannot measure an additional read's value.

## Replay

Run `python3 tools/audit.py` to reconcile the 27,170 field-by-condition records, evidence regions and reader calls. Historical arm 03 survives only as aggregates. The measured 03R reconstruction remains a separate arm. The audited November 2026 VERA report describes these comparisons in sections 1–3.

## Source record

- [Project documentation at c15c51ccd](https://github.com/ReviveCoding/VERA-Document-Field-Extraction-and-Verification-Under-a-Fixed-OCR-Budget/blob/c15c51ccd4fefbc1ccb6cb8f815ace1004787b83/README.md)
- [analysis/slices/data/paired_contrasts.csv](https://github.com/ReviveCoding/VERA-Document-Field-Extraction-and-Verification-Under-a-Fixed-OCR-Budget/blob/c15c51ccd4fefbc1ccb6cb8f815ace1004787b83/analysis/slices/data/paired_contrasts.csv)
- [analysis/slices/data/paired_slices.csv](https://github.com/ReviveCoding/VERA-Document-Field-Extraction-and-Verification-Under-a-Fixed-OCR-Budget/blob/c15c51ccd4fefbc1ccb6cb8f815ace1004787b83/analysis/slices/data/paired_slices.csv)
- [provenance/audit_primary.json](https://github.com/ReviveCoding/VERA-Document-Field-Extraction-and-Verification-Under-a-Fixed-OCR-Budget/blob/c15c51ccd4fefbc1ccb6cb8f815ace1004787b83/provenance/audit_primary.json)
- [tools/audit.py](https://github.com/ReviveCoding/VERA-Document-Field-Extraction-and-Verification-Under-a-Fixed-OCR-Budget/blob/c15c51ccd4fefbc1ccb6cb8f815ace1004787b83/tools/audit.py)
