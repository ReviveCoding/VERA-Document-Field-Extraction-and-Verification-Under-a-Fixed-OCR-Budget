# VERA field rankers, geometry networks and CTC reader

The field models are available for CPU inference on prepared candidates and cropped text lines. The release contains eight rankers, three geometry networks and the CTC reader.

## Files and integrity

All ten `.pt` files are final tensor states from `vera_all30/results/` in the [verified original records](provenance/sources.sha256). `geometry.pt` contains three states. The release is intended for non-commercial research with the [FUNSD terms](https://guillaumejaume.github.io/FUNSD/work/) applying to dataset use. Obtain the source material separately. No scans, labels, OCR databases, external backbones or optimizer states are included.

Download [vera-field-models-weights-v1.zip](https://github.com/ReviveCoding/VERA-Document-Field-Extraction-and-Verification-Under-a-Fixed-OCR-Budget/releases/download/field-weights-v1/vera-field-models-weights-v1.zip) and [SHA256SUMS](https://github.com/ReviveCoding/VERA-Document-Field-Extraction-and-Verification-Under-a-Fixed-OCR-Budget/releases/download/field-weights-v1/SHA256SUMS) to a separate directory. From a clean checkout of this tag, run the following commands in a Linux shell. Set ASSETS to that directory and use an empty output directory.

~~~sh
ASSETS=/path/to/downloads
(cd "$ASSETS" && sha256sum -c SHA256SUMS) || exit 1
python -m zipfile -e "$ASSETS/vera-field-models-weights-v1.zip" weights
(cd weights && sha256sum -c CHECKSUMS.txt) || exit 1
~~~

## Inference and evaluation

Use Python 3.11 or newer. The first call exercises every network on generated inputs. The next two accept a single text line and a single field's candidate set.

~~~sh
python -m pip install torch numpy Pillow
python infer_fields.py weights
python infer_fields.py weights --crop line.png
python infer_fields.py weights --candidates field.npz
~~~

For one field, save the arrays returned by `vera_all30/src/featurize.py` with `np.savez('field.npz', feat=row['feat'], seq=row['seq'])`. Shapes are `(N,24)` and `(N,8,9)`. The output gives the selected zero-based candidate and sigmoid score for each arm. Geometry offsets are in units of the box scale used in `learn.py`, before clipping. The mean CTC symbol score is on a 0 to 100 scale.

Run `python tools/audit.py` from the repository root to rescore stored outcomes. For a full replay, follow [the original run order](docs/original_run.txt) in a separate copy with the licensed inputs. Put the ten `.pt` files under `vera_all30/results/` and use the matching feature cache and OCR records. The synthetic check is independent of that evaluation.

## Verification scope

All eight rankers and three geometry networks matched the original forward paths on eleven synthetic candidates, including a repeated step. The CTC reader loaded and decoded a synthetic crop. The record audit checks 318 archived measurement files. Full image-level evaluation still requires the original inputs and OCR pipeline.
