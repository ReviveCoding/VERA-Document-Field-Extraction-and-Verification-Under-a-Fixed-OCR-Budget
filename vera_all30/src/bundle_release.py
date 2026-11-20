from pathlib import Path
import csv,hashlib,json,shutil,zipfile,gzip
root=Path(__file__).resolve().parents[2];home=root/'vera_all30';res=home/'results';cache=home/'cache';out=root/'outputs/vera_resumed'
def main():
    report=out/'VERA_Original_Experiments_KO.md';target=out/'VERA_Original_Experiments_Records.zip';temp=target.with_suffix('.part')
    assert report.exists() and (res/'verified_original.json').exists()
    paths={}
    def add(p,arc=None):
        if p.is_file():paths[arc or str(p.relative_to(root))]=p
    for f in (home/'src').glob('*.py'):add(f)
    for f in res.iterdir():
        if f.name not in ['completed_locator_cells.csv','locator_fields_in_progress.jsonl.gz','field_records_before_geo.jsonl.gz','policy_before_geo.json'] and not f.name.endswith('.part'):add(f)
    for d in [root/'vera_next/src',root/'vera_execution/scripts']:
        for f in d.glob('*.py'):add(f)
    for p in [home/'run_python.sh',home/'serial_models.py',root/'vera_next/base/funsd.zip',root/'vera_next/results/external_ocr_timing.jsonl',root/'vera_next/results/ocr_replication_pages.csv',root/'vera_next/results/ocr_replication_cases.csv',root/'vera_next/external/data/inputs.jsonl',root/'vera_next/external/gold.json',cache/'linker.joblib',cache/'historical_linker.joblib',cache/'reads.sqlite']:add(p)
    for p in [home/'full_grid_worker.py',cache/'extra_reads.sqlite',home/'logs/grid_extra.log']:add(p)
    for d in [cache/'geo',cache/'pages',cache/'geo_groups']:
        for f in d.glob('*.gz'):add(f)
    for f in cache.glob('*.json.gz'):add(f)
    for f in (home/'assets').glob('*meta.json'):add(f)
    add(home/'assets/geo_digests.json')
    for d in [home/'assets/registration-form',home/'assets/ad-buy-form']:
        for p in d.rglob('*'):
            if p.is_file() and (p.suffix in ('.pdf','.json')):add(p)
    for p in (home/'assets/geo_src').rglob('*'):
        if p.is_file() and '__pycache__' not in p.parts:add(p)
    for p in (home/'assets/trocr').iterdir():
        if p.is_file() and p.suffix!='.safetensors':add(p)
    for q in (cache/'images').glob('vrdu*.png'):add(q)
    for p in (home/'logs').glob('*.log'):
        if p.name in ['actions.log','fit.log','ctc_serial.log','ctc_infer.log','trocr_serial.log','menu_base.log','region_pre.log','menu_pair.log','historic.log','menu_geo.log','geo_final.log','geo_validated.log']:add(p)
    add(home/'logs/model_attempts.jsonl')
    add(report,'VERA_Original_Experiments_KO.md');add(out/'VERA_Executed_Field_Experiments_2026-11-20.zip','prior/VERA_Executed_Field_Experiments_2026-11-20.zip')
    readme="""VERA original document extraction experiments

Run the independent record audit from the extracted archive:
  python vera_all30/src/audit_original.py

The complete primary field table is vera_all30/results/field_records.jsonl.gz.
arm_summary.csv, paired_contrasts.csv, localization_reading.csv, external_subgroups.csv, time_budget_replay.csv and the physical invocation logs are in the same directory. Runtime model weights trained here and the reader/route model fits are included in results. The previously executed 994-record study is preserved byte for byte in prior/. The historical arm 03 per-item ledger was unavailable. Historical 73/429 is recorded separately from the measured reconstruction 03R.

The cache/reads.sqlite contains raw OCR, elapsed seconds, neural batch identities and the write journal. Re-scoring completed model outputs uses no new OCR calls. Run score_arms.py, analyze.py and audit_original.py using run_python.sh and the indicated environment. The truly portable independent audit needs only the standard library.

The predeclared primary arm 29 contains seven choices. A secondary fully crossed comparison adds the one missing action (ABC location 15 with official TrOCR). The secondary per-field policy records, all eight candidate reads for every field, paired comparison, and extra physical region/batch ledgers are joint_full_grid_records.jsonl.gz, full_grid_candidate_fields.csv.gz, joint_full_grid_comparison.csv, full_grid_extra_reads.csv.gz, and full_grid_extra_batches.csv.gz. All are in vera_all30/results/. Extra physical rows live in a separate cache/extra_reads.sqlite. Use neural_reads.py trocr15 and full_grid.py to reproduce this addendum. The locked external policy 30 is unchanged.

To restore pixel inputs with no network, run python vera_all30/src/restore_images.py. It copies the required original FUNSD PNGs into vera_all30/cache/images/. The fixed VRDU first page rasters and original PDF files are included. Page transcripts with image sizes, OCR boxes and full-page scan times are in cache/pages/. The label manifest is for scoring and training only. The fit/gate/select/test status of every question is recorded.

Recreating heavy public weights requires the official sources pinned in source_audit.json. The archive includes GeoLayoutLM source, pinned source manifests, configuration and vocabulary, and TrOCR's processor and configuration. The official external weight tensors are omitted for size. Download the indicated verified weights to vera_all30/assets; precision.py converts the official Geo .pt into geo_bf16.safetensors. Existing local weight files are reusable. The runnable source never updates an external repository. Core tools in this run were CPU PyTorch 2.10, torchvision 0.25, transformers 4.49.0 for TrOCR, and stock Tesseract 5. Install transformers 4.17.0 and timm 0.9.16 separately under vera_all30/assets/geo_deps/ for the official Geo code. Use run_python.sh with a Python environment providing numpy, scipy, scikit-learn, pandas, Pillow, PyMuPDF, joblib, safetensors, huggingface_hub, tokenizers, sentencepiece, requests and tqdm. Runtime-specific discovery paths in the shell wrapper can be replaced with your installations.

Replay order once page caches exist: featurize.py, readable.py, interventions.py, learn.py, geo_inputs.py, assemble.py pairfit, assemble.py base, assemble.py pair, ctc.py, neural_reads.py ctc, neural_reads.py trocr, geo_complete.py, assemble.py geo_funsd, assemble.py geo, historical.py, score_arms.py --available, lock_transfer.py, score_arms.py, analyze.py, cost_ledger.py, audit_original.py. The independent baseline cross-checks and decision fingerprint are preserved under results/. Retain reads.sqlite to reuse scans. The checkpointed source batch pipeline includes a separate pre-pass (regions.py) for the fixed FUNSD arms. Run it before assemble.py base when starting with an empty OCR cache. Exact original assets may require the historical source package linked from the conversation if rebuilding the page manifests from scratch.

Runtime costs distinguish shared full-page scans, raw physical region calls, batch-attributed time, model training, and retrospective equal-time replays. Scientific observations reported here are conditional on the declared splits, prior test exposure and a single primary training seed. Hash every file with SHA256SUMS.txt to verify the distributed contents.
"""
    with temp.open('r+b' if temp.exists() else 'w+b') as output:
        with zipfile.ZipFile(output,'w',zipfile.ZIP_DEFLATED,compresslevel=4,allowZip64=True) as z:
            hashes=[]
            for name,f in sorted(paths.items()):
                data=f.read_bytes();hashes.append(hashlib.sha256(data).hexdigest()+'  '+name);z.writestr(name,data)
            z.writestr('README.txt',readme);hashes.append(hashlib.sha256(readme.encode()).hexdigest()+'  README.txt')
            z.writestr('SHA256SUMS.txt','\n'.join(hashes)+'\n')
        output.truncate(output.tell())
    temp.replace(target)
    with zipfile.ZipFile(target) as z:
        assert not z.testzip()
        for entry in z.read('SHA256SUMS.txt').decode().splitlines():
            sig,name=entry.split('  ',1);assert hashlib.sha256(z.read(name)).hexdigest()==sig
    print(target,target.stat().st_size)
if __name__=='__main__':main()
