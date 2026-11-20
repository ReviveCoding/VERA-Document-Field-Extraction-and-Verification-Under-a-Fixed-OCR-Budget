"""Repeat the stored VERA follow-up, using the pinned baseline input assets."""
import argparse,hashlib,os,shutil,subprocess,sys,zipfile
from pathlib import Path
HERE=Path(__file__).resolve().parents[1];SRC=HERE/'src'
p=argparse.ArgumentParser(description=__doc__);p.add_argument('--base',type=Path,required=True,help='Reproduced vera_execution directory with raw DocVQA and model assets');p.add_argument('--funsd-zip',type=Path,required=True);p.add_argument('--regenerate',action='store_true',help='Regenerate all 2,860 predictions using the frozen checkpoint');a=p.parse_args();base=a.base.resolve()
assert (base/'data/inputs.jsonl').is_file() and (base/'data/gold.json').is_file()
if hashlib.sha256(a.funsd_zip.read_bytes()).hexdigest()!='c31735649e4f441bcbb4fd0f379574f7520b42286e80b01d80b445649d54761f':raise ValueError('FUNSD archive hash mismatch')
(HERE/'base').mkdir(exist_ok=True);dest=HERE/'base/funsd.zip'
if dest.resolve()!=a.funsd_zip.resolve() and not dest.is_file():shutil.copyfile(a.funsd_zip,dest)
env={**os.environ,'VERA_BASE':str(base),'OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','MKL_NUM_THREADS':'1','HF_HUB_OFFLINE':'1','TOKENIZERS_PARALLELISM':'false','MALLOC_ARENA_MAX':'1'}
def run(file,*args):subprocess.run([sys.executable,str(SRC/(file+'.py')),*args],env=env,check=True)
for sp in ['dev','cal','test','external']:
    d=HERE/sp; (d/'data').mkdir(parents=True,exist_ok=True);(d/'results').mkdir(exist_ok=True)
    if sp!='external':
        for nm in ['images','image_vectors','text_model']:
            link=d/'data'/nm
            if not link.exists():link.symlink_to(base/'data'/nm)
        (d/'data/detail_tiles').mkdir(exist_ok=True)
    if a.regenerate:
        for fp in (d/'results').glob('pred_*.jsonl'):fp.unlink()
run('external','prepare');run('evidence')
if a.regenerate:
    run('external','global')
    for sp in ['dev','cal','test','external']:
        run('inference',sp,'encode')
        for arm in ['visual','legacy','ranked','copy']:run('inference',sp,arm)
for f in ['ocr_transfer','code_probes','planner_refinement','field_linker','ocr_repair','ocr_replication','location','policies','risk_agreement','source_sensitivity','matched_retrieval','diagnostics']:run(f)
run('verify','--skip-manifest')
