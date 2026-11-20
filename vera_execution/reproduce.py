"""Repeat the completed analysis in a fresh directory. The supplied results are never overwritten."""
from pathlib import Path
import argparse,os,subprocess,shutil,sys,zipfile
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--destination',required=True,type=Path);ap.add_argument('--inputs',required=True,type=Path);ap.add_argument('--original-package',type=Path);ap.add_argument('--threads',type=int,default=1);ap.add_argument('--batch',type=int,default=4);arg=ap.parse_args()
    here=Path(__file__).resolve().parent;dest=arg.destination.resolve()
    if dest.exists() and any(dest.iterdir()):ap.error('use an empty destination')
    dest.mkdir(exist_ok=True,parents=True);(dest/'outputs').mkdir();work=dest/'vera_execution';shutil.copytree(here/'scripts',work/'scripts',ignore=shutil.ignore_patterns('__pycache__'));shutil.copytree(here/'protocol',work/'protocol')
    for n in ['logs','results','data']:(work/n).mkdir()
    (dest/'vera_session').mkdir();(dest/'vera_session'/'inputs').symlink_to(arg.inputs.resolve(),target_is_directory=True)
    archive=arg.original_package or here.parent/'upload'/'VERA_Research_Design_and_Executed_Pilots.zip';(dest/'upload').mkdir();shutil.copyfile(archive,dest/'upload'/'VERA_Research_Design_and_Executed_Pilots.zip')
    with zipfile.ZipFile(archive) as z:
        for item in z.infolist():
            if not (item.filename.startswith(('src/','protocol/')) or item.filename in ('run_all.py','requirements.txt')):continue
            assert not Path(item.filename).is_absolute() and '..' not in Path(item.filename).parts
            z.extract(item,work/'pilot_rerun')
    for n in ['models','results']:(work/'pilot_rerun'/n).mkdir(exist_ok=True)
    env={**os.environ,'MALLOC_ARENA_MAX':'1','OMP_WAIT_POLICY':'PASSIVE','OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'2','MKL_NUM_THREADS':'2','ONEDNN_PRIMITIVE_CACHE_CAPACITY':'1','DNNL_PRIMITIVE_CACHE_CAPACITY':'1','TRANSFORMERS_OFFLINE':'1','HF_HUB_OFFLINE':'1','TOKENIZERS_PARALLELISM':'false'}
    def run(file,*args,log=None):
        with (work/'logs'/(log or (file.stem+'.txt'))).open('w') as f:subprocess.run([sys.executable,str(file),*args],env=env,check=True,stdout=f,stderr=subprocess.STDOUT)
    s=work/'scripts';run(work/'pilot_rerun'/'run_all.py',log='pilot_rerun.txt')
    for f in ['doc_inputs','prepare_weights','compare_pilots','bench_components','serving','ocr_span','box_document']:run(s/(f+'.py'))
    # Produce two independent reference tensors before checking the memory-efficient implementation.
    run(s/'split_inference.py','vision','--limit','2','--threads',str(arg.threads))
    run(s/'driver.py','--stage','vision','--threads',str(arg.threads))
    run(s/'driver.py','--stage','decode','--arms','V','VO','O','--split','test','--threads',str(arg.threads),'--batch',str(arg.batch))
    run(s/'driver.py','--stage','decode','--threads',str(arg.threads),'--batch',str(arg.batch))
    run(s/'code_transfer.py');run(s/'code_sequential.py');run(s/'doc_score.py');run(s/'robustness_summary.py');run(s/'doc_partial.py');run(s/'validate_release.py');run(s/'finish_detail.py')
if __name__=='__main__':main()
