"""Resumable complete public-data benchmark, using only verified inputs already present."""
from pathlib import Path
import os,sys,subprocess,time,collections,json,argparse
ROOT=Path(__file__).resolve().parents[1];S=ROOT/'scripts';out=ROOT/'results';py=sys.executable
env={**os.environ,'MALLOC_ARENA_MAX':'1','OMP_WAIT_POLICY':'PASSIVE','OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'3','MKL_NUM_THREADS':'3','ONEDNN_PRIMITIVE_CACHE_CAPACITY':'2','DNNL_PRIMITIVE_CACHE_CAPACITY':'2','HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1','TOKENIZERS_PARALLELISM':'false'}
def go(cmd,logname,progress=None):
    stalled=0
    for attempt in range(160):
        before=progress() if progress else 0
        with (ROOT/'logs'/logname).open('a',buffering=1) as log:
            print('start',attempt,time.time(),cmd,file=log,flush=True)
            ret=subprocess.run(cmd,env=env,stdout=log,stderr=log).returncode
        if ret==0:return
        if ret not in (-9,137,-15,143):raise SystemExit(f'{logname} exited {ret}')
        after=progress() if progress else 0;stalled=0 if after>before else stalled+1
        if stalled>6:raise SystemExit(f'{logname}: resource interrupt without continued progress')
        time.sleep(3)
def count(path):return sum(1 for _ in path.open()) if path.exists() else 0
def main():
    p=argparse.ArgumentParser();p.add_argument('--stage',choices=['all','vision','decode','code','score'],default='all');p.add_argument('--arms',nargs='+',default=['V','VO','O','copy','irrelevant','crop','blank']);p.add_argument('--ready-only',action='store_true');p.add_argument('--split',nargs='+');p.add_argument('--batch',type=int,default=10);p.add_argument('--threads',type=int,default=3);z=p.parse_args()
    env['OMP_NUM_THREADS']=str(z.threads);env['MKL_NUM_THREADS']=str(z.threads)
    if z.stage in ['all','vision']:
        go([py,str(S/'vision_low_memory.py'),'--threads',str(z.threads)],'vision_final.txt',lambda:len(list((ROOT/'data'/'image_vectors').glob('*.pt'))))
    if z.stage in ['all','decode']:
        go([py,str(S/'split_inference.py'),'decode','--threads',str(z.threads),'--batch',str(z.batch),'--priority','--arms',*z.arms]+(['--ready-only'] if z.ready_only else [])+(['--split',*z.split] if z.split else []),'decode_final.txt',lambda:count(out/'doc_generations.jsonl'))
    if z.stage in ['all','code']:
        go([py,str(S/'code_transfer.py')],'code_final.txt',lambda:len(list((ROOT/'data'/'code_features').glob('*.pt'))))
    if z.stage in ['all','score']:
        go([py,str(S/'doc_score.py')],'doc_score.txt')
if __name__=='__main__':main()
