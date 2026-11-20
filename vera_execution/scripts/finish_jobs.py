"""Sequence larger workers, using their durable per-input checkpoints."""
from pathlib import Path
import time,subprocess,sys,os
root=Path(__file__).resolve().parents[1];scripts=root/'scripts';py=sys.executable
def call(name,*args):
    print('start',name,*args,flush=True);subprocess.run([py,str(scripts/(name+'.py')),*args],check=True);print('done',name,flush=True)
def main():
    while len(list((root/'data'/'image_vectors').glob('*.pt')))<469:time.sleep(30)
    call('driver','--stage','decode','--arms','V','VO','O','--split','test','--threads','1','--batch','4')
    call('driver','--stage','code')
    call('driver','--stage','decode','--arms','V','VO','O','copy','irrelevant','crop','blank','--threads','1','--batch','4')
    for name in ['doc_score','robustness_summary','doc_partial','validate_release','make_report']:call(name)
if __name__=='__main__':main()
