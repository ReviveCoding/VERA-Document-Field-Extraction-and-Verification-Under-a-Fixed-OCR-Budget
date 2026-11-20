"""Reuse the frozen baseline decoder and reconstruct its prompts with controlled changes."""
import argparse,json,os,sys
from pathlib import Path
# Keep independent decoder workers within a shared memory budget, including resumed runs.
import fcntl,tempfile,time
job_name='-'.join(sys.argv[1:3])
if not job_name.replace('-','').isalnum():raise ValueError(job_name)
job_lock=open(Path(tempfile.gettempdir())/('vera-67eba857-job-'+job_name+'.lock'),'a')
fcntl.flock(job_lock,fcntl.LOCK_EX)
held=None
while held is None:
    for slot in range(2):
        candidate=open(Path(tempfile.gettempdir())/('vera-67eba857-inference-'+str(slot)+'.lock'),'a')
        try:
            fcntl.flock(candidate,fcntl.LOCK_EX|fcntl.LOCK_NB);held=candidate;break
        except BlockingIOError:
            candidate.close()
    if held is None:time.sleep(2)
import torch
HERE=Path(__file__).resolve().parents[1]
BASE=Path(os.getenv('VERA_BASE',HERE.parent/'vera_execution'))
sys.path.insert(0,str(BASE/'scripts'))
import multitile
from split_inference import key
p=argparse.ArgumentParser()
p.add_argument('dataset');p.add_argument('arm',choices=['encode','visual','legacy','ranked','copy'])
args=p.parse_args()
dataset=HERE/args.dataset
multitile.ROOT=dataset
rows=[r for r in map(json.loads,(BASE/'data/inputs.jsonl').open()) if r['split']==args.dataset] if args.dataset in ['cal','dev','test'] else list(map(json.loads,(dataset/'inputs.jsonl').open()))
rows.sort(key=lambda r:key('diag'+r['id']))
torch.set_num_threads(3 if args.arm=='encode' else 1);torch.set_num_interop_threads(1)
if args.arm=='encode':
    multitile.enc(rows)
else:
    from types import FunctionType
    import inspect
    src=inspect.getsource(multitile.dec).replace("['global_repeated_5','detail_2x2_global']","['detail_2x2_global']")
    src=src.replace("('doc_detail_ocr_predictions.jsonl' if with_ocr else 'doc_detail_predictions.jsonl')","'pred_"+args.arm+".jsonl'")
    if args.arm in ['ranked','copy']:
        contexts={r['id']:r['selected_context'] for r in map(json.loads,(HERE/'results'/('contexts_'+args.dataset+'.jsonl')).open())}
        for r in rows:r['context']=contexts[r['id']]
    if args.arm=='copy':src=src.replace(' Reply with only the short answer.', ' Copy the exact answer to the question from the matching field. Return only its value.')
    env=vars(multitile).copy();exec(src,env);env['dec'](rows,with_ocr=args.arm!='visual')
print('completed',args.dataset,args.arm,len(rows),flush=True)
