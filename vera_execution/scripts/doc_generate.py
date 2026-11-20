"""Offline open VLM generation; reference answers never loaded by this module."""
import argparse, json, os, time, resource
from pathlib import Path
from statistics import mean
import numpy as np
from PIL import Image,ImageOps
import torch
from transformers import AutoProcessor,AutoModelForImageTextToText
from doc_inputs import ROOT, INPUT, key
METHODS=('V','VO','O','copy','irrelevant','crop','blank')
def prompt(proc,r,arm,alternate):
    q=r['q']; context=r['context']
    im=None
    if arm!='O':
        im=Image.open(ROOT/'data'/'images'/(r['page']+'.img')).convert('RGB')
        if arm=='crop' and r['near']:
            arr=np.array([r['boxes'][i] for i in r['near']],float)
            # The dataset stores coordinates on a 0..1000 scale.
            x0,y0=arr[:,:2].min(0);x1,y1=arr[:,2:].max(0)
            x0=max(0,(x0-80)/1000);x1=min(1,(x1+80)/1000)
            y0=max(0,(y0-65)/1000);y1=min(1,(y1+65)/1000)
            if x1>x0 and y1>y0: im=im.crop((x0*im.width,y0*im.height,x1*im.width,y1*im.height))
        im=ImageOps.pad(im,(512,512),method=Image.Resampling.LANCZOS,color='white')
        if arm=='blank':im=Image.new('RGB',(512,512),'white')
    if arm=='copy':context=(context+' '+context)
    if arm=='irrelevant':context=alternate
    instruction="Question: "+q+" Reply with only the short answer."
    if arm in ('VO','O','copy','irrelevant'):
        instruction='Document OCR excerpts: '+context+'\n'+instruction
    content=([{'type':'image'}] if im is not None else [])+[{'type':'text','text':instruction}]
    msg=proc.apply_chat_template([{'role':'user','content':content}],add_generation_prompt=True,tokenize=False)
    return msg,im
def main():
    a=argparse.ArgumentParser();a.add_argument('--arms',nargs='+',default=list(METHODS));a.add_argument('--batch',type=int,default=6);a.add_argument('--threads',type=int,default=5);o=a.parse_args()
    torch.set_num_threads(o.threads);torch.set_num_interop_threads(1)
    print('starting offline model',flush=True)
    path=str(INPUT/'model');proc=AutoProcessor.from_pretrained(path,local_files_only=True);proc.tokenizer.padding_side='left'
    proc.image_processor.do_image_splitting=False;proc.image_processor.size={'longest_edge':512}
    model=AutoModelForImageTextToText.from_pretrained(path,local_files_only=True,dtype=torch.bfloat16,attn_implementation='sdpa').eval()
    print('loaded weights',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss//1024,flush=True)
    rows=[json.loads(l) for l in (ROOT/'data'/'inputs.jsonl').read_text().splitlines()]
    tests=sorted([r for r in rows if r['split']=='test'],key=lambda r:key('diag'+r['id']))
    ref=sorted([r for r in rows if r['split']=='fit'],key=lambda r:key('irrelevant'+r['id']))
    path=ROOT/'results'/'doc_generations.jsonl'; seen=set()
    vision_cache={}
    def embedding(batch,keys):
        missing={}
        for j,k in enumerate(keys):
            if k not in vision_cache:missing.setdefault(k,j)
        if missing:
            for k,j in missing.items():
                enc=model.model.get_image_features(batch.pixel_values[j:j+1],batch.pixel_attention_mask[j:j+1])
                vision_cache[k]=enc[0].clone()
        del batch['pixel_values'];del batch['pixel_attention_mask']
        batch['image_hidden_states']=torch.stack([vision_cache[k] for k in keys])
        return len(missing)
    if path.exists():seen={(r['id'],r['arm']) for r in map(json.loads,path.read_text().splitlines())}
    print('inputs ready',len(rows),resource.getrusage(resource.RUSAGE_SELF).ru_maxrss//1024,flush=True)
    with path.open('a',buffering=1) as f,torch.inference_mode():
        for arm in o.arms:
            subset=rows if arm in ('V','VO','O') else tests[:64]
            work=sorted((r for r in subset if (r['id'],arm) not in seen),key=lambda r:len(r['context']) if arm in ('O','VO') else len(r['q']))
            for start in range(0,len(work),o.batch):
                chunk=work[start:start+o.batch]; begin=time.perf_counter()
                pairs=[prompt(proc,r,arm,ref[key(r['id'])%len(ref)]['context']) for r in chunk]
                kwargs={'text':[x[0] for x in pairs],'return_tensors':'pt','padding':True}
                if pairs[0][1] is not None: kwargs['images']=[[x[1]] for x in pairs]
                batch=proc(**kwargs).to(dtype=torch.bfloat16)
                io_done=time.perf_counter()
                cache_misses=0
                if start==0:print(arm,'input',list(batch.input_ids.shape),list(batch.pixel_values.shape) if 'pixel_values' in batch else '',flush=True)
                if 'pixel_values' in batch:
                    cache_misses=embedding(batch,[r['id']+'-crop' if arm=='crop' else 'blank' if arm=='blank' else r['page'] for r in chunk])
                result=model.generate(**batch,max_new_tokens=12,do_sample=False,return_dict_in_generate=True,output_scores=True,pad_token_id=proc.tokenizer.pad_token_id)
                ids=result.sequences[:,batch.input_ids.shape[1]:]; scores=torch.stack(result.scores,dim=1).float().softmax(-1).gather(-1,ids.unsqueeze(-1)).squeeze(-1).numpy()
                duration=time.perf_counter()-begin
                for j,r in enumerate(chunk):
                    seq=ids[j].tolist(); legit=[]
                    for t,pt in zip(seq,scores[j]):
                        if t in proc.tokenizer.all_special_ids:break
                        legit.append(float(pt))
                    ans=proc.tokenizer.decode(seq,skip_special_tokens=True).strip()
                    f.write(json.dumps(dict(id=r['id'],arm=arm,answer=ans,confidence=float(np.exp(np.log(np.clip(legit,1e-8,1)).mean())) if legit else 0.,tokens=len(legit),batch_s=duration,batch_n=len(chunk),preprocess_s=io_done-begin,cache_misses=cache_misses,batch_id=f'{arm}-{start}',rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024),ensure_ascii=False)+'\n')
                if start%max(o.batch*12,1)==0:print(arm,start+len(chunk),'/',len(work),'batch_seconds',round(duration,2),flush=True)
            print('completed',arm,'new',len(work),flush=True)
if __name__=='__main__':main()
