import sys,time,json,gzip,sqlite3
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from functools import lru_cache
home=Path(__file__).resolve().parents[1];cache=home/'cache';res=home/'results'

@lru_cache(maxsize=4)
def pageim(p):
    return Image.open(cache/'images'/(p+'.png')).convert('L')
def trocr():
    from transformers import TrOCRProcessor,VisionEncoderDecoderModel
    path=home/'assets/trocr'
    proc=TrOCRProcessor.from_pretrained(path,local_files_only=True)
    model=VisionEncoderDecoderModel.from_pretrained(path,local_files_only=True,torch_dtype=torch.bfloat16,use_safetensors=True).eval()
    specials=set(proc.tokenizer.all_special_ids)
    def read(images):
        pix=proc(images=[im.convert('RGB') for im in images],return_tensors='pt').pixel_values.to(torch.bfloat16)
        with torch.inference_mode(),torch.autocast(device_type='cpu',dtype=torch.bfloat16,cache_enabled=False):
            pred=model.generate(pix,do_sample=False,num_beams=1,use_cache=True,max_new_tokens=64,return_dict_in_generate=True,output_scores=True)
        texts=proc.batch_decode(pred.sequences,skip_special_tokens=True)
        conf=[[] for _ in texts]
        for step,logits in enumerate(pred.scores):
            ids=pred.sequences[:,step+1]
            pr=logits.float().softmax(-1).gather(1,ids.view(-1,1))[:,0].tolist()
            for n,(idx,score) in enumerate(zip(ids.tolist(),pr)):
                if idx not in specials:conf[n].append(score)
        return [(s,100*sum(c)/len(c) if c else 0.) for s,c in zip(texts,conf)]
    return read

def ctc_fn():
    from ctc import Reader,tensor,decode
    model=Reader();model.load_state_dict(torch.load(res/'ctc.pt',map_location='cpu',weights_only=True));model.eval()
    def read(images):
        x=torch.from_numpy(np.stack([tensor(im) for im in images])).float().unsqueeze(1)/255
        with torch.inference_mode():return decode(model(x))
    return read

def main():
    extra=sys.argv[1]=='trocr15';mode='trocr' if extra else sys.argv[1];torch.set_num_threads(2)
    c=sqlite3.connect(cache/('extra_reads.sqlite' if extra else 'reads.sqlite'),timeout=90)
    if extra:c.execute('create table if not exists reads(page text,rect text,reader text,raw text,conf real,secs real,primary key(page,rect,reader))')
    c.execute('create table if not exists batches(reader text,batch_id text,examples integer,seconds real,primary key(reader,batch_id))')
    menu=json.load(gzip.open(cache/'menu_base.json.gz','rt'))
    items=json.load(gzip.open(cache/'actions.json.gz','rt'))
    keys=['15'] if extra else ['02','15'] if mode=='ctc' else ['02']
    tasks=sorted({(row['page'],tuple(menu[row['id']][k]['rect'])) for row in items for k in keys})
    done={(p,tuple(map(int,r.split(',')))) for p,r in c.execute('select page,rect from reads where reader=?',(mode,))}
    if extra:
        old=sqlite3.connect(cache/'reads.sqlite');done.update((p,tuple(map(int,r.split(',')))) for p,r in old.execute('select page,rect from reads where reader=?',(mode,)));old.close()
    jobs=[k for k in tasks if k not in done]
    if not jobs:return
    size=20 if mode=='ctc' else 4
    run=ctc_fn() if mode=='ctc' else trocr()
    print('loaded',mode,len(jobs),flush=True)
    for j in range(0,len(jobs),size):
        batch=jobs[j:j+size];ims=[pageim(p).crop(rect) for p,rect in batch];tic=time.perf_counter()
        out=run(ims);sec=time.perf_counter()-tic
        assert len(batch)==len(out)
        c.executemany('insert or ignore into reads values(?,?,?,?,?,?)',[(p,','.join(map(str,rect)),mode,t,float(conf),sec/len(batch)) for (p,rect),(t,conf) in zip(batch,out)])
        key=batch[0][0]+':'+','.join(map(str,batch[0][1]))
        c.execute('insert or ignore into batches values(?,?,?,?)',(mode,key,len(batch),sec));c.commit()
        if j%40==0:print(j+len(batch),len(jobs),round(sec,2),flush=True)
    c.close()
if __name__=='__main__':main()
