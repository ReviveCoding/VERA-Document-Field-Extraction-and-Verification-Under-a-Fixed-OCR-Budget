"""Multiple OCR passes and a predicted-region reread on the real held-out form images."""
import csv,io,json,math,os,subprocess,time
import numpy as np
import pandas as pd
from PIL import Image,ImageOps
from field_linker import train,proposals,features
from measure import *
from box_document import metrics
def scan(im,mode,scale):
    t=time.perf_counter()
    if scale!=1:im=im.resize((im.width*scale,im.height*scale),Image.Resampling.LANCZOS)
    im=ImageOps.grayscale(im);buf=io.BytesIO();im.save(buf,format='PNG')
    raw=subprocess.run(['tesseract','stdin','stdout','-l','eng','--psm',str(mode),'tsv'],input=buf.getvalue(),stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,env={**os.environ,'OMP_THREAD_LIMIT':'1'},check=True).stdout
    words=[];boxes=[];confidence=[]
    for z in csv.DictReader(io.StringIO(raw.decode()),delimiter='\t',quoting=csv.QUOTE_NONE):
        txt=(z['text'] or '').strip()
        if z['level']!='5' or not txt:continue
        x,y,w,h=[int(z[j]) for j in ['left','top','width','height']];words.append(txt);boxes.append([1000*x/im.width,1000*y/im.height,1000*(x+w)/im.width,1000*(y+h)/im.height]);confidence.append(float(z['conf']))
    return words,boxes,confidence,time.perf_counter()-t
def region(im,b):
    w,h=im.size;dx=.006;dy=.004
    bb=[max(0,math.floor((b[0]-dx)*w)),max(0,math.floor((b[1]-dy)*h)),min(w,math.ceil((b[2]+dx)*w)),min(h,math.ceil((b[3]+dy)*h))]
    if bb[2]<=bb[0] or bb[3]<=bb[1]:return '',0.,0.
    words,_,cc,t=scan(im.crop(bb),7,3);return ' '.join(words),np.mean(cc) if cc else 0.,t
def main():
    model=train();rr=inputs('external');g=gold('external');bg=json.loads((HERE/'external/boxes.json').read_text());grouped={}
    for r in rr:grouped.setdefault(r['page'],[]).append(r)
    previous={r['page']:r for r in readj(RES/'external_ocr_timing.jsonl')};records=[];costrows=[];confidence_cache=[]
    for page,rows in grouped.items():
        im=Image.open(HERE/'external/data/images'/(page+'.img'));arms={}
        for scale,mode in [(1,3),(1,6),(1,11),(2,3),(2,6),(2,11)]:
            nm=f'x{scale}_psm{mode}'
            if nm=='x1_psm3':ws,bb,_,duration=rows[0]['ocr'],rows[0]['boxes'],[],previous[page]['seconds']
            else:ws,bb,_,duration=scan(im,mode,scale)
            costrows.append(dict(page=page,method=nm,seconds=duration))
            r={**rows[0],'ocr':ws,'boxes':bb};info=proposals(r);pagectx=' '.join(ws);arms[nm]={}
            for orig in rows:
                i=orig['id'];r['q']=orig['q'];X,ids=features(r,info)
                if len(ids):
                    pp=model.predict(X);j=int(np.argmax(pp));pick=ids[j];value,box,sc=info[0][pick],info[1][pick].tolist(),float(pp[j])
                else:value,box,sc='',None,-9
                arms[nm][i]=(value,box,sc);known=int(any(support(y,pagectx) for y in g[i]))
                confidence_cache.append(dict(id=i,page=page,method=nm,answer=value,box=box,score=sc,page_contains=known))
        for orig in rows:
            i=orig['id'];G=bg[i];pool=[v[i] for v in arms.values()];choices={k:v[i] for k,v in arms.items()}
            choices['multi_score']=max(pool,key=lambda v:v[2])
            group=lambda s:' '.join(tokens(s))
            choices['multi_agree']=max(pool,key=lambda v:v[2]+.15*sum(group(y[0])==group(v[0]) and bool(v[0]) for y in pool))
            ans,b,s=choices['x1_psm3'];txt,conf,t=region(im,b) if b is not None else ('',0.,0.);diag,dc,td=region(im,G)
            costrows.extend([dict(page=page,method='pred_roi7',seconds=t),dict(page=page,method='label_roi7',seconds=td)])
            choices['pred_roi7']=(txt,b,conf);choices['pred_roi7_guard']=(txt if conf>=75 and txt else ans,b,conf)
            choices['label_roi7']=(diag,G,dc)
            for nm,(a,box,sc) in choices.items():
                em,an=scores(a,g[i]);iou=metrics(np.array(box),np.array(G))[0] if box is not None else 0.
                records.append(dict(id=i,page=page,method=nm,answer=a,score=sc,em=em,anls=an,iou=iou))
    saveframe('ocr_repair_cases.csv',records);saveframe('ocr_pass_costs.csv',costrows);pd.DataFrame(confidence_cache).to_json(RES/'ocr_pass_outputs.jsonl',orient='records',lines=True)
    df=pd.DataFrame(records);out=[];base=df[df.method=='x1_psm3'].set_index('id');cd=pd.DataFrame(costrows).groupby('method').seconds.sum().to_dict();total=sum(cd[n] for n in cd if n.startswith('x'))
    for nm,d in df.groupby('method'):
        d=d.set_index('id');b0=base.reindex(d.index);cost=total if nm.startswith('multi') else (cd['x1_psm3']+cd['pred_roi7'] if nm.startswith('pred_') else cd[nm])
        out.append(dict(method=nm,n=len(d),correct=d.em.sum(),anls=d.anls.mean(),iou=d.iou.mean(),ocr_seconds=cost,**differences(d.em,b0.em,d.page)))
    saveframe('ocr_repair_summary.csv',out);print(pd.DataFrame(out).to_string(index=False),flush=True)
if __name__=='__main__':main()
