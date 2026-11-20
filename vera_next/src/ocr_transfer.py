"""Time on-source OCR acquisition on every calibration page; test availability under common legacy retrieval."""
import csv,hashlib,io,json,os,subprocess,sys,time
from pathlib import Path
from PIL import Image
from evidence import HERE,BASE,RES,readj,support,writej
from doc_inputs import retrieve
rows=[r for r in readj(BASE/'data/inputs.jsonl') if r['split']=='cal']
refs=json.loads((BASE/'data/gold.json').read_text());out=[];ins=[];seen={}
for r in rows:
    p=r['page']
    if p not in seen:
        path=BASE/'data/images'/(p+'.img');w,h=Image.open(path).size;t=time.perf_counter()
        data=subprocess.check_output(['tesseract',str(path),'stdout','-l','eng','--psm','3','tsv'],stderr=subprocess.DEVNULL,env={**os.environ,'OMP_THREAD_LIMIT':'1'})
        spent=time.perf_counter()-t;ss=[];bb=[]
        for v in csv.DictReader(io.StringIO(data.decode()),delimiter='\t',quoting=csv.QUOTE_NONE):
            text=(v['text'] or '').strip()
            if v['level']!='5' or not text:continue
            x,y,ww,hh=[int(v[k]) for k in ['left','top','width','height']];ss.append(text);bb.append([1000*x/w,1000*y/h,1000*(x+ww)/w,1000*(y+hh)/h])
        seen[p]=(ss,bb);out.append(dict(page=p,seconds=spent,words=len(ss)))
    ws,bb=seen[p];ctx,*_=retrieve(r['q'],ws,bb);g=refs[r['id']]
    ins.append(dict(id=r['id'],page=p,group=r['group'],input_page=int(any(support(x,' '.join(r['ocr'])) for x in g)),tess_page=int(any(support(x,' '.join(ws)) for x in g)),input_ctx=int(any(support(x,r['context']) for x in g)),tess_ctx=int(any(support(x,ctx) for x in g))))
writej('cal_ocr_cost.jsonl',out);writej('cal_ocr_transfer.jsonl',ins)
def imagehash(path):
    im=Image.open(path).convert('RGB');h=hashlib.sha256(str(im.size).encode());h.update(im.tobytes());return h.hexdigest()
basehashes={imagehash(p) for p in (BASE/'data/images').glob('*.img')}
ext={p.stem:imagehash(p) for p in (HERE/'external/data/images').glob('*.img')}
(RES/'pixel_overlap.json').write_text(json.dumps(dict(original=len(basehashes),funsd=len(ext),unique_funsd=len(set(ext.values())),exact_pages=[p for p,k in ext.items() if k in basehashes])))
print(len(out),len(ins),flush=True)
