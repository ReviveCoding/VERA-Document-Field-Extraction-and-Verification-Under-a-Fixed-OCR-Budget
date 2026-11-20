import csv,gzip,hashlib,io,json,math,os,re,sys,time,zipfile
from collections import defaultdict
from pathlib import Path
import numpy as np
from PIL import Image
HOME30=Path(__file__).resolve().parents[1]
ROOT=HOME30.parent
LEG=ROOT/'vera_next'
sys.path.insert(0,str(LEG/'src'))
from field_linker import train,features,proposals,anchors,answer_overlap,key,plain,tokens,qtype
from measure import inputs,scores
from ocr_repair import scan
CACHE=HOME30/'cache';AS=HOME30/'assets';RES=HOME30/'results'
for d in [CACHE/'pages',CACHE/'images',CACHE/'features',RES]:d.mkdir(exist_ok=True,parents=True)
def jwrite(p,obj):
    p=Path(p);p.parent.mkdir(exist_ok=True,parents=True);t=p.with_suffix(p.suffix+'.part')
    if p.suffix=='.gz':
        with gzip.open(t,'wt',encoding='utf8') as f:json.dump(obj,f,ensure_ascii=False)
    else:t.write_text(json.dumps(obj,ensure_ascii=False))
    t.replace(p)
def jread(p):
    p=Path(p)
    if p.suffix=='.gz':
        with gzip.open(p,'rt',encoding='utf8') as f:return json.load(f)
    return json.loads(p.read_text())
def records(p):
    with open(p) as f:return list(csv.DictReader(f))
def stable(s):return hashlib.sha256(s.encode()).hexdigest()
def bbox_crop(b,w,h):
    return (max(0,math.floor((b[0]-.006)*w)),max(0,math.floor((b[1]-.004)*h)),min(w,math.ceil((b[2]+.006)*w)),min(h,math.ceil((b[3]+.004)*h)))
def right_crop(b,w):
    l,t,r,d=b;e=max(1,round(min(.70*(d-t),.035*w)));width=min(w,r-l+2*e);x=max(0,min(w-width,l));return (x,t,x+width,d)
def guard(raw,conf,fallback):return raw if raw and conf>=75 else fallback
def overlap(a,b):return max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
def area(b):return max(1.e-9,(b[2]-b[0])*(b[3]-b[1]))
def readpage(page):return jread(CACHE/'pages'/(page+'.json.gz'))
def img(page):return Image.open(CACHE/'images'/(page+'.png')).convert('L')
def linker():
    import joblib
    path=CACHE/'linker.joblib'
    if path.exists():return joblib.load(path)
    held={r['page'] for r in records(LEG/'results/ocr_replication_pages.csv')}
    model=train(held,str(RES/'linker_fit.json'));joblib.dump(model,path);return model
def qtext(label):return 'What is the value of the field "'+label.strip().rstrip(':')+'"?'
def entities_pairs(form):
    e={v['id']:v for v in form};pairs=defaultdict(set)
    for v in form:
        for a,b in v['linking']:
            if a not in e or b not in e:continue
            if e[a]['label']=='answer' and e[b]['label']=='question':a,b=b,a
            if e[a]['label']=='question' and e[b]['label']=='answer':pairs[a].add(b)
    return e,{a:next(iter(z)) for a,z in pairs.items() if len(z)==1 and e[a]['text'].strip() and e[next(iter(z))]['text'].strip()}
