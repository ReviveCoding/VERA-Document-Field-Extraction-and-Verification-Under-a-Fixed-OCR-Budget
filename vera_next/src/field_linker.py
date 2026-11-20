"""Extract a form field using candidate words and spatial relations to the query label."""
import io,json,math,re,zipfile
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.ensemble import HistGradientBoostingRegressor
from policies import fields
from measure import *
from box_document import metrics
def bbox(boxes,ids):
    b=boxes[np.asarray(ids)];return np.r_[b[:,:2].min(0),b[:,2:].max(0)]
def union(c,d):
    return np.r_[np.minimum(c[:2],d[:2]),np.maximum(c[2:],d[2:])]
def proposals(r):
    words=r['ocr'];bb=np.array(r['boxes'],float).reshape(-1,4)/1000;rows=[]
    for i in sorted(range(len(bb)),key=lambda i:((bb[i,1]+bb[i,3])/2,bb[i,0])):
        cx,cy=(bb[i,:2]+bb[i,2:])/2;hh=max(.006,bb[i,3]-bb[i,1]);near=[(abs(z[0]-cy),j) for j,z in enumerate(rows[-5:]) if abs(z[0]-cy)<.55*min(hh,max(z[1],.009))]
        if near:
            _,j=min(near);offset=max(0,len(rows)-5);z=rows[offset+j];z[2].append(i);z[0]=float(np.mean([(bb[t,1]+bb[t,3])/2 for t in z[2]]))
        else:rows.append([cy,hh,[i]])
    raw={}
    def add(ids,kind):
        if not ids:return
        a=tuple(ids)
        if a not in raw:raw[a]=kind
    groups=[]
    for _,_,ids in rows:
        ids.sort(key=lambda i:bb[i,0]);run=[]
        for i in ids:
            if run and bb[i,0]-bb[run[-1],2]>max(.025,1.85*(bb[i,3]-bb[i,1])):
                groups.append(run);run=[]
            run.append(i)
        if run:groups.append(run)
    for j,ids in enumerate(groups):
        add(ids,0)
        for n,i in enumerate(ids):
            add([i],1)
            if ':' in words[i] or words[i].rstrip().endswith('?'):add(ids[n+1:],2);add(ids[:n+1],2)
        if j+1<len(groups) and len(ids)+len(groups[j+1])<=20:
            a=bbox(bb,ids);b=bbox(bb,groups[j+1])
            if -.008<b[1]-a[3]<.038 and abs(b[0]-a[0])<.065:add(ids+groups[j+1],3)
    if not raw:return [],np.zeros((0,4)),[],[],bb
    ids=list(raw);return [' '.join(words[i] for i in a) for a in ids],np.array([bbox(bb,a) for a in ids]),ids,list(raw.values()),bb
def anchors(r,info):
    strs,bb,ids,kind,wb=info;qs=re.findall(r'"([^"]+)"',r['q']);target=tokens(qs[0] if qs else r['q']);stop=set(['what','the','name','is','of','value','field'])
    wanted=set(target) if qs else set(target)-stop
    if not wanted:wanted=set(target)
    candidates=[]
    for j,t in enumerate(strs):
        elems=tokens(t);ws=set(elems);num=len(ws&wanted)
        if not num:continue
        cover=num/max(1,len(wanted));exact=int(elems==target);contains=0
        for st in range(len(ids[j])):
            seq=[];chunk=[]
            for idx in ids[j][st:st+len(target)+1]:
                seq.extend(tokens(r['ocr'][idx]));chunk.append(idx)
                if seq==target:
                    candidates.append((3+cover,tuple(np.round(bbox(wb,chunk),4))));contains=1;break
                if len(seq)>=len(target):break
            if contains:break
        candidates.append((cover+num/max(1,len(ws))*.5+.5*exact,tuple(np.round(bb[j],4))))
    if not candidates:return [(0,tuple(bb[0]))]
    out=[];seen=set()
    for score,b in sorted(candidates,reverse=True):
        if b not in seen:out.append((score,b));seen.add(b)
        if len(out)==3:break
    return out
def features(r,info):
    s,box,ids,kind,wb=info
    if not len(s):return np.zeros((0,21)),np.array([],int)
    a=anchors(r,info);x,y,x1,y1=box.T;cy=(y+y1)/2
    combined=[];q=qtype(r['q']);label=set(tokens(r['q']))-{'what','is','the','value','of','field'};char=np.array([len(i) for i in s]);count=np.array(list(map(len,ids)))
    for score,b in a:
        ax,ay,ax1,ay1=b;dx=x-ax1;dy=y-ay1;cent=cy-(ay+ay1)/2
        right=(dx>=-.014)*np.exp(-np.maximum(dx,0)/.26-np.abs(cent)/.022)
        down=(dy>=-.011)*np.exp(-np.maximum(dy,0)/.103-np.abs(x-ax)/.17)
        combined.append(np.column_stack([right,down,dx,dy,cent,np.abs(x-ax),np.full(len(x),score)]))
    D=np.stack(combined,axis=1);v=(.82*D[:,:,0]+.69*D[:,:,1])*(.15+D[:,:,6]/4)
    opt=np.argmax(v,axis=1);z=D[np.arange(len(x)),opt];over=np.array([len(label&set(tokens(u)))/max(1,len(label)) for u in s]);typ=np.array([types(u)[q] for u in s]);has=np.array([u.rstrip().endswith(':') for u in s]);digits=np.array([sum(c.isdigit() for c in u)/max(1,len(u)) for u in s])
    heuristic=(.82*z[:,0]+.69*z[:,1])*(.15+z[:,6]/4)-.36*over-.10*has+.06*(np.array(kind)==0)+.04*typ
    X=np.column_stack([heuristic,z,over,typ,has,digits,char,count,x,y,x1-x,y1-y,kind,np.full(len(x),q),np.full(len(x),len(label))])
    take=np.argsort(-heuristic,kind='stable')[:48]
    return X[take],take
def answer_overlap(b,goal):
    w=np.maximum(0,np.minimum(b[:,2:],goal[2:])-np.maximum(b[:,:2],goal[:2])).prod(1)
    return w/np.maximum(1e-9,(b[:,2:]-b[:,:2]).prod(1)+(goal[2:]-goal[:2]).prod()-w)
def train(exclude_pages=None,summary_name="field_fit.json"):
    z=zipfile.ZipFile(HERE/'base/funsd.zip');pages=sorted(n for n in z.namelist() if n.startswith('dataset/training_data/annotations/') and n.endswith('.json'))
    X=[];Y=[];G=[];W=[];record=[];skipped=0
    if exclude_pages:pages=[n for n in pages if Path(n).stem not in exclude_pages]
    for n in pages:
        page=Path(n).stem;v=json.loads(z.read(n))['form'];ent={e['id']:e for e in v};pairs={}
        for e in v:
            for a,b in e['linking']:
                if a in ent and b in ent:
                    if ent[a]['label']=='answer' and ent[b]['label']=='question':a,b=b,a
                    if ent[a]['label']=='question' and ent[b]['label']=='answer':pairs.setdefault(a,set()).add(b)
        valid=[(a,next(iter(bs))) for a,bs in pairs.items() if len(bs)==1 and ent[a]['text'].strip() and all(ent[t]['text'].strip() for t in bs)]
        used=sorted(valid,key=lambda v:key('field-fit/'+page+str(v[0])))[:5];w,h=Image.open(io.BytesIO(z.read('dataset/training_data/images/'+page+'.png'))).size
        scale=np.array([w,h,w,h],float);words=[(t['text'],1000*np.array(t['box'])/scale) for e in sorted(v,key=lambda e:(round(e['box'][1]/8),e['box'][0])) for t in e['words'] if t['text'].strip()]
        r=dict(ocr=[i[0] for i in words],boxes=[i[1] for i in words]);info=proposals(r)
        for a,b in used:
            r['q']='What is the value of the field "'+ent[a]['text'].strip().rstrip(':')+'"?';xx,take=features(r,info)
            if not len(take):skipped+=1;continue
            goal=np.array(ent[b]['box'])/scale;over=answer_overlap(info[1][take],goal);exact=np.array([plain(info[0][t])==plain(ent[b]['text']) for t in take])
            y=.65*over+.35*exact
            X.extend(xx);Y.extend(y);G.extend([page]*len(y));W.extend([1/len(y)]*len(y));record.append((page,a,b,len(y)))
    X=np.asarray(X);Y=np.asarray(Y);G=np.asarray(G);W=np.asarray(W);W*=len(W)/sum(W)
    allpg=sorted({Path(n).stem for n in pages},key=lambda s:key('field-dev/'+s));hold=set(allpg[:30]);valid=np.array([p in hold for p in G]);mask=~valid
    def fit(mask):return HistGradientBoostingRegressor(max_iter=120,max_leaf_nodes=15,min_samples_leaf=32,learning_rate=.07,l2_regularization=.5,random_state=31).fit(X[mask],Y[mask],sample_weight=W[mask])
    check=fit(mask);pred=check.predict(X[valid]);devhits=[];at=0
    for p,a,b,n in record:
        if p not in hold:continue
        ys=Y[valid][at:at+n];devhits.append((ys[0],ys[np.argmax(pred[at:at+n])]));at+=n
    assert at==len(pred);sel=fit(np.ones(len(Y),bool));(RES/summary_name).write_text(json.dumps(dict(train_pages=len(allpg),actual_source_pages=len(set(G)),linked_fields=len(record),training_pairs=len(Y),development_source_pages=30,development_fields=len(devhits),dev_heur_learned_target_utility=np.mean(devhits,axis=0).tolist(),empty=skipped)))
    return sel
def main():
    m=train();records=[];targets=json.loads((HERE/'external/boxes.json').read_text())
    for sp in ['external','annotated','cal']:
        rr=inputs(sp);g=gold(sp);dd=evidence(sp);cache={}
        for r in rr:
            i=r['id'];p=r['page']
            if p not in cache:cache[p]=proposals(r)
            info=cache[p];X,take=features(r,info);vals=info[0];goal=np.array(targets[i]) if sp!='cal' else None
            old=fields(r,dd[i]);options={'simple_field':(old,None)}
            if len(take):
                h=take[0];v=take[np.argmax(m.predict(X))];options.update(geometry=(vals[h],info[1][h]),learned=(vals[v],info[1][v]))
                options['oracle_menu']=(max((vals[t] for t in take),key=lambda z:scores(z,g[i])),None)
            else:options.update(geometry=('',None),learned=('',None),oracle_menu=('',None))
            for nm,(ans,box) in options.items():
                em,an=scores(ans,g[i]);iou=metrics(box,goal)[0] if box is not None and goal is not None else None
                records.append(dict(split=sp,id=i,group=r['group'],method=nm,answer=ans,em=em,anls=an,iou=iou))
    df=pd.DataFrame(records);saveframe('field_cases.csv',records);out=[]
    for sp,a in df.groupby('split'):
        base=a[a.method=='geometry'].set_index('id')
        for nm,z in a.groupby('method'):
            z=z.set_index('id');b=base.reindex(z.index);out.append(dict(split=sp,method=nm,n=len(z),correct=z.em.sum(),anls=z.anls.mean(),iou=z.iou.mean(),**differences(z.em,b.em,z.group)))
    saveframe('field_summary.csv',out);print(pd.DataFrame(out).to_string(index=False),flush=True)
if __name__=='__main__':main()
