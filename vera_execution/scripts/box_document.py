"""Silver localized answer boxes on real documents; same pre-action features for learned comparators."""
import csv,json,re,sys
from pathlib import Path
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from doc_inputs import ROOT,tokens,STOP,pieces
from doc_score import interval
def bounds(b,ids):
    a=np.asarray([b[i] for i in ids],float)/1000
    return fix(np.r_[a[:,:2].min(0),a[:,2:].max(0)])
def fix(a):
    lo=np.minimum(a[:2],a[2:]);hi=np.maximum(a[:2],a[2:])
    return np.r_[np.clip(lo,0,.998),np.clip(np.maximum(hi,lo+.002),.002,1)]
def expand(a,factor):
    extent=(a[2:]-a[:2])*factor
    return fix(np.r_[a[:2]-extent,a[2:]+extent])
def metrics(a,g):
    inter=np.maximum(0,np.minimum(a[2:],g[2:])-np.maximum(a[:2],g[:2])).prod()
    aa=(a[2:]-a[:2]).prod();gg=(g[2:]-g[:2]).prod()
    return [inter/(aa+gg-inter),inter/gg,inter/aa,2*inter/(aa+gg),aa/gg]
def label(r,refs):
    norm=lambda s:s.lower().strip(' ,.:;!?()');words=[norm(w) for w in r['ocr']]; candidates=[]
    for ref in refs:
        v=[norm(w) for w in ref.split()]
        if not v or not all(v):continue
        for i in range(len(words)-len(v)+1):
            if words[i:i+len(v)]==v:candidates.append((i,-len(v)))
    if not candidates:return None
    i,negative=min(candidates);return bounds(r['boxes'],range(i,i-negative))
def design(r):
    lines=pieces(r['ocr'],r['boxes'])
    if not lines:return np.array([0,0,1,1.]),np.zeros(20)
    wanted=set(tokens(r['q']))-STOP
    top=sorted(range(len(lines)),key=lambda i:(-len(wanted&set(tokens(lines[i][0]))),i))[:3]
    rect=bounds(r['boxes'],lines[top[0]][1]); second=bounds(r['boxes'],lines[top[1] if len(top)>1 else top[0]][1])
    wnd=bounds(r['boxes'],r['near']) if r['near'] else rect.copy()
    feat=np.r_[rect,second,wnd,len(wanted),len(lines),len(r['near']),r['overlap'],*[float(s in r['q'].lower()) for s in ('where','date','name','number')]]
    return rect,feat
def main():
    rows=[json.loads(l) for l in (ROOT/'data'/'inputs.jsonl').read_text().splitlines()];refs=json.loads((ROOT/'data'/'gold.json').read_text())
    prepared=[];counts={}
    for r in rows:
        goal=label(r,refs[r['id']]);rc,x=design(r);s=r['split'];counts.setdefault(s,[0,0]);counts[s][0]+=1
        if goal is None:continue
        counts[s][1]+=1; prepared.append((r,goal,rc,x))
    train=[a for a in prepared if a[0]['split']=='fit'];features=[a[3] for a in train];goal=np.vstack([a[1] for a in train]);raw=np.vstack([a[2] for a in train]);forest=lambda:ExtraTreesRegressor(n_estimators=90,min_samples_leaf=7,max_depth=8,random_state=17,n_jobs=1)
    factor=.35;ext=np.array([expand(a,factor) for a in raw]);direct=forest().fit(features,goal-raw);corr=forest().fit(features,goal-ext)
    out=[];sm=[]
    for r,g,base,x in prepared:
        if r['split']!='test':continue
        ex=expand(base,factor);plain=fix(base+direct.predict([x])[0]);res=fix(ex+corr.predict([x])[0]);lb=np.clip(res[:2],ex[:2],np.maximum(ex[:2],ex[2:]-.001));ub=np.clip(res[2:],lb+.0005,ex[2:]);restrict=np.r_[lb,ub]
        assert np.all(restrict[:2]>=ex[:2]-1e-10) and np.all(restrict[2:]<=ex[2:]+1e-10)
        for name,z in [('query_line',base),('inflation_only',ex),('direct_residual',plain),('inflation_residual',res),('bounded_residual',restrict),('query_neighborhood',x[8:12])]:
            vals=metrics(z,g);out.append(dict(id=r['id'],group=r['group'],arm=name,iou=vals[0],recall_R=vals[1],precision_R=vals[2],f1_R=vals[3],area_ratio=vals[4]))
    for name in sorted({r['arm'] for r in out}):
        a=[r for r in out if r['arm']==name];b=[r for r in out if r['arm']=='direct_residual'];diff=np.array([r['iou']-s['iou'] for r,s in zip(a,b)]);lo,hi=interval(diff,[r['group'] for r in a]);sm.append(dict(arm=name,test_eligible=len(a),test_total=counts['test'][0],fit_eligible=counts['fit'][1],groups=len({r['group'] for r in a}),**{k:np.mean([r[k] for r in a]) for k in ['iou','recall_R','precision_R','f1_R','area_ratio']},iou_diff_vs_direct=diff.mean(),lo=lo,hi=hi))
    for n,data in [('doc_boxes',out),('doc_boxes_summary',sm)]:
        with (ROOT/'results'/(n+'.csv')).open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=data[0]);w.writeheader();w.writerows(data)
    print('eligible source span boxes',counts,flush=True)
if __name__=='__main__':main()
