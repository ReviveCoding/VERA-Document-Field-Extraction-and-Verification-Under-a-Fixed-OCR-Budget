"""Evaluate row ranking, selective residual correction and answer-conditioned spans."""
import json,re,time
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor
from evidence import makefeat,labels,writej
from measure import *
from box_document import metrics
def ious(a,b):
    a,b=np.array(a),np.array(b)
    area=lambda v:np.maximum(0,v[2:]-v[:2]).prod()
    aa,bb=area(a),area(b)
    inter=np.maximum(0,np.minimum(a[2:],b[2:])-np.maximum(a[:2],b[:2])).prod()
    return [inter/max(1e-12,aa+bb-inter),inter/max(1e-12,bb),inter/max(1e-12,aa),2*inter/max(1e-12,aa+bb)]
def train():
    rr=inputs('fit');g=gold('fit');X=[];Y=[]
    for r in rr:
        f=makefeat(r);flags,ls=labels(f,g[r['id']]);words=r['boxes']
        for j in np.where(flags)[0]:
            ids=set(f['lines'][j][1]);a,b=next((s,e) for s,e in ls if s in ids and e-1 in ids)
            line=f['boxes'][j];dest=rect(words[a:b]);wh=np.maximum(.001,line[2:]-line[:2]);left=(dest[:2]-line[:2])/wh;right=(dest[2:]-line[:2])/wh
            X.append(f['feats'][j]);Y.append(np.clip(np.r_[left,right],0,1))
    return ExtraTreesRegressor(n_estimators=64,max_depth=7,min_samples_leaf=10,random_state=163,n_jobs=1).fit(X,Y)
def qline(r,ls):
    wanted=set(tokens(r['q']))-STOP
    return max(range(len(ls)),key=lambda j:len(wanted&set(tokens(ls[j][0]))))
def geom(r,d,f,answer,model):
    sig=Signals(r,d);j=d['order']['fusion'][0];line=f['boxes'][j];base=f['boxes'][qline(r,f['lines'])]
    wh=np.maximum(.001,line[2:]-line[:2]);rel=model.predict(f['feats'][j:j+1])[0]
    lo=np.clip(rel[:2],0,.98);hi=np.clip(np.maximum(rel[2:],lo+.015),.015,1)
    residual=np.r_[line[:2]+wh*lo,line[:2]+wh*hi];poss=sorted(sig.valid(answer),key=lambda t:(sig.index[t[0]],t[1]))
    anchor=rect(r['boxes'][poss[0][1]:poss[0][2]]) if poss else line
    # Keep the ranked row if answer support is ambiguous or remote.
    confident=bool(poss and (len(poss)==1 or sig.index[poss[0][0]]<3))
    selective=anchor if confident else line
    res_if=anchor if confident else (residual if sig.index[j]==0 and f['lex'][j]>.35 and len(f['lines'][j][1])>=4 else line)
    return dict(query_line=base,ranked_line=line,within_line_residual=residual,any_answer_span=anchor,guarded_span=selective,guarded_residual=res_if)
def main():
    model=train();ret=[];loc=[];sub=[]
    names=['lex','geometry','learned','fusion']
    for sp in ('dev','test','cal','external','annotated'):
        rows=inputs(sp);g=gold(sp);dd=evidence(sp);native=json.loads((HERE/'external/boxes.json').read_text()) if sp in ('external','annotated') else {}
        vs=predictions('external' if sp=='annotated' else sp,'visual')
        js=predictions('external' if sp=='annotated' else sp,'legacy')
        assert len(vs)==len(js)==len(rows)
        for r in rows:
            i=r['id'];d=dd[i];f=makefeat(r);flags,ls=labels(f,g[i]);sw=Signals(r,d);occ=[rect(r['boxes'][a:b]) for a,b in ls]
            allpage=bool(ls);sg=r['group'];core=dict(split=sp,id=i,group=sg)
            for nm in ['legacy']+names:
                ctx=r['context'] if nm=='legacy' else d['contexts'][nm]
                ranks=d['order'][nm] if nm!='legacy' else sorted(range(len(f['lines'])),key=lambda j:(-len((set(tokens(r['q']))-STOP)&set(tokens(f['lines'][j][0]))),j))
                ret.append(dict(**core,arm=nm,page_present=int(allpage),ctx=int(any(support(v,ctx) for v in g[i])),hit1=int(any(flags[ranks[:1]])),hit3=int(any(flags[ranks[:3]])),hit5=int(any(flags[ranks[:5]])),chars=len(ctx)))
            goals=[np.array(native[i])] if native else occ
            if not goals:continue
            answer=vs[i]['answer'];gated=gate(answer,js[i]['answer'],r['context']);variants=geom(r,d,f,answer,model)
            variants['gated_answer_span']=geom(r,d,f,gated,model)['guarded_span']
            for nm,b in variants.items():
                first=ious(b,goals[0]);allv=max([ious(b,s) for s in goals],key=lambda a:a[0])
                loc.append(dict(**core,arm=nm,eligible=1,ocr_occurrences=len(occ),first_iou=first[0],iou=allv[0],recall=allv[1],precision=allv[2],f1=allv[3]))
    saveframe('retrieval_cases.csv',ret);saveframe('location_cases.csv',loc)
    for name,dat,base,fields in [('retrieval',ret,'legacy',['ctx','hit1','hit3','hit5','page_present','chars']),('location',loc,'query_line',['iou','first_iou','recall','precision','f1'])]:
        df=pd.DataFrame(dat);out=[]
        for sp,d in df.groupby('split'):
            b=d[d.arm==base].set_index('id')
            for arm,a in d.groupby('arm'):
                a=a.set_index('id');b0=b.reindex(a.index);out.append(dict(split=sp,arm=arm,n=len(a),groups=a.group.nunique(),**{k:a[k].mean() for k in fields},**differences(a[fields[0]],b0[fields[0]],a.group)))
        saveframe(name+'_summary.csv',out)
    print('completed',len(ret),len(loc),flush=True)
if __name__=='__main__':main()
