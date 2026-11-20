"""Shared measurements; policy features never receive reference answers."""
import csv,json,os,re
from pathlib import Path
import numpy as np
import pandas as pd
from evidence import HERE,BASE,RES,STOP,readj,normword,spans,plain,support,rect,qtype,types,tokens,key,interval
from doc_score import scores
def inputs(sp):
    if sp in ('external','annotated'):
        return readj(HERE/'external'/('annotated_inputs.jsonl' if sp=='annotated' else 'inputs.jsonl'))
    return [r for r in readj(BASE/'data/inputs.jsonl') if r['split']==sp]
def gold(sp):return json.loads(((HERE/'external' if sp in ('external','annotated') else BASE/'data')/'gold.json').read_text())
def evidence(sp):return {r['id']:r for r in readj(RES/('evidence_'+sp+'.jsonl'))}
def predictions(sp,arm):
    if sp=='test' and arm in ('visual','legacy') and not (HERE/sp/'results'/('pred_'+arm+'.jsonl')).is_file():
        folder=BASE/'results';name='doc_detail'+('_ocr' if arm=='legacy' else '')+'_predictions.jsonl'
    else:
        folder=HERE/sp/'results';name='pred_'+arm+'.jsonl'
    x=readj(folder/name);x=[r for r in x if r['arm'].startswith('detail_2x2_global')]
    ans={r['id']:r for r in x};assert len(x)==len(ans)
    return ans
def close_clip(a):
    s=a.strip();return s[:-1].rstrip() if s.endswith('.') and not s.endswith('..') else s
def acronym(a):
    s=a.strip()
    if re.search(r'(?i)(?:\b(?:[a-z]{1,2}\.){2,}|\b(?:mr|mrs|ms|dr|jr|sr|inc|ltd|co|corp|st|dept|etc|prof)\.)$',s):return s
    return close_clip(s)
class Signals:
    def __init__(self,r,d):
        self.r=r;self.d=d;self.ids=d['line_ids'];self.rank=d['order']['fusion'];self.index={j:i for i,j in enumerate(self.rank)}
        self.which={idx:j for j,ids in enumerate(self.ids) for idx in ids};self.words=[normword(v) for v in r['ocr']];self.memo={}
    def positions(self,a):
        if a not in self.memo:self.memo[a]=spans(a,self.words)
        return self.memo[a]
    def valid(self,a):
        return [(self.which[i],i,j) for i,j in self.positions(a) if self.which.get(i,-1)==self.which.get(j-1,-2)]
    def stats(self,a):
        loc=self.valid(a);pos=min([self.index[l] for l,_,_ in loc],default=999)
        k=len(loc);qt=qtype(self.r['q']);compatible=int(types(a)[qt]);return k,pos,compatible
    def post(self,a,ctx):
        k,pos,compatible=self.stats(a)
        return int(support(a,ctx)),int(k==1),1/(1+pos),compatible
    def fieldscore(self,a,ctx):
        supp,un,rank,ty=self.post(a,ctx)
        return .46*supp+.31*rank+.12*un+.11*ty
    def fmt(self,a,mode):
        if mode=='raw':return a
        if mode=='strip':return close_clip(a)
        if mode=='acronym':return acronym(a)
        s=a.strip()
        if s==close_clip(s):return s
        found=self.valid(s)
        # When a single punctuation pattern appears on the page, use what the source printed.
        pattern={self.r['ocr'][j-1].rstrip().endswith('.') for _,i,j in found}
        if pattern=={True}:return s
        if pattern=={False}:return close_clip(s)
        return acronym(s)
def gate(a,b,ctx):return b if not support(a,ctx) and support(b,ctx) else a
def saveframe(name,rows):
    pd.DataFrame(rows).to_csv(RES/name,index=False)
def differences(target,control,groups):
    d=np.array(target,dtype=float)-np.array(control,dtype=float);lo,hi=interval(d,groups)
    return dict(diff=float(d.mean()),repair=int((d>1e-9).sum()),harm=int((d< -1e-9).sum()),lo=float(lo),hi=float(hi))
