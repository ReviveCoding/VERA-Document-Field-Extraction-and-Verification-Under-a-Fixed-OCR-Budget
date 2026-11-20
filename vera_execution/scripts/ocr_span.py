"""Independent extractive baseline on supplied OCR. Gold appears only in training labels or scoring."""
import json,re,csv,collections
from itertools import chain
from pathlib import Path
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from doc_inputs import ROOT,tokens,STOP,pieces,key
from doc_score import scores,interval
def build(r):
    words=r['ocr'];n=len(words);q=r['q'].lower();qt=set(tokens(q))-STOP;positions=r['boxes'];ts=[set(tokens(w)) for w in words]
    near=set(r['near']); candidates=[]
    for i in range(n):
        if not words[i].strip():continue
        prev=set(chain.from_iterable(ts[max(0,i-8):i]));next_=set(chain.from_iterable(ts[i+1:i+5]));mx=7 if i in near or qt&prev else 3
        for length in range(1,min(mx,n-i)+1):
            a=' '.join(words[i:i+length]).strip(' \t.,:;|');tt=set(tokens(a));low=a.lower();plain=re.sub(r'\W','',a)
            if not plain:continue
            f=[length,len(a)/40,i/max(n,1),float(i in near),len(qt&prev),len(qt&next_),len(qt&tt),len(qt),sum(c.isdigit() for c in a)/len(a),float(a.isupper()),float(a.istitle()),float(a[:1].isdigit()),float(bool(re.search(r'\d[/.-]\d',a))),float('$' in a),float('date' in q or 'when' in q),float('name' in q or 'who' in q),float(any(x in q for x in ['number','how many','amount'])),float(any(x in low for x in ['january','february','march','april','june','july','august','september','october','november','december'])),positions[i][0]/1000,positions[i][1]/1000,float(':' in ' '.join(words[max(0,i-2):i]))]
            candidates.append((a,f))
    return candidates or [('',[0.]*21)]
def main():
    rows=[json.loads(l) for l in (ROOT/'data'/'inputs.jsonl').read_text().splitlines()];gold=json.loads((ROOT/'data'/'gold.json').read_text());xx=[];yy=[];out=[];rng=np.random.default_rng(2721)
    for r in rows:
        if r['split']!='fit':continue
        can=build(r);g={' '.join(s.lower().split()) for s in gold[r['id']]};labels=np.array([' '.join(c[0].lower().split()) in g for c in can]);keep=labels.copy()
        neg=np.flatnonzero(~labels);keep[rng.choice(neg,min(100,len(neg)),replace=False)]=True
        xx.extend(can[i][1] for i in np.flatnonzero(keep));yy.extend(labels[keep].tolist())
    model=HistGradientBoostingClassifier(max_iter=90,max_leaf_nodes=15,min_samples_leaf=25,l2_regularization=2,random_state=7).fit(xx,yy)
    for r in rows:
        if r['split'] not in ('dev','cal','test'):continue
        can=build(r);pr=model.predict_proba([v[1] for v in can])[:,1];j=np.argmax(pr);ans=can[j][0];em,av=scores(ans,gold[r['id']]);out.append(dict(id=r['id'],split=r['split'],group=r['group'],answer=ans,confidence=float(pr[j]),n_candidates=len(can),em=em,anls=av))
    with (ROOT/'results'/'ocr_span_baseline.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=out[0]);w.writeheader();w.writerows(out)
    print('fit candidate positives',sum(yy),'of',len(yy),'test right',sum(r['em'] for r in out if r['split']=='test'),flush=True)
if __name__=='__main__':main()
