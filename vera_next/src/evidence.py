"""Gold-free OCR row features and fit-only weakly supervised evidence selection."""
import collections,hashlib,json,math,os,re,sys,time
from pathlib import Path
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
HERE=Path(__file__).resolve().parents[1];BASE=Path(os.getenv('VERA_BASE',HERE.parent/'vera_execution'));sys.path.insert(0,str(BASE/'scripts'))
from doc_inputs import STOP,key,pieces,tokens
from doc_score import interval
RES=HERE/'results'
STOP2=STOP|set('value field form please tell me exact answer short does says labeled listed called information find identify'.split())
def normword(w):return w.lower().strip(' ,.:;!?()')
def spans(s,words):
    a=[normword(w) for w in s.split()];n=len(a)
    if not any(a):return []
    return [(i,i+n) for i,w in enumerate(words) if w==a[0] and words[i:i+n]==a]
def support(s,context):return bool(spans(s,[normword(v) for v in context.split()]))
def plain(s):return ' '.join(s.lower().split())
def rect(bb):
    v=np.array(bb,dtype=float).reshape(-1,4)/1000
    return np.r_[v[:,:2].min(0),v[:,2:].max(0)]
def qtype(q):
    s=q.lower()
    pats=[r'\b(?:date|when|month|year|dated)\b',r'\b(?:amount|price|cost|total|dollar|balance|charge)\b',r'\b(?:number|code|id|phone|fax|zip|no\.|how many|quantity)\b',r'\b(?:name|who|author|person|to|from|signed|attention)\b',r'\b(?:address|where|city|state|street|location)\b']
    return next((i for i,p in enumerate(pats) if re.search(p,s)),5)
def types(s):
    return [bool(re.search(r'\d[/-]\d|(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\s+\d|\b(?:19|20)\d\d\b',s,re.I)),bool(re.search(r'[$%]|\d[,.]\d{2}\b',s)),bool(re.search(r'\d',s)),bool(re.search(r'\b[A-Z][a-z]+\b',s)),bool(re.search(r'\b(?:st|road|avenue|drive|box|city|street)\b|\b\d{5}\b',s,re.I)),True]
def unit(a):
    a=np.asarray(a,dtype=float);return (a-a.min())/max(1e-7,a.max()-a.min())
def makefeat(r):
    lines=pieces(r['ocr'],r['boxes'])
    if not lines:lines=[('',[])]
    words=[normword(w) for w in r['ocr']];q=set(tokens(r['q']))-STOP2
    sets=[set(tokens(s)) for s,_ in lines];n=len(lines);ty=qtype(r['q'])
    wt={w:1+math.log((n+1)/(1+sum(w in v for v in sets))) for w in q}
    lex=np.array([sum(wt[w] for w in q&v)/max(1,sum(wt.values())) for v in sets])
    boxes=np.array([rect([r['boxes'][j] for j in ids]) if ids else np.array([0,0,1,1]) for _,ids in lines])
    x,y,x1,y1=boxes.T;cx=(x+x1)/2;cy=(y+y1)/2
    # Use the eight strongest question anchors to avoid a dense all-pairs page matrix.
    anchors=np.argsort(-lex,kind='stable')[:8];a=boxes[anchors]
    dx=x[:,None]-a[:,2];dy=y[:,None]-a[:,3];dcy=np.abs(cy[:,None]-(a[:,1]+a[:,3])/2)
    dxleft=np.abs(x[:,None]-a[:,0]);col=np.maximum(0,np.minimum(x1[:,None],a[:,2])-np.maximum(x[:,None],a[:,0]))/np.maximum(.012,np.minimum((x1-x)[:,None],a[:,2]-a[:,0]))
    right=np.where(dx>=-.023,np.exp(-np.maximum(0,dx)/.27-dcy/.025),0)
    down=np.where(dy>=-.014,np.exp(-np.maximum(0,dy)/.12)*np.maximum(np.exp(-dxleft/.14),col),0)
    for j,k in enumerate(anchors):right[k,j]=down[k,j]=0
    rh=(right*lex[anchors]).max(1);dn=(down*lex[anchors]).max(1)
    prev=np.r_[0,lex[:-1]];nxt=np.r_[lex[1:],0]
    pat=np.array([types(s) for s,_ in lines],float);match=pat[:,ty]
    geometric=.60*lex+.88*rh+.66*dn+.20*prev+.11*match*(.3+np.maximum(lex,np.maximum(rh,dn)))
    lens=np.array([len(v) for _,v in lines]);chars=np.array([len(s) for s,_ in lines])
    idx=np.arange(n)/max(1,n-1);hascolon=np.array([':' in s for s,_ in lines],float)
    digits=np.array([sum(c.isdigit() for c in s)/max(1,len(s)) for s,_ in lines])
    feats=np.column_stack([lex,rh,dn,prev,nxt,match,geometric,lens,chars,digits,hascolon,idx,x,y,x1-x,y1-y,pat,np.tile(np.eye(6)[ty],(n,1)),np.full(n,len(q)),np.full(n,n)])
    return dict(lines=lines,words=words,boxes=boxes,feats=feats,lex=lex,geom=geometric,qt=ty)
def labels(f,refs):
    all_spans={s for ref in refs for s in spans(ref,f['words'])}
    ids=[set(v) for _,v in f['lines']]
    return np.array([any(a in v and b-1 in v for a,b in all_spans) for v in ids],dtype=int),sorted(all_spans)
def pack(f,score):
    chosen=[];used=0
    for i in np.argsort(-score,kind='stable'):
        s,ids=f['lines'][i]
        if not s or used+len(ids)>90:continue
        if sum(len(f['lines'][j][0])+3 for j in chosen)+len(s)>750:continue
        chosen.append(int(i));used+=len(ids)
    return ' | '.join(f['lines'][i][0] for i in sorted(chosen))
def writej(name,items):
    path=RES/name;tmp=path.with_suffix('.tmp');tmp.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in items));tmp.replace(path)
def readj(p):return [json.loads(line) for line in p.open()]
def run():
    data=readj(BASE/'data/inputs.jsonl');fit_gold=json.loads((BASE/'data/gold.json').read_text())
    ff={r['id']:makefeat(r) for r in data};X=[];Y=[];W=[]
    for r in data:
        if r['split']!='fit':continue
        f=ff[r['id']];y,_=labels(f,fit_gold[r['id']]);m=int(y.sum())
        if not m:continue
        X.append(f['feats']);Y.extend(y);W.extend(np.where(y,.5/m,.5/max(1,len(y)-m)))
    model=HistGradientBoostingClassifier(max_iter=90,max_leaf_nodes=15,min_samples_leaf=35,learning_rate=.075,l2_regularization=.8,random_state=22).fit(np.vstack(X),Y,sample_weight=np.array(W)*len(Y)/sum(W))
    selection={k:0 for k in ['lex','geometry','learned','fusion']};rows_cache={}
    def ranked(r,f):
        p=model.predict_proba(f['feats'])[:,1]
        sc=dict(lex=f['lex'],geometry=f['geom'],learned=p,fusion=.40*unit(f['geom'])+.60*unit(p))
        return sc, {s:pack(f,v) for s,v in sc.items()}
    for r in data:
        f=ff[r['id']];sc,c=ranked(r,f);rows_cache[r['id']]=(sc,c)
        if r['split']=='dev':
            for s in c:selection[s]+=int(any(support(g,c[s]) for g in fit_gold[r['id']]))
    chosen=max(selection,key=selection.get)
    (RES/'retrieval_selection.json').write_text(json.dumps(dict(dev=selection,selected=chosen,fit_questions=len(X),fit_lines=len(Y),fit_positive=sum(int(i) for i in Y)),indent=2))
    def prepare_set(sp,rows,features,cache):
        rc=[];details=[]
        for r in rows:
            f=features[r['id']] if features is not None else makefeat(r)
            sc,c=cache[r['id']] if cache is not None else ranked(r,f)
            row=dict(id=r['id'],group=r['group'],split=sp,selected_context=c[chosen],selected=chosen)
            rc.append(row)
            details.append(dict(id=r['id'],group=r['group'],split=sp,qt=f['qt'],contexts=c,
                order={s:np.argsort(-v,kind='stable').tolist() for s,v in sc.items()},score=sc[chosen].round(6).tolist(),line_ids=[ids for _,ids in f['lines']]))
        writej('contexts_'+sp+'.jsonl',rc);writej('evidence_'+sp+'.jsonl',details)
    for sp in ['dev','cal','test']:prepare_set(sp,[r for r in data if r['split']==sp],ff,rows_cache)
    while not (HERE/'external/gold.json').is_file():time.sleep(2)
    for sp,file in [('external','inputs.jsonl'),('annotated','annotated_inputs.jsonl')]:
        prepare_set(sp,readj(HERE/'external'/file),None,None)
    print('selection',selection,chosen,flush=True)
if __name__=='__main__':run()
