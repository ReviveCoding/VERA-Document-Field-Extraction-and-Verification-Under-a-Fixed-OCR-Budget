"""Source-separated routing and abstention, plus paired answer evaluation."""
import math,re,time
import numpy as np
import pandas as pd
from scipy.stats import beta
from sklearn.linear_model import LogisticRegression,Ridge
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from measure import *
from evidence import writej
def fields(r,d):
    ids=d['line_ids'];lines=[' '.join(r['ocr'][i] for i in t) for t in ids];q=r['q'];labels=re.findall(r'"([^"]+)"',q)
    if not lines:return ''
    wanted=set(tokens(labels[0] if labels else q))-STOP
    def overlap(j):
        parts=lines[j].split(':',1);ss=set(tokens(parts[0]));return len(wanted&ss)/max(1,len(wanted)),len(wanted&ss)/max(1,len(ss)),int(len(parts)>1)
    anchor=max(range(len(lines)),key=overlap)
    if not any(overlap(anchor)[:2]):return lines[d['order']['fusion'][0]]
    left,sep,right=lines[anchor].partition(':')
    if sep and right.strip():return right.strip()
    if labels:
        regex=re.compile(re.escape(labels[0].strip())+r'\s*[:.\-]?\s*(.*)$',re.I);found=regex.search(lines[anchor])
        if found and found[1].strip():return found[1].strip()
    boxes=[rect([r['boxes'][i] for i in a]) if a else np.zeros(4) for a in ids];a=boxes[anchor];cy=(a[1]+a[3])/2
    cand=[]
    for i,b in enumerate(boxes):
        if i==anchor:continue
        dx=b[0]-a[2];dy=b[1]-a[3]
        vr=math.exp(-max(0,dx)/.2-abs((b[1]+b[3])/2-cy)/.022) if dx>=-.015 else 0
        vd=.85*math.exp(-max(0,dy)/.11-abs(b[0]-a[0])/.12) if dy>=-.012 else 0
        candidate=max(vr,vd)*(.5 if lines[i].rstrip().endswith(':') else 1)
        cand.append((candidate,-i))
    return lines[-max(cand)[1]] if cand else lines[anchor]
def base_records(sp,extras=False):
    rr=inputs(sp);g=gold(sp);ev=evidence(sp);T=predictions(sp,'visual');J=predictions(sp,'legacy')
    K=predictions(sp,'ranked') if extras else {};C=predictions(sp,'copy') if extras else {}
    assert len(T)==len(J)==len(rr)
    if extras:assert len(K)==len(C)==len(rr)
    table=[]
    for r in rr:
        i=r['id'];d=ev[i];sig=Signals(r,d);ctx=r['context'];t=T[i]['answer'];j=J[i]['answer'];rd=not support(t,ctx);a=gate(t,j,ctx);p=sig.post(t,ctx);y=g[i]
        xt=[int(rd),*p,len(t),len(t.split()),len(r['q']),len(r['ocr']),len(ctx),r['overlap'],int(t.endswith('.')),sum(v.isdigit() for v in t)/max(1,len(t)),*np.eye(6)[d['qt']]]
        sup,un,rnk,ty=sig.post(a,ctx);agree=int(rd and plain(close_clip(t))==plain(close_clip(j)))
        xr=[*xt,sup,un,rnk,ty,agree,int(rd),int(a!=t),len(a),int(any(c.isdigit() for c in a))]
        heur=.43*sup+.23*rnk+.13*un+.09*ty+.09*agree+.03*int(not rd)
        table.append(dict(id=i,group=r['group'],split=sp,r=r,d=d,sig=sig,t=t,j=j,a=a,refs=y,rd=rd,xt=xt,xr=xr,heur=heur,
            geometry=float(rd)+.38*(1-p[2])+.19*(1-p[3])+.09*(1-p[1]),k=K[i]['answer'] if extras else '',c=C[i]['answer'] if extras else ''))
    return table
def model(x,y,x2,kind):
    y=np.array(y)
    if len(set(y))<2:return np.full(len(x2),y.mean())
    m=make_pipeline(StandardScaler(),Ridge(alpha=48) if kind=='ridge' else LogisticRegression(C=.18,max_iter=500)).fit(x,y)
    return m.predict(x2) if kind=='ridge' else m.predict_proba(x2)[:,1]
def cross(x,y,group,kind):
    rr=np.zeros(len(x))
    for i,j in GroupKFold(n_splits=5).split(x,y,group):rr[j]=model(x[i],y[i],x[j],kind)
    return rr
def reps(rows):
    chosen={}
    for i,r in enumerate(rows):
        g=r['group'];rank=key('VERA-risk-representative/'+r['id'])
        if g not in chosen or rank<chosen[g][0]:chosen[g]=(rank,i)
    return sorted(i for _,i in chosen.values())
def cutoff(s,good,ix):
    s=np.asarray(s)[ix];good=np.asarray(good)[ix]
    cand=[v for v in sorted(set(s)) if (s>=v).sum()>=5 and (1-good[s>=v]).mean()<=.10]
    return float(min(cand)) if cand else 1.01
def fmt(r,a,f):
    return r['sig'].fmt(a,f)
def correct(r,a):return int(plain(a) in [plain(s) for s in r['refs']])
def bmode(r,arm):return r['j'] if arm=='legacy' else r['k'] if arm=='ranked' else r['c']
def merge(r,arm,how):
    b=bmode(r,arm);t=r['t'];s=r['sig'];ctx=r['r']['context'] if arm=='legacy' else r['d']['contexts'][r['d']['selected']] if 'selected' in r['d'] else r['d']['contexts']['fusion']
    if how=='plain':return gate(t,b,ctx)
    if how=='always':return b
    st=s.fieldscore(t,ctx);sb=s.fieldscore(b,ctx)
    if how=='veto':
        return b if gate(t,b,ctx)==b and (s.stats(b)[1]<5 or s.stats(b)[2] and s.stats(b)[0]==1) else t
    return b if support(b,ctx) and sb>st+.15 else t
def select_order(vals,rows,k):
    return set(sorted(range(len(rows)),key=lambda j:(-float(vals[j]),key('VERA-tie/'+rows[j]['id'])))[:k])
def fixedex(targs):return [key('VERA-random21/'+r['id'])/2**64 for r in targs]
def design():
    r=base_records('dev',True);gr=np.array([i['group'] for i in r])
    formats=['strip','acronym','evidence','raw']
    format_counts={f:sum(correct(u,fmt(u,u['a'],f)) for u in r) for f in formats}
    f=max(format_counts,key=format_counts.get)
    ok=np.array([correct(u,fmt(u,u['a'],f)) for u in r]);first=np.array([correct(u,fmt(u,u['t'],f)) for u in r]);gain=ok-first
    X=np.array([u['xt'] for u in r]);XR=np.array([u['xr'] for u in r]);h=[u['heur'] for u in r];pr=cross(XR,ok,gr,'logistic')
    learned=cross(X,gain,gr,'ridge');two=cross(X,(gain>0).astype(int),gr,'logistic')-cross(X,(gain<0).astype(int),gr,'logistic')
    ix=reps(r);threshold=[cutoff(h,ok,ix),cutoff(pr,ok,ix)]
    rout=dict(unsupported=[int(u['rd']) for u in r],geometry=[u['geometry'] for u in r],ridge=learned,repair_minus_harm=two)
    selection={}
    for name,v in rout.items():
        inds=select_order(v,r,len(r)//2)
        for arm in ['legacy','ranked','copy']:
            for how in ['plain','field','veto']:
                selection['/'.join([name,arm,how])]=sum(correct(u,fmt(u,merge(u,arm,how) if j in inds else u['t'],f)) for j,u in enumerate(r))
    chosen=max(selection,key=selection.get)
    out=dict(format_dev=format_counts,format=f,selection=selection,primary_half=chosen,thresholds=threshold,dev_reps=len(ix),dev_group_folds=5)
    (RES/'dev_decisions.json').write_text(json.dumps(out,indent=2))
    return r,X,XR,ok,gain,learned,two,pr,out
def main():
    dev,X,XR,ok,gain,ld,td,pr,designs=design()
    f=designs['format'];arms=[];formatrows=[];routing=[];risk=[];riskcases=[];deployment=[];sourcechoices=[];randoms=[]
    for sp in ('dev','cal','test','external'):
        rows=dev if sp=='dev' else base_records(sp,True)
        gr=[u['group'] for u in rows];nx=np.array([u['xt'] for u in rows]);nr=np.array([u['xr'] for u in rows])
        ridge=ld if sp=='dev' else model(X,gain,nx,'ridge')
        two=td if sp=='dev' else model(X,(gain>0).astype(int),nx,'logistic')-model(X,(gain<0).astype(int),nx,'logistic')
        p=pr if sp=='dev' else model(XR,ok,nr,'logistic')
        random=fixedex(rows);routes=dict(random=random,longest=[len(u['t']) for u in rows],unsupported=[int(u['rd']) for u in rows],geometry=[u['geometry'] for u in rows],ridge=ridge,repair_minus_harm=two)
        truthinc=[];oneread=[];oracle=[]
        for u in rows:
            sig=u['sig'];t=u['t'];inc=u['a'];refs=u['refs']
            aa={'visual':t,'legacy':u['j'],'ranked':u['k'],'copy':u['c'],'field_extract':fields(u['r'],u['d']),'incumbent':inc}
            for arm in ['legacy','ranked','copy']:
                for how in ['plain','field','veto']:aa[arm+'_'+how]=merge(u,arm,how)
            for method,v in aa.items():
                value=fmt(u,v,f);em,an=scores(value,refs);arms.append(dict(split=sp,id=u['id'],group=u['group'],method=method,em=em,anls=an,prediction=value))
            for method,v in [('visual',t),('legacy',u['j']),('incumbent',inc)]:
                for mode in ['raw','strip','acronym','evidence']:
                    value=fmt(u,v,mode);em,an=scores(value,refs);formatrows.append(dict(split=sp,id=u['id'],group=u['group'],qtype=u['d']['qt'],method=method,format=mode,em=em,anls=an,prediction=value))
            truthinc.append(correct(u,fmt(u,inc,f)));oneread.append(correct(u,fmt(u,t,f)));oracle.append(int(any(correct(u,fmt(u,v,f)) for v in [t,u['j'],u['k'],u['c']])))
        ix=reps(rows)
        for j,u in enumerate(rows):sourcechoices.append(dict(split=sp,id=u['id'],group=u['group'],rep=int(j in ix),reread=int(u['rd']),oracle=oracle[j]))
        for nm,sc,th in zip(['heuristic','logistic'],[[u['heur'] for u in rows],p],designs['thresholds']):
            arr=np.array(sc);o=np.array(truthinc)
            for j,u in enumerate(rows):riskcases.append(dict(split=sp,method=nm,id=u['id'],group=u['group'],rep=int(j in ix),score=arr[j],threshold=th,accept=int(arr[j]>=th),correct=o[j]))
            for cohort,indices in [('all',np.arange(len(rows))),('source_reps',np.array(ix))]:
                sel=indices[arr[indices]>=th];n=len(sel);errors=int((1-o[sel]).sum());ub=float(beta.ppf(.975,errors+1,n-errors)) if n>errors else 1.
                risk.append(dict(split=sp,method=nm,cohort=cohort,total=len(indices),accepted=n,errors=errors,coverage=n/len(indices),upper=ub,threshold=th,passes=int(sp=='cal' and cohort=='source_reps' and ub<=.10)))
        # Common post-read rule and identical read counts for the routing contrast.
        for part in [.25,.5,.75]:
            budget=int(len(rows)*part)
            for name,v in routes.items():
                ids=select_order(v,rows,budget)
                for idx,u in enumerate(rows):
                    read=idx in ids;chosen=u['a'] if read else u['t']
                    routing.append(dict(split=sp,id=u['id'],group=u['group'],budget=part,router=name,read=int(read),em=correct(u,fmt(u,chosen,f))))
            d=np.array(truthinc)-np.array(oneread);rng=np.random.default_rng(20261120);val=[int(sum(oneread)+d[rng.choice(len(rows),budget,replace=False)].sum()) for _ in range(1000)]
            randoms.append(dict(split=sp,budget=part,n=len(rows),reads=budget,mean=np.mean(val),p025=np.quantile(val,.025),p975=np.quantile(val,.975)))
        route,arm,how=designs['primary_half'].split('/')
        ids=select_order(routes[route],rows,len(rows)//2);old_ids=select_order(routes['unsupported'],rows,len(rows)//2)
        for j,u in enumerate(rows):
            base=fmt(u,u['t'],f)
            for name,cond,decision in [('visual',False,u['t']),('full_incumbent',bool(u['rd']),u['a']),
                ('incumbent_half',j in old_ids,u['a']),
                ('chosen_half',j in ids,merge(u,arm,how)),('legacy_one',True,u['j']),('ranked_one',True,u['k']),('copy_one',True,u['c'])]:
                v=fmt(u,decision,f) if cond else base;em,an=scores(v,u['refs']);calls=1+int(cond) if name not in ('legacy_one','ranked_one','copy_one') else 1
                deployment.append(dict(split=sp,method=name,id=u['id'],group=u['group'],calls=calls,em=em,anls=an))
    for n,v in [('answer_cases',arms),('format_cases',formatrows),('routing_cases',routing),('risk_cases',riskcases),('risk_summary',risk),('deployment_cases',deployment),('source_reps',sourcechoices),('random_control',randoms)]:saveframe(n+'.csv',v)
    for n,v,cols,baseline in [('answer',arms,['method'],'visual'),('format',formatrows,['method','format'],'raw'),('routing',routing,['budget','router'],'unsupported'),('deployment',deployment,['method'],'incumbent_half')]:
        df=pd.DataFrame(v);summary=[]
        for sp,sub in df.groupby('split'):
            for keys,a in sub.groupby(cols):
                keys=keys if isinstance(keys,tuple) else (keys,)
                b=sub
                for col,val in zip(cols[:-1],keys[:-1]):b=b[b[col]==val]
                b=b[b[cols[-1]]==baseline].set_index('id');a=a.set_index('id');b=b.reindex(a.index)
                zz=dict(split=sp,**dict(zip(cols,keys)),n=len(a),groups=a.group.nunique(),correct=int(a.em.sum()),em=a.em.mean(),**differences(a.em,b.em,a.group))
                if 'anls' in a:zz['anls']=a.anls.mean()
                if 'calls' in a:zz['calls']=a.calls.sum()
                if 'read' in a:zz['reads']=a.read.sum()
                summary.append(zz)
        saveframe(n+'_summary.csv',summary)
    print('completed decisions',designs['format'],designs['primary_half'],designs['thresholds'],flush=True)
if __name__=='__main__':main()
