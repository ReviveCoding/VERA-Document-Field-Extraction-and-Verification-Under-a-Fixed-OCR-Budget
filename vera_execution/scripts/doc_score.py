"""Score sealed predictions, select baselines on development, and test independent calibration."""
import csv, hashlib,json,math,re,sys,collections
from pathlib import Path
import numpy as np
from scipy.stats import beta
from sklearn.linear_model import LogisticRegression,Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import ExtraTreesRegressor
from doc_inputs import ROOT,key,tokens,STOP,pieces
def normal(x):return ' '.join(x.lower().split())
def dist(a,b):
    row=list(range(len(b)+1))
    for i,x in enumerate(a,1):
        v=[i]
        for j,y in enumerate(b,1):v.append(min(v[-1]+1,row[j]+1,row[j-1]+(x!=y)))
        row=v
    return row[-1]
def scores(answer,refs):
    s=normal(answer);rs=[normal(g) for g in refs]; exact=int(s in rs);val=max(1-dist(s,x)/max(1,len(s),len(x)) for x in rs)
    return exact,val if val>.5 else 0.
def write(name,rows):
    if not rows:raise ValueError(name)
    with (ROOT/'results'/(name+'.csv')).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader();w.writerows(rows)
def interval(diff,groups):
    _,ids=np.unique(groups,return_inverse=True);m=max(ids)+1;cnt=np.bincount(ids);sx=np.bincount(ids,weights=diff)
    rng=np.random.default_rng(987142); ix=rng.integers(0,m,(2000,m))
    return list(np.quantile(sx[ix].sum(1)/cnt[ix].sum(1),[.025,.975]))
def support(answer,words):
    a=tokens(answer);w=tokens(' '.join(words))
    exact=int(bool(a) and (' '+' '.join(a)+' ') in (' '+' '.join(w)+' '));frac=sum(t in set(w) for t in a)/max(1,len(a));return exact,frac
def cp(k,n,d):return float(beta.ppf(1-d,k+1,n-k)) if 0<=k<n else 1.
def qfeatures(r,g):
    q=r['q'].lower();a=g['answer']
    return [g['confidence'],g['tokens'],len(q),len(a),int(bool(re.search(r'\d',a))),*[int(k in q) for k in ['date','name','how many','number','what is','when','who','where','amount','address','first','last']]]
def prob(x,err,ids,method,proxy):
    if method=='confidence':return 1-x[:,0]
    if method=='ocr_exact':return 1-x[:,-2]
    if method=='residual':
        p=np.clip(proxy,.01,.99);m=make_pipeline(StandardScaler(),Ridge(alpha=30)).fit(x[ids],err[ids]-p[ids]);return np.clip(p+m.predict(x),.0001,.9999)
    if method=='flex':
        return ExtraTreesRegressor(n_estimators=80,min_samples_leaf=7,max_depth=7,random_state=11,n_jobs=1).fit(x[ids],err[ids]).predict(x)
    if np.unique(err[ids]).size<2:return np.full(len(x),(err[ids].sum()+1)/(len(ids)+2))
    m=make_pipeline(StandardScaler(),LogisticRegression(C=.1,max_iter=500)).fit(x[ids],err[ids]);return m.predict_proba(x)[:,1]
def evidence_weak(row,refs):
    w=[t.lower().strip(' ,.:;!?()') for t in row['ocr']];spans=[]
    for ref in refs:
        tok=[t.lower().strip(' ,.:;!?()') for t in ref.split()]
        if not tok or not any(tok):continue
        spans.extend(set(range(i,i+len(tok))) for i in range(len(w)-len(tok)+1) if w[i:i+len(tok)]==tok)
    n=len(w);sz=min(len(row['near']),n)
    def hit(ids):return int(any(s<=ids for s in spans))
    if not spans:return [0,0,0,0,len(w),sz]
    return [1,hit(set(row['near'])),hit(set(range(sz))),hit(set(range(max(0,(n-sz)//2),max(0,(n-sz)//2)+sz))),n,sz]
def main():
    base=ROOT/'results';rows=[json.loads(l) for l in (ROOT/'data'/'inputs.jsonl').read_text().splitlines()]; gold=json.loads((ROOT/'data'/'gold.json').read_text())
    raw=[json.loads(l) for l in (base/'doc_generations.jsonl').read_text().splitlines()];g={(z['arm'],z['id']):z for z in raw};assert len(g)==len(raw)
    N=len(rows); arms=['V','VO','O']; ids=np.array([r['id'] for r in rows]);grp=np.array([r['group'] for r in rows]); split=np.array([r['split'] for r in rows]);ix={s:np.flatnonzero(split==s) for s in ['fit','dev','cal','test']}
    rep={}
    for s,jj in ix.items():
        rep[s]=np.array([min(jj[grp[jj]==h],key=lambda i:key('rep'+ids[i])) for h in sorted(set(grp[jj]))])
    test=ix['test'];fit=ix['fit'];dev=ix['dev'];features={};true={};val={};risk={};audit=[];row_stats=[];raw_scores=[];loc=[];pairs=[];corrupt=[];timings=[]
    weak={r['id']:evidence_weak(r,gold[r['id']]) for r in rows if r['split']=='test'}
    for i,values in weak.items():loc.append(dict(id=i,extractive_occurrence=values[0],query_window=values[1],prefix_window=values[2],middle_window=values[3],ocr_words=values[4],window_words=values[5]))
    for arm in arms+['copy','irrelevant','crop','blank']:
        sub=np.array([i for i in range(N) if (arm,ids[i]) in g]);n=len(sub)
        if arm in arms:assert n==N,(arm,n,N)
        else:assert n==64,(arm,n)
        y=[];an=[];fe=[]
        for i in sub:
            z=g[arm,ids[i]];em,av=scores(z['answer'],gold[ids[i]]);y.append(em);an.append(av);sup=support(z['answer'],rows[i]['ocr']);fe.append(qfeatures(rows[i],z)+list(sup))
            raw_scores.append(dict(id=ids[i],group=grp[i],split=split[i],arm=arm,em=em,anls=av,generated_tokens=z['tokens'],confidence=z['confidence'],ocr_match=sup[0],ocr_fraction=sup[1]))
        arr=np.asarray(y);an=np.asarray(an);fe=np.asarray(fe)
        for sn in sorted(set(split[sub])):
            keep=np.flatnonzero(split[sub]==sn);subg=grp[sub[keep]]
            row_stats.append(dict(arm=arm,split=sn,n=len(keep),groups=len(set(subg)),correct=int(arr[keep].sum()),em=arr[keep].mean(),anls=an[keep].mean(),mean_tokens=fe[keep,1].mean()))
        batches={g[arm,ids[i]]['batch_id']:g[arm,ids[i]] for i in sub}
        total=sum(z['batch_s'] for z in batches.values())
        timings.append(dict(arm=arm,n=n,batches=len(batches),sigma='full batch; cold and cache hits mixed',p50_batch_s=np.median([v['batch_s'] for v in batches.values()]),p95_batch_s=np.quantile([v['batch_s'] for v in batches.values()],.95),throughput_q_s=n/total,total_batched_s=total,max_process_rss_mib=max(v['rss_mib'] for v in batches.values()),vision_page_cache_misses=sum(z.get('cache_misses',0) for z in batches.values())))
        if arm not in arms:
            a0='VO' if arm in ['copy','irrelevant'] else 'V'
            base_ok=np.array([scores(g[a0,ids[i]]['answer'],gold[ids[i]])[0] for i in sub]);diff=arr-base_ok;lo,hi=interval(diff,grp[sub]);corrupt.append(dict(arm=arm,base=a0,n=n,groups=len(set(grp[sub])),base_correct=base_ok.sum(),target_correct=arr.sum(),repair=((arr==1)&(base_ok==0)).sum(),harm=((arr==0)&(base_ok==1)).sum(),delta=diff.mean(),lo=lo,hi=hi));continue
        features[arm]=fe;true[arm]=arr;val[arm]=an;err=1-arr
        pr=np.clip(1-(.45*fe[:,0]+.55*fe[:,-2]),.01,.99)
        for B in [25,60,len(rep['fit']),len(fit)]:
            tr=sorted(rep['fit'],key=lambda i:key('audit'+ids[i]))[:B] if B<=len(rep['fit']) else fit
            for method in ['confidence','ocr_exact','direct','residual','flex']:
                pp=prob(fe,err,tr,method,pr);err_t=err[test];p=np.clip(pp[test],1e-7,1-1e-7)
                audit.append(dict(arm=arm,budget=B,actual_gold_fit=0 if method in ['confidence','ocr_exact'] else len(tr),verifier=method,test_n=len(test),brier=np.mean((p-err_t)**2),logloss=-np.mean(err_t*np.log(p)+(1-err_t)*np.log(1-p)),false_accept_at_risk10=int(((p<=.1)&(err_t==1)).sum()),accepted_at_risk10=int((p<=.1).sum())))
                if B==len(fit) and method=='direct':risk[arm]=pp
    for a,b in [('V','VO'),('V','O'),('O','VO')]:
        u=true[a][test];v=true[b][test];lo,hi=interval(v-u,grp[test]);al,ah=interval(val[b][test]-val[a][test],grp[test]);pairs.append(dict(base=a,target=b,n=len(test),groups=len(set(grp[test])),both_correct=((u==1)&(v==1)).sum(),both_wrong=((u==0)&(v==0)).sum(),repair=((u==0)&(v==1)).sum(),harm=((u==1)&(v==0)).sum(),delta=(v-u).mean(),lo=lo,hi=hi,anls_delta=(val[b][test]-val[a][test]).mean(),anls_lo=al,anls_hi=ah))
    pre=features['V'][:,:-2];gain=true['VO']-true['V']
    model=ExtraTreesRegressor(n_estimators=128,min_samples_leaf=18,max_depth=6,random_state=473,n_jobs=1).fit(pre[fit],gain[fit])
    seed_score=np.array([key('route'+s)/2**64 for s in ids]);typ=np.array([int(any(t in r['q'].lower() for t in ['number','date','how many','amount'])) for r in rows])
    vals={'random':seed_score,'low_conf':1-pre[:,0],'query_type':typ+seed_score*1e-5,'gain':model.predict(pre),'oracle':gain}
    def sel(method,p,ii):
        k=int(np.floor(p*len(ii)));c=np.zeros(len(ii),bool);c[np.lexsort((seed_score[ii],-vals[method][ii]))[:k]]=True;return c
    def outcomes(v,ii):return np.where(v,true['VO'][ii],true['V'][ii])
    def robust_threshold(method):
        # Fixed tie-breaking with the same paired composite key. No gold/cost of OCR at routing time.
        ordered=sorted(dev,key=lambda i:(-vals[method][i],seed_score[i]));k=len(ordered)//2;end=ordered[max(0,k-1)];return (float(vals[method][end]),float(seed_score[end]))
    budget=.5
    simple=max(['random','low_conf','query_type'],key=lambda m:outcomes(sel(m,.5,dev),dev).mean())
    policies=[]; point=[];raw_policy=[];budget_best={}
    for b in [0,.25,.5,.75,1.]:
        chosen=max(['random','low_conf','query_type'],key=lambda m:outcomes(sel(m,b,dev),dev).mean());budget_best[str(b)]=chosen
        base_ok=outcomes(sel(chosen,b,test),test)
        for m in vals:
            c=sel(m,b,test);ok=outcomes(c,test);d=ok-base_ok;lo,hi=interval(d,grp[test])
            policies.append(dict(budget=b,policy=m,simple_on_dev=chosen,n=len(test),upgrades=c.sum(),correct=ok.sum(),em=ok.mean(),delta_vs_simple=d.mean(),lo=lo,hi=hi,repair=((true['V'][test]==0)&(ok==1)).sum(),harm=((true['V'][test]==1)&(ok==0)).sum()))
            if b==.5:
                for i,sel0,yes in zip(test,c,ok):raw_policy.append(dict(id=ids[i],group=grp[i],policy=m,upgraded=int(sel0),correct=yes))
    base_risk_without_ocr=prob(pre,1-true['V'],fit,'direct',None)
    for nm,m in [('dev_simple',simple),('learned','gain')]:
        th,tie=robust_threshold(m)
        c=(vals[m]>th)|((vals[m]==th)&(seed_score<=tie));ok=outcomes(c,np.arange(N));risk_sel=np.where(c,risk['VO'],base_risk_without_ocr)
        dv=rep['dev'];ca=rep['cal'];te=rep['test'];ls=[]
        for th2 in sorted(set(risk_sel[dv])):
            ac=risk_sel[dv]<=th2; nn=ac.sum()
            if nn>0 and np.mean(1-ok[dv][ac])<=.1:ls.append(float(th2))
        cutoff=max(ls) if ls else -1.;ev=risk_sel<=cutoff;tw=ev[ca];k=int((1-ok[ca][tw]).sum());n=int(tw.sum());up=cp(k,n,.025);pass_=n>0 and up<=.1
        unc=ev[te];ap=unc & pass_;at=ev[test]&pass_
        point.append(dict(role=nm,policy=m,dev_groups=len(dv),cal_groups=len(ca),test_groups=len(te),cut=cutoff,route_cut=th,route_tie=tie,cal_accepted=n,cal_errors=k,exact_upper=up,qualifies=int(pass_),test_groups_pre_gate=int(unc.sum()),test_group_errors_pre_gate=int((1-ok[te][unc]).sum()),test_groups_released=int(ap.sum()),test_group_released_errors=int((1-ok[te][ap]).sum()),test_q_released=int(at.sum()),test_q_total=len(test),test_upgrade_fraction=c[test].mean()))
    for name,rs in [('doc_arms',row_stats),('doc_scored',raw_scores),('doc_pairs',pairs),('doc_diagnostics',corrupt),('doc_audit',audit),('doc_policy',policies),('doc_primary_rows',raw_policy),('doc_certification',point),('doc_weak_localization',loc),('doc_timing',timings)]:write(name,rs)
    (base/'doc_selection.json').write_text(json.dumps(dict(B50_simple=simple,strong_baselines=budget_best,lookup_only_gold_fields=['answers'],bootstrap_n=2000),indent=2))
    print('completed',len(raw),'generations',len(test),'test',len(rep['test']),'groups',flush=True)
if __name__=='__main__':main()
