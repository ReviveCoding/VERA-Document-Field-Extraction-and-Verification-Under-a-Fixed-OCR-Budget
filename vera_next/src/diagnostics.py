"""Numerators, additional paired contrasts, sufficiency and ambiguity analyses."""
from itertools import combinations
from measure import *
from scipy.stats import beta
from collections import Counter
def synthetic_punctuation():
    rows=[]
    cases=[
    ('abbreviation','Ph.D.','Ph.D.','degree Ph.D.'),('abbreviation','U.S.','U.S.','located in U.S.'),('abbreviation','Acme Inc.','Acme Inc.','manufacturer Acme Inc.'),('abbreviation','John Jr.','John Jr.','John Jr.'),('abbreviation','A.B.C.','A.B.C.','A.B.C.'),('abbreviation','Ltd.','Ltd.','Ltd.'),('abbreviation','Co.','Co.','Co.'),('abbreviation','Dr.','Dr.','Dr.'),
    ('extraneous','1997.','1997','fiscal year 1997'),('extraneous','3.14.','3.14','ratio 3.14'),('extraneous','New York.','New York','state New York'),('extraneous','$40.00.','$40.00','total $40.00'),('extraneous','F12.','F12','form F12'),('extraneous','June.','June','month June'),
    ('conflict','Acme Inc.','Acme Inc','Acme Inc'),('conflict','U.S.','U.S','U.S'),('conflict','Mr.','Mr','Mr'),('conflict','Dept.','Dept','Dept'),('conflict','no.','no.','no.'),
    ('identity','4.50','4.50','4.50'),('identity','A..','A..','A..'),('identity','...','...','...'),('identity','2022-01-01','2022-01-01','2022-01-01'),('missing','Jr.','Jr.','unreadable'),('missing','Mass.','Mass.','unreadable')]
    for j,(typ,ans,truth,ctx) in enumerate(cases):
        words=ctx.split();r=dict(ocr=words);d=dict(line_ids=[list(range(len(words)))],order={'fusion':[0]});sig=Signals(r,d)
        for f in ['raw','strip','acronym','evidence']:
            v= sig.fmt(ans,f);rows.append(dict(id=j,category=typ,ocr=ctx,prediction=ans,gold=truth,method=f,out=v,correct=int(v==truth)))
    saveframe('punctuation_challenge.csv',rows)
def main():
    synthetic_punctuation()
    df=pd.read_csv(RES/'answer_cases.csv',keep_default_na=False);dep=pd.read_csv(RES/'deployment_cases.csv');retr=pd.read_csv(RES/'retrieval_cases.csv');form=pd.read_csv(RES/'format_cases.csv',keep_default_na=False);risk=pd.read_csv(RES/'risk_cases.csv');location=pd.read_csv(RES/'location_cases.csv');code=pd.read_csv(RES/'planner_cases.csv')
    pair=[];joint=[];fmt=[];cost=[];sel=[];sample=[];box=[];codes=[];sensitivity=[]
    for sp in ['dev','cal','test','external']:
        a=df[df.split==sp];o=dep[dep.split==sp];rr=retr[retr.split==sp];ff=form[form.split==sp];rs=risk[(risk.split==sp)&(risk.rep==1)]
        def pairs(fld,table,comparisons):
            for base,target in comparisons:
                left=table[table.method==base].set_index('id');right=table[table.method==target].set_index('id').reindex(left.index);pair.append(dict(split=sp,track=fld,base=base,target=target,n=len(left),base_correct=left.em.sum(),new_correct=right.em.sum(),**differences(right.em,left.em,left.group)))
        pairs('single_or_gate',a,[('visual','incumbent'),('legacy','incumbent'),('legacy','ranked'),('ranked','copy'),('incumbent','ranked_plain'),('incumbent','copy_field'),('incumbent','legacy_veto'),('visual','field_extract')])
        pairs('deployment',o,[('incumbent_half','chosen_half'),('full_incumbent','chosen_half'),('visual','chosen_half'),('legacy_one','chosen_half'),('ranked_one','chosen_half')])
        get=lambda data,col,val: data[data[col]==val].set_index('id')
        legacy=get(rr,'arm','legacy');fusion=get(rr,'arm','fusion').reindex(legacy.index);j=get(a,'method','legacy').reindex(legacy.index);k=get(a,'method','ranked').reindex(legacy.index)
        for c1 in (0,1):
            for c2 in (0,1):
                idx=(legacy.ctx==c1)&(fusion.ctx==c2);j0=j[idx];k0=k[idx]
                joint.append(dict(split=sp,old_contains=c1,new_contains=c2,n=idx.sum(),legacy_correct=j0.em.sum(),reranked_correct=k0.em.sum(),repairs=((k0.em-j0.em)>0).sum(),harms=((k0.em-j0.em)<0).sum()))
        for nm,d0 in ff[ff.method=='incumbent'].groupby('format'):
            for cat,dd in d0.groupby('qtype'):
                raw=ff[(ff.method=='incumbent')&(ff.format=='raw')].set_index('id').reindex(dd.id);dd=dd.set_index('id');fmt.append(dict(split=sp,method=nm,qtype=cat,n=len(dd),correct=dd.em.sum(),**differences(dd.em,raw.em,dd.group)))
        for arm in ['visual','legacy','ranked','copy']:
            vv=list(predictions(sp,arm).values());v=np.array([r['batch_s']/r['batch_n'] for r in vv])
            cost.append(dict(split=sp,arm=arm,n=len(v),allocated_seconds=v.sum(),mean=v.mean(),median=np.median(v),p95=np.quantile(v,.95)))
        for nm,t in rs.groupby('method'):
            dev=risk[(risk.split=='dev')&(risk.rep==1)&(risk.method==nm)]
            for q in [0,.25,.5,.70,.85,.90,.95]:
                th=np.quantile(dev.score,q);selected=t[t.score>=th];n=len(selected);e=int((1-selected.correct).sum());u=beta.ppf(.975,e+1,n-e) if n>e else 1.
                sensitivity.append(dict(split=sp,method=nm,dev_quantile=q,threshold=th,n=n,errors=e,upper=u))
    for sp in ['dev','test','cal','external','annotated']:
        z=location[location.split==sp]
        for nm in ['ranked_line','within_line_residual','any_answer_span','guarded_span','guarded_residual','gated_answer_span']:
            t=z[z.arm==nm].set_index('id');b=z[z.arm=='ranked_line'].set_index('id').reindex(t.index);q=z[z.arm=='query_line'].set_index('id').reindex(t.index)
            box.append(dict(split=sp,method=nm,n=len(t),iou=t.iou.mean(),first_iou=t.first_iou.mean(),ties=int((t.ocr_occurrences>1).sum()),**differences(t.iou,b.iou,t.group),vs_query=t.iou.mean()-q.iou.mean()))
    for (sp,nm),z in code.groupby(['split','method']):
        z=z.set_index('id');b=code[(code.split==sp)&(code.method=='three')].set_index('id').reindex(z.index)
        codes.append(dict(split=sp,method=nm,n=len(z),correct=z.correct.sum(),**differences(z.correct,b.correct,z.family)))
    for errors in [0,1,2,3,4,5]:
        n=next(n for n in range(errors+1,600) if beta.ppf(.975,errors+1,n-errors)<=.10)
        sample.append(dict(errors=errors,min_independent_sources=n,upper=beta.ppf(.975,errors+1,n-errors)))
    for nm,d in [('paired_contrasts',pair),('evidence_read_joint',joint),('punctuation_types',fmt),('decoder_costs',cost),('risk_sensitivity',sensitivity),('risk_sample_size',sample),('location_vs_rank',box),('planner_intervals',codes)]:saveframe(nm+'.csv',d)
    print('done')
if __name__=='__main__':main()
