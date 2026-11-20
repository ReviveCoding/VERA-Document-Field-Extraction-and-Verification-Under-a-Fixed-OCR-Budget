"""Measure coverage and errors for prespecified multi-view and field comparisons."""
from collections import Counter
from scipy.stats import beta
import pandas as pd
from policies import *
def main():
    decisions=json.loads((RES/'dev_decisions.json').read_text());mode=decisions['format'];out=[]
    for sp in ['dev','cal','test','external']:
        rr=base_records(sp,True);ix=set(reps(rr))
        # The plain geometry-link extractor is available for all four data splits.
        for j,u in enumerate(rr):
            z=[plain(fmt(u,u[k],mode)) for k in ['t','j','k','c']];counts=Counter(z);common=max(z,key=lambda s:counts[s]);field=plain(fmt(u,fields(u['r'],u['d']),mode))
            n,where,match=u['sig'].stats(common);nt,wt,_=u['sig'].stats(z[0]);nf,wf,_=u['sig'].stats(field)
            tests=[('two_agree',z[0],z[0]==z[1] and nt==1 and wt<3,2),
              ('three_of_four',common,counts[common]>=3 and n==1 and where<3 and match,4),
              ('field_agree',field,counts.get(field,0)>=2 and nf==1 and wf<3,4)]
            for method,value,allowed,calls in tests:
                out.append(dict(split=sp,method=method,id=u['id'],group=u['group'],rep=int(j in ix),accept=int(bool(allowed and value)),correct=correct(u,value),views=calls))
    saveframe('risk_agreement_cases.csv',out);df=pd.DataFrame(out);summary=[]
    for (sp,method),z in df.groupby(['split','method']):
        for cohort,ss in [('all',z),('source_reps',z[z.rep==1])]:
            kept=ss[ss.accept==1];n=len(kept);errs=int((1-kept.correct).sum());upper=beta.ppf(1-.05/3,errs+1,n-errs) if n>errs else 1.
            summary.append(dict(split=sp,method=method,cohort=cohort,total=len(ss),accepted=n,errors=errs,upper=upper,views=int(ss.views.iloc[0])))
    saveframe('risk_agreement_summary.csv',summary)
if __name__=='__main__':main()
