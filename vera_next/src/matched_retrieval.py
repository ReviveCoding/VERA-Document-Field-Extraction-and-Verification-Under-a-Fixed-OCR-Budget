"""Distinguish ranking from use of previously unused context budget, question by question."""
import numpy as np
import pandas as pd
from measure import *
def pack(lines,order,word_budget,char_budget):
    used=0;chars=0;result=[]
    for j in order:
        s,ids=lines[j];cost=len(s)+(3 if result else 0);word_count=sum(t!='|' for t in s.split())
        if not s or used+word_count>word_budget or chars+cost>char_budget:continue
        result.append(j);used+=word_count;chars+=cost
    return ' | '.join(lines[j][0] for j in sorted(result))
def main():
    rows=[]
    for sp in ['dev','cal','test','external','annotated']:
        ev=evidence(sp);g=gold(sp)
        for r in inputs(sp):
            i=r['id'];d=ev[i];ctx=r['context'];W=sum(t!='|' for t in ctx.split());C=len(ctx)
            L=[(' '.join(r['ocr'][j] for j in ids),ids) for ids in d['line_ids']]
            for arm in ['legacy','lex','geometry','learned','fusion','fusion_full']:
                if arm=='legacy':value=ctx
                elif arm=='fusion_full':value=d['contexts']['fusion']
                else:value=pack(L,d['order'][arm],W,C)
                words=sum(t!='|' for t in value.split());chars=len(value)
                if arm!='fusion_full':assert words<=W and chars<=C
                rows.append(dict(split=sp,arm=arm,id=i,group=r['group'],page=r['page'],char_cap=C,word_cap=W,chars=chars,words=words,contains=int(any(support(u,value) for u in g[i]))))
    saveframe('retrieval_matched_cases.csv',rows);df=pd.DataFrame(rows);out=[]
    for sp,a in df.groupby('split'):
        base=a[a.arm=='legacy'].set_index('id')
        for nm,d in a.groupby('arm'):
            d=d.set_index('id');b=base.reindex(d.index);out.append(dict(split=sp,arm=nm,n=len(d),hits=d.contains.sum(),mean_chars=d.chars.mean(),mean_words=d.words.mean(),**differences(d.contains,b.contains,d.group)))
    saveframe('retrieval_matched_summary.csv',out)
if __name__=='__main__':main()
