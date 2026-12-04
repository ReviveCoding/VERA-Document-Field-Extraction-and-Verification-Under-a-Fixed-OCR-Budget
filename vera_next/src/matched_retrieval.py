"""Distinguish ranking from use of previously unused context budget, question by question."""
import numpy as np
import pandas as pd
from measure import *
def prepare_lines(lines):
    return [(text, len(text), sum(token != '|' for token in text.split())) for text, _ in lines]


def pack_prepared(lines, order, word_budget, char_budget):
    words = chars = 0
    selected = []
    for index in order:
        text, length, word_count = lines[index]
        cost = length + (3 if selected else 0)
        if text and words + word_count <= word_budget and chars + cost <= char_budget:
            selected.append(index)
            words += word_count
            chars += cost
    return ' | '.join(lines[index][0] for index in sorted(selected))


def pack(lines, order, word_budget, char_budget):
    return pack_prepared(prepare_lines(lines), order, word_budget, char_budget)


def main():
    rows=[]
    for sp in ['dev','cal','test','external','annotated']:
        ev=evidence(sp);g=gold(sp)
        for r in inputs(sp):
            i=r['id'];d=ev[i];ctx=r['context'];W=sum(t!='|' for t in ctx.split());C=len(ctx)
            L=[(' '.join(r['ocr'][j] for j in ids),ids) for ids in d['line_ids']]
            prepared = prepare_lines(L)
            for arm in ['legacy','lex','geometry','learned','fusion','fusion_full']:
                if arm=='legacy':value=ctx
                elif arm=='fusion_full':value=d['contexts']['fusion']
                else:value=pack_prepared(prepared,d['order'][arm],W,C)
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
