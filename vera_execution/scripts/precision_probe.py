"""Exploratory real-input quantization comparison on the pre-existing overlap of checkpoint checks."""
import json,csv
from pathlib import Path
from doc_score import scores
ROOT=Path(__file__).resolve().parents[1];R=ROOT/'results'
def main():
    gold=json.loads((ROOT/'data'/'gold.json').read_text())
    files=['lightweight_text_check.jsonl','int8_check.jsonl']
    if any(not (R/n).is_file() for n in files):return
    def read(name):return {(r['arm'],r['id']):r for r in map(json.loads,(R/name).read_text().splitlines())}
    a,b=map(read,files);out=[]
    for arm in ['V','O']:
        ids=[k for k in a.keys() & b.keys() if k[0]==arm];y=[scores(a[k]['answer'],gold[k[1]])[0] for k in ids];z=[scores(b[k]['answer'],gold[k[1]])[0] for k in ids]
        out.append(dict(arm=arm,paired_questions=len(ids),BF16_correct=sum(y),INT8_correct=sum(z),strings_equal=sum(a[k]['answer']==b[k]['answer'] for k in ids),repair=sum(v>u for v,u in zip(z,y)),harm=sum(v<u for v,u in zip(z,y)),sampling='convenience overlap of short prompts; batch sizes differ'))
    with (R/'doc_precision_probe.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=out[0]);w.writeheader();w.writerows(out)
if __name__=='__main__':main()
