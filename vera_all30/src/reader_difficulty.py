import csv,gzip,json,collections
from pathlib import Path
r=Path(__file__).resolve().parents[1]/'results'
def norm(s):return ' '.join(s.lower().split())
def main():
    groups=collections.defaultdict(list)
    with gzip.open(r/'fixed_crop_neural_crosscheck.jsonl.gz','rt') as f:
        for l in f:
            row=json.loads(l);s=norm(row['truth']);length='1-8' if len(s)<=8 else '9-25' if len(s)<=25 else '26-45' if len(s)<=45 else '46+'
            supported=len(s)<=45 and all(32<=ord(ch)<=126 for ch in s)
            for split in [row['split']]+(['FUNSD522'] if row['split'] in ('original','additional') else []):
                groups[row['reader'],split,'reference_length',length].append(row)
                groups[row['reader'],split,'within_necessary_CTC_character_conditions',str(int(supported))].append(row)
    out=[]
    for (m,s,ax,b),rs in sorted(groups.items()):
        out.append(dict(reader=m,split=s,group_type=ax,group=b,n=len(rs),reader_exact=sum(z['em'] for z in rs),psm7_exact=sum(z['psm7_em'] for z in rs),empty_outputs=sum(not norm(z['raw']) for z in rs)))
    with (r/'reader_difficulty.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(out[0]));w.writeheader();w.writerows(out)
    print([x for x in out if x['reader']=='ctc' and x['split'] in ['FUNSD522','external'] and x['group_type'].startswith('within')])
if __name__=='__main__':main()
