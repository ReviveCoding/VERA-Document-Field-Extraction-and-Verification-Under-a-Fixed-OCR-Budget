"""Offline oracle diagnostics from previously observed reads. No extra physical reads."""
import csv,gzip,json,sqlite3,collections
from pathlib import Path
home=Path(__file__).resolve().parents[1];res=home/'results';cache=home/'cache'
def norm(t):return ' '.join(t.lower().split())
def main():
    qs=[q for name in ('funsd','external') for q in json.loads((res/(name+'_manifest.json')).read_text()) if q['split']!='fit']
    menu=json.load(gzip.open(cache/'menu_base.json.gz','rt'));c=sqlite3.connect(cache/'reads.sqlite');raw={(p,box,m):txt for p,box,m,txt in c.execute('select page,rect,reader,raw from reads')};c.close()
    selected={(v['id'],v['arm']):v['em'] for v in map(json.loads,gzip.open(res/'field_records_before_geo.jsonl.gz','rt')) if v['arm'] in ('25','29')};out=collections.defaultdict(collections.Counter)
    for q in qs:
        i=q['id'];truth=norm(q['answer']);hits=[]
        for k,readers in [('02',['psm7','psm6','ctc','trocr']),('15',['psm7','psm6','ctc'])]:
            a=menu[i][k];rect=','.join(map(str,a['rect']));hits.append([norm(raw[q['page'],rect,m])==truth for m in readers])
        first=[norm(menu[i][k]['base'])==truth for k in ('02','15')]
        for s in [q['split']]+(['FUNSD522'] if q['split'] in ('original','additional') else []):
            row=out[s];row['n']+=1;row['psm7_raw']+=hits[0][0];row['psm7_or_trocr']+=hits[0][0] or hits[0][3];row['any_of_four_fixed_raw']+=any(hits[0]);row['actual_preselector25']+=selected[i,'25'];row['any_of_seven_joint_with_fallback']+=any(hits[0]+hits[1]+first);row['actual_joint29']+=selected[i,'29']
    with (res/'reader_opportunity.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['split',*next(iter(out.values()))]);w.writeheader();w.writerows(dict(split=s,**v) for s,v in out.items())
    print(dict(out['FUNSD522']),dict(out['external']))
if __name__=='__main__':main()
