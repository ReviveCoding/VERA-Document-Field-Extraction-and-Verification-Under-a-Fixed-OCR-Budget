"""Compute provisional tables only for split/arm cells with every requested physical read present."""
import csv,sqlite3,gzip,json,collections
from pathlib import Path
home=Path(__file__).resolve().parents[1];cache=home/'cache';res=home/'results'
def plain(x):return ' '.join(x.lower().split())
def main():
    man=[q for f in ['funsd','external'] for q in json.loads((res/(f+'_manifest.json')).read_text()) if q['split']!='fit']
    data={q['id']:{} for q in man}
    for path in [cache/'menu_base.json.gz',cache/'menu_pair.json.gz']:
        if path.exists():
            for i,d in json.load(gzip.open(path)).items():data[i].update(d)
    db=sqlite3.connect(cache/'reads.sqlite')
    reads={(p,r,m):(a,c,s) for p,r,m,a,c,s in db.execute('select * from reads')};db.close()
    counters=collections.defaultdict(list);sz=collections.Counter(q['split'] for q in man)
    field=[]
    for q in man:
        loc=data[q['id']]
        for k,v in loc.items():
            read=reads.get((q['page'],','.join(map(str,v['rect'])),'psm7'))
            if read is None:continue
            raw,c,sec=read;answer=raw if raw and c>=75 else v['base'];ok=int(plain(answer)==plain(q['answer']))
            counters[q['split'],k].append(ok);field.append(dict(id=q['id'],page=q['page'],split=q['split'],arm=k,truth=q['answer'],truth_box=q['truth'],crop=v['rect'],first=v['base'],raw=raw,confidence=c,prediction=answer,exact=ok,seconds=sec))
    out=[dict(split=s,arm=k,n=len(v),exact=sum(v)) for (s,k),v in sorted(counters.items()) if len(v)==sz[s]]
    dest=res/'completed_locator_cells.csv'
    with dest.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['split','arm','n','exact']);w.writeheader();w.writerows(out)
    with gzip.open(res/'locator_fields_in_progress.jsonl.gz','wt') as f:
        for e in field:f.write(json.dumps(e)+'\n')
    print(len(out),len(field))
if __name__=='__main__':main()
