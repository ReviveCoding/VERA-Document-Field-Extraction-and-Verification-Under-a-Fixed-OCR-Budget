"""Gold-free document retrieval and grouping. Evaluation labels live in a separate file."""
import hashlib, json, re, math
from pathlib import Path
from collections import defaultdict
from io import BytesIO
from PIL import Image
ROOT=Path(__file__).resolve().parents[1]
INPUT=ROOT.parent/'vera_session'/'inputs'
STOP=set('a an and are as at be by do does for from how in is it of on or the this to was were what which who with document page mentioned shown written according given letter'.split())
def key(value):
    return int.from_bytes(hashlib.sha256(value.encode()).digest()[:8],'big')
def tokens(s):
    return re.findall(r"[a-z0-9]+",s.lower())
def pieces(words,boxes):
    rows=[]; current=[]; ids=[]
    for i,w in enumerate(words):
        if current:
            a,b=boxes[i-1],boxes[i]
            if b[0]+24<a[0] or abs(b[1]-a[1])>16 or len(current)>=16:
                rows.append((' '.join(current),ids)); current=[];ids=[]
        current.append(w);ids.append(i)
    if current: rows.append((' '.join(current),ids))
    return rows
def retrieve(q,words,boxes):
    lines=pieces(words,boxes)
    if not lines:return '',[],0.
    wanted=set(tokens(q))-STOP
    lex=[set(tokens(s)) for s,_ in lines]
    weights={t:1+math.log((len(lines)+1)/(1+sum(t in l for l in lex))) for t in wanted}
    def score(i):
        nearby=lex[i] | (lex[i-1] if i else set())
        return sum(weights[t] for t in wanted & lex[i])+.22*sum(weights[t] for t in wanted & nearby)
    ranked=sorted(range(len(lines)),key=lambda i:(-score(i),i))
    ids=set()
    for i in ranked:
        extra={j for j in (i-1,i,i+1) if 0<=j<len(lines)}
        if sum(len(lines[j][1]) for j in ids|extra)<=90:ids.update(extra)
        if len(ids)>=9:break
    if not ids: ids={ranked[0]}
    text=' | '.join(lines[j][0] for j in sorted(ids))
    near=sorted({idx for j in range(max(0,ranked[0]-1),min(len(lines),ranked[0]+2)) for idx in lines[j][1]})
    return text[:750],near,score(ranked[0])
def build():
    import pyarrow.parquet as pq
    rows=[];gold={}; page_links=defaultdict(set);image_dir=ROOT/'data'/'images';image_dir.mkdir(exist_ok=True)
    for file in sorted((INPUT/'doc').glob('*.parquet')):
        official=file.name.split('-')[0]
        for batch in pq.ParquetFile(file).iter_batches(batch_size=16):
            for r in batch.to_pylist():
                p=hashlib.sha256(r['image']['bytes']).hexdigest()[:28]
                path=image_dir/(p+'.img')
                if not path.exists():path.write_bytes(r['image']['bytes'])
                i=r['id'];w=r['words'];b=r['bounding_boxes'];q=r['query']['en']
                refs=re.findall(r'industrydocuments\.ucsf\.edu/docs/([a-z0-9]{6,12})',''.join(w[-35:]).lower())
                page_links[p].update(refs)
                context,near,overlap=retrieve(q,w,b)
                rows.append(dict(id=i,page=p,official=official,q=q,ocr=w,boxes=b,context=context,near=near,overlap=overlap))
                gold[i]=r['answers']
    parents={p:p for p in page_links}
    def parent(p):
        while p!=parents[p]:
            parents[p]=parents[parents[p]];p=parents[p]
        return p
    owner={}
    for p,refs in page_links.items():
        for x in refs:
            other=owner.setdefault(x,p)
            p1,p2=parent(p),parent(other)
            if p1!=p2: parents[max(p1,p2)]=min(p1,p2)
    for r in rows:r['group']=parent(r['page'])
    test_groups={r['group'] for r in rows if r['official']=='test'}
    groups=sorted({r['group'] for r in rows}-test_groups,key=lambda g:key('partition17'+g))
    fit=set(groups[:len(groups)//2]);dev=set(groups[len(groups)//2:3*len(groups)//4])
    out=[]
    for r in rows:
        g=r['group']
        if r['official']=='train' and g in test_groups: continue
        r['split']='test' if r['official']=='test' else 'fit' if g in fit else 'dev' if g in dev else 'cal'
        out.append(r)
    text=lambda a:'\n'.join(json.dumps(r,ensure_ascii=False) for r in a)+'\n'
    (ROOT/'data'/'inputs.jsonl').write_text(text(out));(ROOT/'data'/'gold.json').write_text(json.dumps(gold))
    (ROOT/'results'/'doc_manifest.jsonl').write_text(text([{k:r[k] for k in ('id','group','page','official','split')} for r in out]))
    from collections import Counter
    print('rows',len(rows),'retained',Counter(r['split'] for r in out),'groups',Counter(s for g,s in set((r['group'],r['split']) for r in out)),flush=True)
if __name__=='__main__':build()
