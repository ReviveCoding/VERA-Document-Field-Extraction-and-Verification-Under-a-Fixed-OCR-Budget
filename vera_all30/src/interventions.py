from featurize import *
from concurrent.futures import ThreadPoolExecutor
def typ(s):return (any(c.isalpha() for c in s),any(c.isdigit() for c in s))
def compatible(a,b):
    x,y=a['box'],b['box']
    if min(x[2]-x[0],x[3]-x[1],y[2]-y[0],y[3]-y[1])<=0:return False
    return (typ(a['text'])==typ(b['text']) and plain(a['text'])!=plain(b['text']) and overlap(x,y)==0 and .4<=(x[2]-x[0])/(y[2]-y[0])<=2.5 and .4<=(x[3]-x[1])/(y[3]-y[1])<=2.5)
def main():
    fit=[q for q in jread(RES/'funsd_manifest.json') if q['split']=='fit']
    def one(p):
        pg=readpage(p);im=img(p);ent,links=entities_pairs(pg['form']);scale=np.array([pg['w'],pg['h']]*2);qs=pg['qs'];ans=[e for e in ent.values() if e['label']=='answer' and e['text'].strip()]
        with gzip.open(path_for(p),'rb') as f:rr={r['id']:r for r in pickle.load(f)}
        pairs=[]
        for j,a in enumerate(qs):
            for b in qs[j+1:]:
                t,n=ent[a['aid']],ent[b['aid']]
                if not compatible(t,n):continue
                ds=[d for d in ans if compatible(t,d) and compatible(n,d)]
                if ds:
                    dist=np.linalg.norm((np.array(t['box'])-n['box'])/scale)
                    donor=min(ds,key=lambda d:abs(math.log(area(d['box'])/area(t['box'])))+abs(math.log(area(d['box'])/area(n['box']))))
                    pairs.append((dist,a,b,donor))
        obs=[];controls=[];used=set()
        for _,qa,qb,d in sorted(pairs,key=lambda v:v[0]):
            if qa['id'] in used or qb['id'] in used:continue
            used.update([qa['id'],qb['id']]);pair_id=qa['id']+'__'+qb['id'];views={};cache={}
            def read(view,rect):
                k=view,tuple(rect)
                if k not in cache:
                    source=im if view=='clean' else views[view]
                    words,_,_,_=scan(source.crop(tuple(rect)),7,3);cache[k]=' '.join(words)
                return cache[k]
            for dest in [qa,qb]:
                g=dest['truth'];pic=im.copy();pic.paste(im.crop(d['box']).resize((g[2]-g[0],g[3]-g[1]),Image.Resampling.LANCZOS),g[:2]);views[dest['id']]=pic
            for dest,other in [(qa,qb),(qb,qa)]:
                g=np.array(dest['truth'])/scale;gb=bbox_crop(g,im.width,im.height);nb=bbox_crop(np.array(other['truth'])/scale,im.width,im.height)
                def_edit=dest['id'];pos=int(plain(read(def_edit,gb))==plain(d['text']));neg=int(plain(read(def_edit,nb))==plain(d['text']));orig=int(plain(read('clean',gb))==plain(dest['answer']))
                bucket=str(typ(d['text']))
                controls.append(dict(page=p,pair=pair_id,edit=def_edit,bucket=bucket,s=pos,f=neg,orig=orig))
                for q,neighbor in [(qa,qb),(qb,qa)]:
                    row=rr[q['id']];boxes=row['box'];ct=intersect(boxes,np.array(q['truth'])/scale);cn=intersect(boxes,np.array(neighbor['truth'])/scale)
                    it=int(np.argmax(answer_overlap(boxes,np.array(q['truth'])/scale)));jn=int(np.argmax(answer_overlap(boxes,np.array(neighbor['truth'])/scale)))
                    for ind in sorted(set([0,it,jn])):
                        if max(ct[ind],cn[ind])/mass(boxes[ind])<.12:continue
                        rect=bbox_crop(boxes[ind],im.width,im.height);image_key=def_edit if overlap(rect,dest['truth'])>0 else 'clean'
                        marker=int(plain(read(image_key,rect))==plain(d['text']))
                        obs.append(dict(id=q['id'],page=p,pair=pair_id,idx=ind,target=int(q['id']==def_edit),copy=marker,edit=def_edit,orig=orig,readable=pos,bucket=bucket))
        return obs,controls
    pages=sorted({q['page'] for q in fit})
    with ThreadPoolExecutor(3) as ex:out=list(ex.map(one,pages))
    obs=[r for a,_ in out for r in a];controls=[r for _,c in out for r in c]
    for v in obs:
        pool=[c for c in controls if c['page']!=v['page'] and c['bucket']==v['bucket']]
        if len(pool)<5:pool=[c for c in controls if c['page']!=v['page']]
        v['sens']=(sum(c['s'] for c in pool)+1)/(len(pool)+2);v['fp']=(sum(c['f'] for c in pool)+.5)/(len(pool)+2)
    jwrite(RES/'edit_observations.json',obs);jwrite(RES/'edit_controls.json',controls);print(len(obs),len(controls),len({r['pair'] for r in controls}),flush=True)
if __name__=='__main__':main()
