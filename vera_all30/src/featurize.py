from common import *
import pickle
from concurrent.futures import ThreadPoolExecutor
from scipy import ndimage
def arr(x):return np.asarray(x,dtype=np.float32)
def intersect(B,C):return np.maximum(0,np.minimum(B[...,2:],C[...,2:])-np.maximum(B[...,:2],C[...,:2])).prod(-1)
def mass(B):return np.maximum(.000001,B[...,2:]-B[...,:2]).prod(-1)
def clipbox(B):
    B=np.clip(B,0,1);low=np.minimum(B[...,:2],.998);hi=np.maximum(B[...,2:],low+.002);return np.concatenate((low,hi),axis=-1)
def raw_boxes(ink):
    mask=ndimage.binary_closing(ink>.46,structure=np.ones((2,6)));objects=ndimage.find_objects(ndimage.label(mask)[0]);bs=[]
    for r in objects:
        if r is None:continue
        y,x=r;w=x.stop-x.start;h=y.stop-y.start
        if w>=5 and 2<=h<=42 and w>=.55*h and w*h>=18:bs.append([x.start/320,y.start/384,x.stop/320,y.stop/384])
    return arr(bs).reshape(-1,4)
def pack_page(pg,m):
    im=img(pg['page']);rr=dict(ocr=pg['ocr'],boxes=pg['boxes']);info=proposals(rr);ws,B,_,_,wordboxes=info
    ink=1-np.asarray(im.resize((320,384),Image.Resampling.BILINEAR),dtype=np.float32)/255;raw=raw_boxes(ink);group=[]
    def density(boxes):
        c=(boxes[...,:2]+boxes[...,2:])/2
        return ink[np.clip((c[...,1]*384).astype(int),0,383),np.clip((c[...,0]*320).astype(int),0,319)]
    def one(q):
        rr['q']=q['q'];old,take=features(rr,info)
        if len(take):
            legacy=m.predict(old);order=np.argsort(-legacy,kind='stable');ids=take[order];loc=arr(B[ids]);texts=[ws[j] for j in ids];prior=legacy[order].tolist()
            anchor=np.array(anchors(rr,info)[0][1]);base=texts[0]
        else:
            loc=arr([[.01,.01,.06,.04]]);texts=[''];prior=[-1.];anchor=np.array([0,0,.02,.02]);base=''
        old_n=len(loc);ac=(anchor[:2]+anchor[2:])/2
        def geom(boxes):
            c=(boxes[:,:2]+boxes[:,2:])/2;d=c-ac
            return np.minimum(np.abs(d[:,1])/.022+np.abs(d[:,0])/.22+2*(d[:,0]<0),np.abs(d[:,0])/.10+np.abs(d[:,1])/.075+2*(d[:,1]<0))
        loclist=list(loc);known={tuple(np.round(b,3)) for b in loc};extra=list(raw[np.argsort(geom(raw),kind='stable')[:26]]) if len(raw) else []
        if len(B):
            rem=[j for j in np.argsort(geom(B),kind='stable') if j not in set(take)]
            extras=[(B[j],ws[j],0) for j in rem[:15]]
        else:extras=[]
        for b,t,src in [(b,None,1) for b in extra]+extras:
            h=tuple(np.round(b,3))
            if h in known:continue
            known.add(h);loclist.append(b)
            if t is None and len(wordboxes):
                ov=intersect(wordboxes,np.array(b))/mass(wordboxes);t=' '.join(rr['ocr'][j] for j in np.flatnonzero(ov>=.5))
            texts.append(t or '');prior.append(-.05 if src else .04)
        bx=clipbox(arr(loclist));num=len(bx);c=(bx[:,:2]+bx[:,2:])/2;wh=bx[:,2:]-bx[:,:2];d=c-ac
        qt=qtype(q['q']);qw=set(tokens(q['q'].split('"')[1]));sets=[set(tokens(t)) for t in texts]
        chars=arr(list(map(len,texts)));digit=arr([sum(a.isdigit() for a in t)/max(1,len(t)) for t in texts])
        source=arr([0]*old_n+[1]*(num-old_n));prior=arr(prior)
        static=arr(np.column_stack([prior,source,bx,wh,d,geom(bx)/20,density(bx),np.minimum(chars/50,3),digit,[len(z&qw)/max(1,len(qw)) for z in sets],[float(t.rstrip().endswith(':')) for t in texts],np.tile(ac,(num,1)),np.tile(np.eye(6)[min(qt,5)],(num,1))]))
        steps=np.linspace(0,1,8)[None,:,None];pos=ac[None,None,:]+steps*d[:,None,:]
        size=np.broadcast_to(np.clip(wh[:,None,:]*[.6,.75],[.012,.008],[.12,.03]),pos.shape)
        windows=clipbox(np.concatenate([pos-size*.5,pos+size*.5],axis=-1));di=density(windows)
        token_density=np.zeros((num,8),dtype=float)
        if len(wordboxes):
            ctr=(wordboxes[:,:2]+wordboxes[:,2:])/2
            token_density=np.sum(((ctr[None,None,:,:]>=windows[:,:,None,:2])&(ctr[None,None,:,:]<=windows[:,:,None,2:])).all(-1),axis=-1).clip(0,8)/8
        seq=arr(np.concatenate([pos,np.broadcast_to(steps,(num,8,1)),size,di[:,:,None],token_density[:,:,None],np.broadcast_to(d[:,None,:],(num,8,2))],-1))
        return dict(id=q['id'],page=q['page'],split=q['split'],q=q['q'],box=bx,old_n=old_n,anchor=arr(anchor),text=texts,base=base,feat=static,seq=seq,windows=arr(windows))
    return [one(q) for q in pg['qs']]
def path_for(page):return CACHE/'features'/(page+'.pkl.gz')
def allrows(man):
    out=[]
    for p in sorted({q['page'] for q in man}):
        with gzip.open(path_for(p),'rb') as f:out+=pickle.load(f)
    return out
def main():
    m=linker();mans=jread(RES/'funsd_manifest.json')+(jread(RES/'external_manifest.json') if (RES/'external_manifest.json').exists() else [])
    def one(page):
        dest=path_for(page)
        if dest.exists():return
        rows=pack_page(readpage(page),m)
        with gzip.open(str(dest)+'.part','wb',compresslevel=2) as f:pickle.dump(rows,f)
        Path(str(dest)+'.part').replace(dest)
    with ThreadPoolExecutor(3) as ex:list(ex.map(one,sorted({q['page'] for q in mans})))
    print('features',len(mans),flush=True)
if __name__=='__main__':main()
