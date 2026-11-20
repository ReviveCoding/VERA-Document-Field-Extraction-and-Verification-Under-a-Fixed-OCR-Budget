"""Use prespecified near-page hashes as a sensitivity check for shared form layout."""
import hashlib,io,json
import zipfile
from PIL import Image
import pandas as pd
from external import fingerprint
from measure import *
def main():
    rows=readj(RES/'dataset_keys.jsonl');by={}
    for z in rows:by[z['page']]=z
    b={}
    for p,z in by.items():
        folder=HERE/'external/data' if z['split']=='external' else BASE/'data'
        b[p]=fingerprint(Image.open(folder/'images'/(p+'.img')))
    def mind(p,other):return min([(b[p]^b[t]).bit_count() for t in other if t!=p]+[64])
    train=[p for p,z in by.items() if z['split'] in ['fit','dev']];handle={p:p for p in b}
    def find(p):
        while handle[p]!=p:handle[p]=handle[handle[p]];p=handle[p]
        return p
    pairs=[];pages=list(b)
    for j,p in enumerate(pages):
        for t in pages[:j]:
            k=(b[p]^b[t]).bit_count()
            if k<=4:
                pairs.append(dict(a=p,b=t,split_a=by[p]['split'],split_b=by[t]['split'],distance=k))
                if by[p]['split']==by[t]['split']=='external':handle[find(p)]=find(t)
    index={p:dict(page=p,split=by[p]['split'],source=by[p]['group'],near_fit_dev=mind(p,train),within_external_cluster=find(p)) for p in b}
    saveframe('source_hash_pages.csv',list(index.values()));saveframe('source_hash_neighbors.csv',pairs)
    q={r['id']:r for r in rows};d=pd.read_csv(RES/'deployment_cases.csv');output=[]
    for sp in ['cal','test','external']:
        a=d[(d['split']==sp)&(d.method=='chosen_half')].set_index('id');base=d[(d['split']==sp)&(d.method=='incumbent_half')].set_index('id');aa=base.reindex(a.index)
        defs={'original':(np.ones(len(a),bool),list(a.group)), 'distance_above_4':(np.array([index[q[i]['page']]['near_fit_dev']>4 for i in a.index]),list(a.group))}
        if sp=='external':defs['cluster_near_forms']=(np.ones(len(a),bool),[find(q[i]['page']) for i in a.index])
        for label,(mask,grp) in defs.items():
            groups=np.array(grp)[mask];v=a[mask];vv=aa[mask];output.append(dict(split=sp,sensitivity=label,n=len(v),groups=len(set(groups)),base=vv.em.sum(),target=v.em.sum(),**differences(v.em,vv.em,groups)))
    saveframe('source_sensitivity.csv',output)
    z=zipfile.ZipFile(HERE/'base/funsd.zip');h={}
    for part in ['training_data','testing_data']:
        hs=set()
        for n in z.namelist():
            if n.startswith('dataset/'+part+'/images/') and n.endswith('.png'):
                im=Image.open(io.BytesIO(z.read(n))).convert('RGB');hv=hashlib.sha256(str(im.size).encode());hv.update(im.tobytes());hs.add(hv.hexdigest())
        h[part]=hs
    (RES/'funsd_train_test_pixels.json').write_text(json.dumps(dict(train=len(h['training_data']),test=len(h['testing_data']),overlap=len(h['training_data']&h['testing_data']))))
if __name__=='__main__':main()
