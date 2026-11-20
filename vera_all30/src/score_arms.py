from common import *
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
import sqlite3,joblib,statistics
from functools import lru_cache

READERS=['psm7','psm6','ctc','trocr']
JOINT=[('02',s) for s in READERS]+[('15',s) for s in READERS[:3]]
def em(s,q):return int(plain(s)==plain(q['answer']))
@lru_cache(maxsize=50000)
def pairscore(a,b):return scores(a,[b])
def iou(a,b):return overlap(a,b)/(area(a)+area(b)-overlap(a,b))
class Table:
    def __init__(self,with_geo=True):
        man=jread(RES/'funsd_manifest.json')+jread(RES/'external_manifest.json')
        self.m={q['id']:q for q in man if q['split']!='fit'}
        self.ids=sorted(self.m)
        self.groups={s:[i for i in self.ids if self.m[i]['split']==s] for s in ('gate','select','original','additional','external')}
        self.menus={i:{} for i in self.ids}
        for n in (['base','pair','geo'] if with_geo else ['base','pair']):
            for i,v in jread(CACHE/('menu_'+n+'.json.gz')).items():self.menus[i].update(v)
        cn=sqlite3.connect(CACHE/'reads.sqlite')
        self.db={(p,r,mode):(raw,float(conf),float(sec)) for p,r,mode,raw,conf,sec in cn.execute('select * from reads')}
        self.batches=list(cn.execute("select * from batches"));cn.close()
        old={a['page']:a['seconds'] for a in map(json.loads,(LEG/'results/external_ocr_timing.jsonl').read_text().splitlines())}
        self.pages={}
        for p in sorted({q['page'] for q in self.m.values()}):
            pg=readpage(p);j=jread(CACHE/'geo'/(p+'.json.gz')) if with_geo else {'seconds':0.}
            secs=pg['scan_seconds'] if pg['scan_seconds'] is not None else old[p]
            self.pages[p]=(pg['w'],pg['h'],float(secs),j['seconds'])
        self.samples={}
        for i in self.ids:
            for k,a in self.menus[i].items():
                for m in READERS:
                    key=(self.m[i]['page'],','.join(map(str,a['rect'])),m)
                    if key in self.db:self.samples[i,k,m]=self.db[key]
    def raw(self,i,source):return self.samples[i,*source]
    def read(self,i,source,decision):
        raw,conf,sec=self.raw(i,source);a=self.menus[i][source[0]]
        return guard(raw,conf,a['base']) if decision is None else raw if decision else a['base']
def pre(t, i, source):
    location, _ = source
    choice = t.menus[i][location]
    width, height = t.pages[t.m[i]['page']][:2]
    left, top, right, bottom = choice['rect']
    text = choice['base']
    action = JOINT.index(source)
    # Seven shared features, an action indicator, then four interactions per action.
    features = np.zeros(7 + 5 * len(JOINT))
    features[:7] = (min(1, len(text) / 50),
                    sum(c.isdigit() for c in text) / max(1, len(text)),
                    (right - left) / width, (bottom - top) / height,
                    min(1, max(0, choice['score'])), float(bool(text)),
                    min(1, len(t.m[i]['q']) / 70))
    features[7 + action] = 1
    start = 7 + len(JOINT) + 4 * action
    features[start:start + 4] = features[:4]
    return features


def post(t, i, source):
    raw, confidence, _ = t.raw(i, source)
    base = t.menus[i][source[0]]['base']
    shared = pre(t, i, source)
    start = len(shared)
    features = np.zeros(start + 5 + len(READERS))
    features[:start] = shared
    features[start:start + 5] = (confidence / 100, float(bool(raw)), min(1, len(raw) / 50),
                                 min(1, abs(len(raw) - len(base)) / 30),
                                 float(plain(raw) == plain(base)))
    features[start + 5 + READERS.index(source[1])] = confidence / 100
    return features


def fit(xs,ys):
    if len(set(ys))<2:return float((sum(ys)+1)/(len(ys)+2))
    return make_pipeline(StandardScaler(),LogisticRegression(C=.05,max_iter=400,random_state=31)).fit(np.array(xs),ys)
def prob(model,x):
    return np.full(len(x),model) if isinstance(model,float) else model.predict_proba(x)[:,1]
def main():
    from geo_audit import main as verify_geo
    full='--available' not in sys.argv
    if full:verify_geo()
    t=Table(with_geo=full);gate=t.groups['gate'];select=t.groups['select']
    def select_best(options,objective):
        return max(options,key=objective)
    choices=['040','041']
    geok=select_best(choices,lambda k:sum(em(t.read(i,(k,'psm7'),None),t.m[i]) for i in select)) if full else None
    fit_pre=fit([pre(t,i,s) for i in gate for s in JOINT],[em(t.raw(i,s)[0],t.m[i]) for i in gate for s in JOINT])
    postx=[];posty=[]
    for i in gate:
        for s in JOINT:
            a=t.menus[i][s[0]];raw=t.raw(i,s)[0]
            new,old=em(raw,t.m[i]),em(a['base'],t.m[i])
            if new!=old:postx.append(post(t,i,s));posty.append(new)
    fit_post=fit(postx,posty)
    flat=[(i,s) for i in t.ids for s in JOINT]
    score_pre=dict(zip(flat,prob(fit_pre,[pre(t,i,s) for i,s in flat])))
    score_post=dict(zip(flat,prob(fit_post,[post(t,i,s) for i,s in flat])))
    def choose(i,options,margin):
        return max(options,key=lambda s:score_pre[i,s]+(margin if s==('02','psm7') else 0))
    # Grids and tie preference are fixed independently of evaluation splits.
    margins=[.10,.05,.025,0.];thrs=[.65,.75,.55,.50,.35,.25]
    base=('02','psm7')
    reader_opts=JOINT[:4]
    reader_margin=select_best(margins,lambda m:sum(em(t.read(i,choose(i,reader_opts,m),True),t.m[i]) for i in select))
    post_thr=select_best(thrs,lambda a:sum(em(t.read(i,base,score_post[i,base]>=a),t.m[i]) for i in select))
    joint_margin,joint_thr=select_best([(a,b) for a in margins for b in thrs],lambda ab:sum(em(t.read(i,(s:=choose(i,JOINT,ab[0])),score_post[i,s]>=ab[1]),t.m[i]) for i in select))
    def map_policy(i):
        p={k:((k,'psm7'),None) for k in list(t.menus[i]) if k not in choices}
        if full:p['04']=((geok,'psm7'),None)
        for j,reader in enumerate(READERS,21):p[str(j)]=(('02',reader),True)
        p['25']=(choose(i,reader_opts,reader_margin),True)
        p['26']=(base,True);p['27']=(base,None);p['28']=(base,score_post[i,base]>=post_thr)
        src=choose(i,JOINT,joint_margin);p['29']=(src,score_post[i,src]>=joint_thr)
        return p
    policies={i:map_policy(i) for i in t.ids}
    # External transfer policy chosen solely on the 58 selection fields, with fixed right first on ties.
    deploy=['02','01','03R','04','06','07','08','09','10','11','12','13','14','15','16','17','18','25','27','28','29']
    winner=select_best(deploy,lambda k:sum(em(t.read(i,*policies[i][k]),t.m[i]) for i in select)) if full else None
    if full:
        locked=jread(RES/'transfer_lock.json')
        assert locked['geo_variant']==geok and locked['transfer_policy']==winner
    cfg=dict(geo_variant=geok,reader_margin=reader_margin,post_threshold=post_thr,joint_margin=joint_margin,joint_threshold=joint_thr,transfer_policy=winner,selection_candidates=deploy,gate_discordant_training_rows=len(posty),gate_rows=len(gate),select_rows=len(select),joint_action_list=JOINT)
    jwrite(RES/('policy_selection.json' if full else 'policy_before_geo.json'),cfg)
    if full:joblib.dump((fit_pre,fit_post),RES/'policy_models.joblib')
    records=[];by_page={p:sum(q['page']==p for q in t.m.values()) for p in t.pages}
    for i in t.ids:
        q=t.m[i];p=q['page'];w,h,t0,geo=t.pages[p];pl=policies[i]
        if full and q['split']=='external':pl['30']=pl[winner]
        ref=t.read(i,*pl['02']);ref_em=em(ref,q)
        for arm,(src,decision) in sorted(pl.items()):
            k,m=src;a=t.menus[i][k];prediction=t.read(i,src,decision);raw,conf,sec=t.raw(i,src);exact,anls=pairscore(prediction,q['answer'])
            box=a['rect'];truthopts=q.get('truth_options',[q['truth']]);b=a['box'];locbox=[b[0]*w,b[1]*h,b[2]*w,b[3]*h];reread_ok=decision if decision is not None else bool(raw) and conf>=75
            out=dict(id=i,page=p,split=q['split'],arm=arm,loc=k,reader=m,question=q['q'],truth=q['answer'],truth_boxes_px=truthopts,field_box_px=locbox,read_box_px=box,first_text=a['base'],raw=raw,prediction=prediction,confidence=conf,accepted=bool(reread_ok),em=exact,anls=anls,field_iou=max(iou(locbox,b) for b in truthopts),read_iou=max(iou(box,b) for b in truthopts),fixed_right_em=ref_em,fix_vs02=int(exact>ref_em),loss_vs02=int(exact<ref_em),logical_page_calls_per_document=1,logical_region_calls=1,reader_seconds=sec,shared_page_ocr_seconds=t0,shared_geo_seconds=geo if k in choices else 0.,region_cost_basis='batch_time_per_item' if m in ('ctc','trocr') else 'per_crop_wall',corpus=q.get('corpus','FUNSD'),template=q.get('template',''),field=q.get('field',''))
            records.append(out)
    path=RES/('field_records.jsonl.gz' if full else 'field_records_before_geo.jsonl.gz')
    with gzip.open(path,'wt',encoding='utf8') as f:
        for row in records:f.write(json.dumps(row,ensure_ascii=False)+'\n')
    print('scored',len(records),cfg,flush=True)
if __name__=='__main__':main()
