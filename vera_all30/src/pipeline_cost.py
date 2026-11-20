"""Time frozen local selection from page inputs, then charge it to the measured equal-deadline replay."""
from score_arms import Table,JOINT,pre,post,prob
from assemble import crop_variants,pair_x
from learn import Ranker,Geometry,tensor,SIGN
from featurize import pack_page,path_for
from common import *
from torch.nn import functional as F
import torch,pickle,joblib

def main():
    torch.set_num_threads(1)
    t=Table();policy=jread(RES/'policy_selection.json');pre_model,post_model=joblib.load(RES/'policy_models.joblib')
    paired=joblib.load(RES/'paired_reconstructed.joblib');legacy=linker()
    with gzip.open(RES/'field_records.jsonl.gz','rt') as f:ledger=[json.loads(l) for l in f]
    by=defaultdict(dict);pages=defaultdict(list)
    for r in ledger:by[r['id']][r['arm']]=r
    for i in t.ids:pages[t.m[i]['page']].append(i)
    nets={};geo=[];rowcost={}
    for p,ids in sorted(pages.items()):
        pg=readpage(p)
        tick=time.perf_counter();inp=dict(ocr=pg['ocr'],boxes=pg['boxes']);info=proposals(inp);shared_proposals=time.perf_counter()-tick
        common_query={}
        for i in ids:
            start=time.perf_counter();inp['q']=t.m[i]['q'];xx,take=features(inp,info)
            if len(take):legacy.predict(xx).argmax()
            common_query[i]=time.perf_counter()-start
        # Measure the full implemented enriched feature pass from the actual page after the common response is available.
        start=time.perf_counter();repacked=pack_page(pg,legacy);feature_page=time.perf_counter()-start
        with gzip.open(path_for(p),'rb') as fp:rows=pickle.load(fp)
        assert [v['id'] for v in rows]==[v['id'] for v in repacked]
        del repacked
        if not nets:
            d=rows[0]['feat'].shape[1];sd=rows[0]['seq'].shape[2]
            for k in [6,7,8,9,10,16,17,18]:
                net=Ranker(d,sd,{17:'lstm',18:'pht'}.get(k,'static')).eval()
                net.load_state_dict(torch.load(RES/('rank_'+str(k)+'.pt'),weights_only=True));nets[k]=net
            geo=[Geometry(n).eval() for n in [d,d,d+4]]
            for m,weights in zip(geo,torch.load(RES/'geometry.pt',weights_only=True)):m.load_state_dict(weights)
        for r in rows:
            i=r['id'];menu=t.menus[i]
            start=time.perf_counter();opts=crop_variants(menu['01'],pg);sel=int(np.argmax(paired.predict([pair_x(r,a,pg) for a in opts])));pc=time.perf_counter()-start
            assert sel==menu['03R']['variant']
            local={'03R':pc}
            with torch.inference_mode():
                for k in [6,7,8,9,10,16,17,18,19,20]:
                    start=time.perf_counter();x=tensor(r['feat']);seq=tensor(r['seq'])
                    if k==19:seq=seq[:,[3,0,6,1,5,2,7,4]]
                    if k==20:seq=seq.repeat_interleave(2,dim=1)
                    v=nets.get(k,nets[18])(x,seq)[0];idx=int(v.argmax());local[f'{k:02}']=time.perf_counter()-start
                    assert idx==menu[f'{k:02}']['index']
                local['14']=local['10']
                for k in (11,12,13,15):
                    j=0 if k!=15 else menu['14']['index'];start=time.perf_counter();x=tensor(r['feat'][j:j+1])
                    if k==11:o=geo[0](x)
                    else:
                        e=F.softplus(geo[1](x));o=SIGN*e if k==12 else SIGN*e+torch.tanh(geo[2](torch.cat([x,e],1)))*2
                    norm=np.tile(np.maximum(r['box'][j,2:]-r['box'][j,:2],[.06,.025]),2);_ = r['box'][j]+np.clip(o[0].numpy(),-3,3)*norm
                    local[str(k)]=time.perf_counter()-start+(local['10'] if k==15 else 0.)
            for k,opts,margin in [('25',JOINT[:4],policy['reader_margin']),('29',JOINT,policy['joint_margin'])]:
                start=time.perf_counter();scores=prob(pre_model,[pre(t,i,s) for s in opts]);picked=opts[int(np.argmax([v+(margin if s==('02','psm7') else 0) for v,s in zip(scores,opts)]))]
                assert picked==(by[i][k]['loc'],by[i][k]['reader'])
                if k=='29':_ = prob(post_model,[post(t,i,picked)])[0]>=policy['joint_threshold']
                local[k]=time.perf_counter()-start+(local['15'] if k=='29' else 0.)
            start=time.perf_counter();_ = prob(post_model,[post(t,i,('02','psm7'))])[0]>=policy['post_threshold'];local['28']=time.perf_counter()-start
            for k,rec in by[i].items():
                policy_id=policy['transfer_policy'] if k=='30' else k
                enriched=policy_id in {str(j).zfill(2) for j in range(6,21)} or policy_id=='29' or policy_id=='03R'
                rowcost[i,k]=dict(id=i,arm=k,page=p,shared_page_hgb_proposals_seconds=shared_proposals,shared_question_hgb_seconds=common_query[i],additional_page_feature_seconds=feature_page if enriched else 0.,local_policy_seconds=local.get(policy_id,0.),model_relation_seconds=rec['shared_geo_seconds'],region_seconds=rec['reader_seconds'])
    with gzip.open(RES/'processing_costs.csv.gz','wt',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(next(iter(rowcost.values()))));w.writeheader();w.writerows(rowcost.values())
    out=[]
    for sp in ['original','additional','FUNSD522','external']:
        eligible={i for i in t.ids if t.m[i]['split']==sp or sp=='FUNSD522' and t.m[i]['split'] in ('original','additional')}
        for k in sorted({k for i in eligible for k in by[i]}):
            for limit in (.10,.25,.50,1.,2.):
                hits=done=0;spent=0.
                for p,ids in pages.items():
                    active=sorted(eligible.intersection(ids),key=lambda i:stable('VERA-deadline/'+i))
                    if not active:continue
                    val=rowcost[active[0],k];budget=limit*len(active)
                    used=min(budget,val['additional_page_feature_seconds']+val['model_relation_seconds'])
                    for i in active:
                        cost=rowcost[i,k];sec=cost['local_policy_seconds']+cost['region_seconds']
                        if used+sec<=budget:
                            used+=sec;hits+=by[i][k]['em'];done+=1
                        else:
                            used=budget;hits+=int(plain(by[i]['02']['first_text'])==plain(t.m[i]['answer']))
                    spent+=used
                out.append(dict(arm=k,split=sp,seconds_per_field=limit,n=len(eligible),exact=hits,completed=done,charged_seconds=spent))
    with (RES/'time_budget_with_processing.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(out[0]));w.writeheader();w.writerows(out)
    print('timed policy and feature costs',len(rowcost))
if __name__=='__main__':main()
