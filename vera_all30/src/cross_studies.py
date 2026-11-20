"""Join previously published binary outcomes to the matching source question without pooling incompatible protocols."""
import csv,gzip,json,zipfile,collections
from pathlib import Path
h=Path(__file__).resolve().parents[1];r=h/'results';external_archive=h.parent/'outputs/vera_resumed/VERA_Executed_Field_Experiments_2026-11-20.zip'
def norm(t):return ' '.join(t.lower().split())
def main():
    with zipfile.ZipFile(external_archive) as z:
        old=[json.loads(l) for l in z.open('field_results.jsonl')]
    original={(x['id'],x['arm']):x for x in (json.loads(s) for s in gzip.open(r/'locator_fields_in_progress.jsonl.gz','rt')) if x['split'] in ('original','additional')}
    out=[]
    for o in old:
        if o['part']!='test':continue
        i=str(o['doc'])+'-q'+str(o['q']);x=original[i,'02']
        assert norm(x['truth'])==norm(o['reference'])
        rec=dict(id=i,page=x['page'],split=x['split'],truth=x['truth'],prior_reference=o['reference'],prior_natural_em=o['interventions']['natural'],prior_target_em=o['interventions']['target'],prior_paired_em=o['interventions']['paired'],prior_readable_em=o['interventions']['readable'],prior_noise_em=o['interventions']['bayes'],prior_plain_lstm_em=o['rerank']['lstm'],prior_pht_em=o['rerank']['pht'],prior_permuted_em=o['rerank']['perm'],prior_duplicate_em=o['rerank']['dup'],prior_given_direct_iou=o['controlled']['hist_direct'][1],prior_given_abc_iou=o['controlled']['hist_abc'][1],prior_auto_direct_iou=o['scan']['auto_hist_direct'][0],prior_auto_abc_iou=o['scan']['auto_hist_abc'][0])
        for k in ['02','06','07','08','09','10','11','13','14','15','17','18','19','20']:
            z=original[i,k];rec['original_'+k+'_em']=z['exact'];rec['original_'+k+'_answer']=z['prediction']
        out.append(rec)
    assert len(out)==len({a['id'] for a in out})==522
    with gzip.open(r/'same_522_cross_study.csv.gz','wt',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(out[0]));w.writeheader();w.writerows(out)
    print({k:sum(z[k] for z in out) for k in ['prior_natural_em','prior_plain_lstm_em','prior_pht_em','original_06_em','original_17_em','original_18_em']})
if __name__=='__main__':main()
