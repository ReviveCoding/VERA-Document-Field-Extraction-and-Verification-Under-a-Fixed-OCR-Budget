"""Mechanical checks of identities, held-out pairing, budgets and saved outputs."""
from pathlib import Path
import pandas as pd,json,hashlib
import numpy as np
ROOT=Path(__file__).resolve().parents[1];R=ROOT/'results'
def main():
    lines=lambda p:[json.loads(l) for l in p.open()]
    a=lines(R/'doc_manifest.jsonl');df=pd.DataFrame(a);assert len(df)==1154 and df.id.is_unique;assert df.groupby('group').split.nunique().max()==1 and df.groupby('page').split.nunique().max()==1
    assert len(df[df.split=='test'])==200 and len(set(df[df.split=='test'].group))==62
    g=pd.DataFrame(lines(R/'doc_generations.jsonl'));assert len(g)==3718 and not g.duplicated(['id','arm']).any();assert set(g.groupby('arm').size().to_dict().values())=={1154,64}
    for m in ['V','VO','O']:assert set(g[g.arm==m].id)==set(df.id)
    assert g.tokens.between(0,12).all() and g.confidence.between(0,1).all()
    for m in ['copy','irrelevant','crop','blank']:assert set(g[g.arm==m].id)==set(g[g.arm=='copy'].id)
    scores=pd.read_csv(R/'doc_scored.csv');assert len(scores)==len(g);assert scores.em.isin([0,1]).all() and scores.anls.between(0,1).all()
    p=pd.read_csv(R/'doc_pairs.csv');assert ((p.both_correct+p.both_wrong+p.repair+p.harm)==p.n).all();assert np.allclose(p.delta,(p.repair-p.harm)/p.n)
    alloc=pd.read_csv(R/'doc_policy.csv');assert len(alloc)==25 and (alloc.upgrades==np.floor(alloc.n*alloc.budget)).all()
    pp=pd.read_csv(R/'doc_paid_screen.csv');assert (pp.cost<=pp.budget+1e-8).all()
    gate=pd.read_csv(R/'doc_certification.csv');assert len(gate)==2 and (gate.loc[gate.qualifies==0,'test_q_released']==0).all()
    z=pd.read_csv(R/'digit_policies.csv');assert len(z)==2625 and (z.cost<=z.budget+1e-8).all()
    c=pd.read_csv(R/'code_posttraining.csv');assert len(c)==140 and c.n.eq(128).all()
    pvt=c.pivot(index=['seed','policy'],columns='gate',values='correct');assert (pvt.one_public==pvt.copied_public).all()
    sv=pd.read_csv(R/'local_http.csv');assert (sv.mismatch==0).all() and (sv.bad_request_status==400).all()
    t=pd.read_csv(R/'transaction_simulated.csv');assert len(t)==45
    ref=pd.read_csv(R/'pilot_paired_reproduction.csv');assert len(ref)==648
    cost=pd.read_csv(R/'receipt_capacity.csv');assert len(cost)==480 and cost.compute.max()<=.5+1e-8
    timing=lines(R/'doc_image_cache_timing.jsonl');assert len(set(v['tag'] for v in timing))==469
    for r in lines(R/'code_tasks.jsonl'):
        assert sum(r['hidden'])==1 and len(r['public'])==4
    seq=pd.read_csv(R/'code_sequential_rows.csv');fresh=lines(R/'code_fresh_checks.jsonl');strict=pd.read_csv(R/'code_strict_holdout.csv')
    assert len(seq)==512 and seq.groupby('id').survivors.nunique().eq(1).all()
    assert seq.calls.between(1,3).all() and seq.executions.between(1,12).all()
    assert len(fresh)==128 and all(len(set(tuple(v) for v in x['new_inputs']))==31 and len(x['candidate_pass_counts'])==4 for x in fresh)
    assert len(strict)==140 and strict.n.eq(128).all()
    logs=(ROOT/'logs'/'pilot_rerun.txt').read_text();assert 'Ran 14 tests' in logs and '\nOK\n' in logs
    hashes={}
    for kind in ['model','doc']:
        manifests=json.loads((ROOT.parent/'vera_session'/'inputs'/kind/'source_files.json').read_text())
        for h in manifests:
            p=ROOT.parent/'vera_session'/'inputs'/h['file']
            with p.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==h['sha256']
        hashes[kind]=len(manifests)
    data=dict(passed=True,primary_questions=200,source_groups=62,doc_generations=len(g),doc_arms=dict(sorted(g.groupby('arm').size().to_dict().items())),doc_unique_encoded_views=469,old_comparison_means=len(ref),integrity_tests=14,digit_policy_cells=len(z),finance_simulation_cells=len(t),code_policy_cells=len(c),receipt_simulation_cells=len(cost),public_input_hashes=hashes)
    data.update(code_sequential_rows=len(seq),code_fresh_function_calls=sum(31*len(x['candidate_pass_counts']) for x in fresh))
    (R/'release_qa.json').write_text(json.dumps(data,indent=2));print(data)
if __name__=='__main__':main()
