"""Fast reproducibility/integrity tests, not a full scientific peer review."""
import unittest,itertools,json,copy,warnings
import numpy as np,torch
from torch import nn
from common import *
from synthetic_suite import evidence,box_metrics
from digits_suite import split_ids,allocate,MLP,risk_features
from queue_and_sampler_audit import fifo_queue
class Integrity(unittest.TestCase):
    def test_split_disjoint_complete(self):
        for s in SEEDS:
            sets=[set(x) for x in split_ids(s)];self.assertEqual(len(set.union(*sets)),1797)
            for i,j in itertools.combinations(range(4),2):self.assertFalse(sets[i]&sets[j])
    def test_duplicate_only_invariance(self):
        for s in SEEDS:
            ya,pa,xa=evidence(100,s,1);yb,pb,xb=evidence(100,s,25);np.testing.assert_array_equal(xa,xb);np.testing.assert_array_equal(pa['deduplicated_log_odds'],pb['deduplicated_log_odds'])
    def test_union_loss_identity(self):
        for y,z in itertools.product([0,1],repeat=2):self.assertEqual(max(y,z),z+int(y==1 and z==0))
    def test_empty_selection_not_zero_risk(self):
        c,_=certify(np.ones(50),np.ones(50));self.assertIsNone(c);self.assertEqual(cp_upper(0,0,.05),1)
    def test_binomial_upper_monotone(self):
        us=[cp_upper(k,100,.05) for k in range(101)];self.assertTrue(np.all(np.diff(us)>=-1e-12));self.assertAlmostEqual(us[0],1-.05**.01)
    def test_milp_matches_exhaustive_small(self):
        r=np.random.default_rng(123)
        for _ in range(5):
            risk=r.random((4,3));a,_=allocate(risk,r.random(4),'risk_milp');cost=np.array([1,3,5]);brute=min(sum(risk[i,j] for i,j in enumerate(aa)) for aa in itertools.product(range(3),repeat=4) if sum(cost[list(aa)])<=8)
            self.assertAlmostEqual(sum(risk[i,j] for i,j in enumerate(a)),brute,places=8)
    def test_greedy_budget(self):
        r=np.random.default_rng(5)
        for n in [1,7,32]:
            a,_=allocate(r.random((n,3)),r.random(n),'risk_greedy');self.assertLessEqual(np.sum(np.array([1,3,5])[a]),2*n)
    def test_equal_box_metrics(self):
        g=np.array([[.1,.2,.4,.5]]);m=box_metrics(g,g.copy());self.assertAlmostEqual(m['iou'],1);self.assertEqual(m['complete_box_coverage'],1)
    def test_risk_features_no_expensive_prediction(self):
        # Function takes only raw image and cheap classifier distribution.
        p=np.ones((4,10))/10;f=risk_features(np.ones((4,64),np.float32),p);self.assertEqual(f.shape,(4,16))
    def test_actual_int8_linear_dtype(self):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore');m=torch.ao.quantization.quantize_dynamic(MLP([64,32,10]).eval(),{nn.Linear},dtype=torch.qint8)
        self.assertEqual(m.net[0].weight().dtype,torch.qint8);self.assertEqual(tuple(m(torch.zeros(2,64)).shape),(2,10))
    def test_queue_hand_computable(self):
        np.testing.assert_allclose(fifo_queue(np.array([0.,0.,0.,0.]),np.ones(4),2),[1,1,2,2])
    def test_all_expected_results_finite(self):
        for f in (ROOT/'results').glob('*.json'):
            obj=json.loads(f.read_text())
            def walk(v):
                if isinstance(v,dict):
                    for z in v.values():walk(z)
                elif isinstance(v,list):
                    for z in v:walk(z)
                elif isinstance(v,float):self.assertTrue(np.isfinite(v),str(f))
            walk(obj)
    def test_revision_v2_five_fresh_runs(self):
        x=json.loads((ROOT/'results'/'E2v2_selection.json').read_text());self.assertEqual({z['seed'] for z in x},set(SEEDS))
    def test_all_abstentions_retained(self):
        x=json.loads((ROOT/'results'/'E4v2_raw.json').read_text());z=[r for r in x if r['method']=='two_bound_sum'];self.assertTrue(all(r['coverage']==0 and r['true_error'] is None for r in z))
if __name__=='__main__':unittest.main(verbosity=2)
