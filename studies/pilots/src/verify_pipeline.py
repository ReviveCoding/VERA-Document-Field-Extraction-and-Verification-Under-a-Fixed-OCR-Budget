"""Runnable end-to-end MICRO pipeline, not a VLM/production service.
raw 8x8 image -> cheap model -> observable features -> risk estimate -> frozen
calibration threshold -> structured answer or review -> provenance trace.
A serving request never sees its label. Labels are joined only for offline scoring.
"""
import os
os.environ.setdefault('OMP_NUM_THREADS','2');os.environ.setdefault('OPENBLAS_NUM_THREADS','2')
import argparse,hashlib,json
import numpy as np,torch
from sklearn.datasets import load_digits
from sklearn.ensemble import ExtraTreesRegressor
from digits_suite import MLP,split_ids,corrupt,prob,risk_features
from common import ROOT,save

def execute(seed:int=11,limit:int=20):
    if limit<1:raise ValueError('limit must be positive')
    bundle=torch.load(ROOT/'models'/f'digits_{seed}.pt',weights_only=True);student=MLP([64,32,10]);student.load_state_dict(bundle['student']);student.eval()
    table=np.load(ROOT/'results'/f'E5_action_table_{seed}.npz');risk=ExtraTreesRegressor(n_estimators=96,min_samples_leaf=15,max_depth=8,n_jobs=2,random_state=seed).fit(table['features'],table['losses'])
    certificate=json.loads((ROOT/'results'/f'E5_certificate_{seed}.json').read_text())['certificate'];_,_,_,test=split_ids(seed)
    images=load_digits().data.astype(np.float32)/16;noisy=corrupt(images[test],seed+1000,.2);out=[]
    for image_id,x in zip(test[:limit],noisy[:limit]):
        pp=prob(student,x[None]);feat=risk_features(x[None],pp);r=float(risk.predict(feat)[0,0]);accept=bool(certificate and r<=certificate['threshold'])
        out.append({'image_id':int(image_id),'input_sha256':hashlib.sha256(x.tobytes()).hexdigest(),'predicted_digit':int(pp.argmax(1)[0]),'model_confidence':float(pp.max()),'estimated_error':r,'decision':'release' if accept else 'review','generated_structured_claim':f'This image depicts digit {int(pp.argmax(1)[0])}.' if accept else None,'certificate_scope':'fixed cheap classifier; IID calibrated image/noise process only','source':'real optical digits; algorithmic Gaussian noise','native_language_model':False})
    save(f'E5_pipeline_trace_{seed}.json',{'seed':seed,'labels_passed_to_serving':False,'items':out,'calibration':certificate});return out
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int,default=11);p.add_argument('--limit',type=int,default=20);a=p.parse_args();r=execute(a.seed,a.limit);print(f'Wrote {len(r)} trace records; no images automatically displayed.')
