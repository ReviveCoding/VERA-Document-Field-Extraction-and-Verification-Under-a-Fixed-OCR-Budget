from pathlib import Path
from zipfile import ZipFile
import json,csv,numbers
ROOT=Path(__file__).resolve().parents[1]
def main():
    summaries=['E1_evidence','E2_boxes','E2v2','E3_progress','E4_judge','E4v2','E5_models','E5_routing','E5_policies','E5_latency','E5_certification','E6_denoising','E6_sampling','E6_sampler_audit','E7_queue','E8_audited_residual']
    rows=[]
    with ZipFile(ROOT.parent/'upload'/'VERA_Research_Design_and_Executed_Pilots.zip') as z:
        for suite in summaries:
            name=suite+'_summary.json';old=json.loads(z.read('results/'+name));new=json.loads((ROOT/'pilot_rerun'/'results'/name).read_text())
            assert len(old)==len(new)
            for a,b in zip(old,new):
                ident={k:v for k,v in a.items() if not k.endswith(('_sd','_mean'))}
                assert all(ident[k]==b[k] for k in ident)
                for k in a:
                    if k.endswith('_mean') and isinstance(a[k],numbers.Real) and isinstance(b[k],numbers.Real):rows.append(dict(suite=suite,condition=json.dumps(ident,sort_keys=True),metric=k,original=a[k],reproduced=b[k],difference=b[k]-a[k]))
    with (ROOT/'results'/'pilot_paired_reproduction.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    print('original-reproduction mean contrasts',len(rows))
if __name__=='__main__':main()
