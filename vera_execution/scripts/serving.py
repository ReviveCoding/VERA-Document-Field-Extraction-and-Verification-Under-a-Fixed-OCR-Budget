"""Fresh local end-to-end JSON classification, request validation and concurrency. No external service."""
import os,sys,json,time,resource,threading,urllib.request,statistics,hashlib
from concurrent.futures import ThreadPoolExecutor
from http.server import ThreadingHTTPServer,BaseHTTPRequestHandler
from pathlib import Path
import numpy as np
import torch
from sklearn.datasets import load_digits
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'pilot_rerun'/'src'))
from digits_suite import MLP,split_ids,corrupt,prob,SEEDS
import csv
def main():
    torch.set_num_threads(1);seed=11;x=(load_digits().data/16).astype('float32');y=load_digits().target;_,_,_,idx=split_ids(seed);xs=corrupt(x[idx],seed+1000,.2);root=ROOT/'pilot_rerun'
    begin=time.perf_counter();m=MLP([64,32,10]);m.load_state_dict(torch.load(root/'models'/f'digits_{seed}.pt',weights_only=True)['student']);m.eval();loadms=1000*(time.perf_counter()-begin)
    lock=threading.Semaphore(2)
    class Handler(BaseHTTPRequestHandler):
        def log_message(self,*a):pass
        def do_POST(self):
            try:
                if self.path!='/classify':raise ValueError()
                msg=json.loads(self.rfile.read(int(self.headers.get('Content-Length','0'))));arr=np.asarray(msg['pixels'],np.float32)
                if arr.shape!=(64,) or not np.isfinite(arr).all() or np.min(arr)<0 or np.max(arr)>1:raise ValueError()
                with lock,torch.inference_mode():
                    dist=m(torch.tensor(arr)[None]).softmax(-1)[0];answer=dict(label=int(dist.argmax()),confidence=float(dist.max()),version='digits-kd-11')
                code=200
            except (KeyError,TypeError,ValueError):answer={'error':'invalid pixels'};code=400
            data=json.dumps(answer).encode();self.send_response(code);self.send_header('Content-Type','application/json');self.send_header('Content-Length',str(len(data)));self.end_headers();self.wfile.write(data)
    http=ThreadingHTTPServer(('127.0.0.1',0),Handler);thread=threading.Thread(target=http.serve_forever,daemon=True);thread.start();url='http://127.0.0.1:%s/classify'%http.server_address[1]; exp=prob(m,xs).argmax(1)
    def call(i,arm='clean'):
        payload=json.dumps({'pixels':xs[i].tolist() if arm=='clean' else [0,1]}).encode();t=time.perf_counter()
        try:
            with urllib.request.urlopen(urllib.request.Request(url,data=payload,headers={'Content-Type':'application/json'}),timeout=30) as v:
                a=json.load(v);c=v.status
        except urllib.error.HTTPError as e:c=e.code;a={}
        return dict(i=i,ms=1000*(time.perf_counter()-t),status=c,pred=a.get('label',-1))
    try:
        cold=call(0);rows=[];allrows=[];bad=call(0,'bad');assert bad['status']==400
        for threads in [1,2,4]:
            st=time.perf_counter()
            with ThreadPoolExecutor(max_workers=threads) as pool:rr=list(pool.map(call,range(len(idx))))
            elapsed=time.perf_counter()-st;stat=np.array([a['ms'] for a in rr]);pred=np.array([a['pred'] for a in rr])
            rows.append(dict(clients=threads,n=len(idx),http_ok=sum(a['status']==200 for a in rr),mismatch=int((pred!=exp).sum()),correct=int((pred==y[idx]).sum()),p50_ms=np.median(stat),p95_ms=np.quantile(stat,.95),requests_s=len(rr)/elapsed,model_load_ms=loadms,first_request_ms=cold['ms'],bad_request_status=bad['status'],peak_process_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024))
            allrows.extend([dict(clients=threads,original_id=int(idx[a['i']]),ms=a['ms'],status=a['status'],pred=a['pred']) for a in rr])
        for name,table in [('local_http',rows),('local_http_raw',allrows)]:
            with (ROOT/'results'/(name+'.csv')).open('w',newline='') as f:
                w=csv.DictWriter(f,fieldnames=table[0]);w.writeheader();w.writerows(table)
    finally:http.shutdown();http.server_close();thread.join()
if __name__=='__main__':main()
