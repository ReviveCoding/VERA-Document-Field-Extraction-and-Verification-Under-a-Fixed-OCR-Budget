import gzip,json,re,sys,time,os
if __name__=='__main__' and not sys.argv[1:] and 'VERA_GEO_PAGES_PER_LOAD' not in os.environ:
    os.execv(sys.executable,[sys.executable,os.path.join(os.path.dirname(__file__),'geo_complete.py')])
from pathlib import Path
import numpy as np
from PIL import Image
home=Path(__file__).resolve().parents[1]
AS=home/'assets'; CACHE=home/'cache'; RES=home/'results'
def jread(p):
    if p.suffix=='.gz':
        with gzip.open(p,'rt') as f:return json.load(f)
    return json.loads(p.read_text())
def jwrite(p,data):
    dest=Path(str(p)+'.part')
    with gzip.open(dest,'wt') as f:json.dump(data,f)
    dest.replace(p)
def readpage(p):return jread(CACHE/'pages'/(p+'.json.gz'))
def img(p):return Image.open(CACHE/'images'/(p+'.png')).convert('L')
def tokens(s):return re.findall(r'[a-z0-9]+',s.lower())
from types import SimpleNamespace
import torch
SRC=AS/'geo_src';sys.path.insert(0,str(SRC));sys.path.insert(0,str(AS/'geo_deps'))
from model.geolayoutlm_vie import GeoLayoutLMVIEModel
from bros import BrosTokenizer
def load():
    cfg=SimpleNamespace(model=SimpleNamespace(backbone='alibaba-damo/geolayoutlm-large-uncased',config_json=str(SRC/'configs/GeoLayoutLM/GeoLayoutLM_large_model_config.json'),use_inner_id=True,n_classes=7,max_prob_as_father=True,max_prob_as_father_upperbound=False),pretrained_model_file=str(AS/'geo.pt'))
    tok=BrosTokenizer(vocab_file=str(SRC/'vocab.txt'),do_lower_case=True);BrosTokenizer.from_pretrained=classmethod(lambda cls,*args,**kw:tok)
    from safetensors.torch import load_file
    sd=load_file(str(AS/'geo_bf16.safetensors'))
    weights={k.removeprefix('net.'):v for k,v in sd.items() if k.startswith('net.')}
    from unittest.mock import patch
    linspace=torch.linspace
    with patch.object(torch,'linspace',side_effect=lambda *a,**kw:linspace(*a,**{**kw,'device':'cpu'})),torch.device('meta'):model=GeoLayoutLMVIEModel(cfg)
    model.load_state_dict(weights,strict=True,assign=True)
    for owner in model.modules():
        for name,buf in owner.named_buffers(recurse=False):
            if buf.is_meta:
                if name=='token_type_ids':setattr(owner,name,torch.zeros(buf.shape,dtype=buf.dtype,device='cpu'))
                elif name=='position_ids':setattr(owner,name,torch.arange(buf.shape[-1],device='cpu').reshape(buf.shape))
                else:raise RuntimeError('unknown meta buffer '+name)
    for m in model.modules():
        if isinstance(m,(torch.nn.LayerNorm,torch.nn.BatchNorm2d,torch.nn.GroupNorm)):
            m.float()
    BrosEmbeddings=type(model.geolayoutlm_model.text_encoder.embeddings)
    vision=sys.modules[type(model.geolayoutlm_model).__module__]
    original_roi=vision.roi_align
    def roi(inp,boxes,*args,**kw):
        if inp.dtype==torch.bfloat16:
            with torch.autocast('cpu',enabled=False):
                return original_roi(inp.float(),boxes.float(),*args,**kw).to(inp.dtype)
        return original_roi(inp,boxes,*args,**kw)
    vision.roi_align=roi
    old_calc=BrosEmbeddings.calc_bbox_pos_emb
    def chunked(self,bbox,pe_type):
        if pe_type!='crel':return old_calc(self,bbox,pe_type)
        tick=time.perf_counter()
        bt=bbox.transpose(0,1)
        blocks,idx=torch.unique(bt,dim=0,return_inverse=True)
        out=torch.cat([self.bbox_projection(self.bbox_sinusoid_emb(blocks[None,:,:,:]-blocks[a:a+8,None,:,:])) for a in range(0,len(blocks),8)],dim=0)
        result=out[idx][:,idx]
        self._bbox_seconds=getattr(self,'_bbox_seconds',0.)+time.perf_counter()-tick
        return result
    BrosEmbeddings.calc_bbox_pos_emb=chunked
    assert model.geolayoutlm_model.text_encoder.embeddings.calc_bbox_pos_emb.__func__ is chunked
    torch.backends.mha.set_fastpath_enabled(False)
    from types import MethodType
    model.eval()
    head=model.multi_pairs_geometric_head
    assert not head.trdec.layers[0].has_self_attn
    def scoped(self,hidden,initial,mask):
        assert hidden.size(0)==1
        n=hidden.shape[1];valid=(mask[:,:,None]*mask[:,None,:]).reshape(1,-1)
        neg=(initial.sigmoid()<.5).float().reshape(1,-1);neg=1-(1-neg)*valid
        npos=max(1,min(int((1-neg).sum(1).max()),self.max_rel_enc))
        first=neg.argsort(1)[0,:npos];bad=neg[0,first].bool().clone().view(1,-1);bad[:,0]=False
        def embed(ids):
            return self.rel_layer(torch.cat((hidden[:,ids//n,:],hidden[:,ids%n,:]),-1))
        pos=embed(first)*(1-neg[0,first,None])
        pats=self.trenc(pos.transpose(0,1),src_key_padding_mask=bad)
        cols=torch.tensor(getattr(self,'active_columns',list(range(n))),dtype=torch.long)
        pairs=(torch.arange(n)[:,None]*n+cols[None,:]).flatten()
        flat=hidden.new_full((n*n,),-40.)
        for ix in pairs.split(192):
            if ix.numel():
                decoded=self.trdec(embed(ix).transpose(0,1),pats,memory_key_padding_mask=bad)
                flat[ix]=self.fc(decoded)[:,0,0].to(flat.dtype)
        return flat.view(1,n,n)
    if '--verify' in sys.argv:
        with torch.inference_mode(),torch.autocast('cpu',dtype=torch.bfloat16,cache_enabled=False):
            torch.manual_seed(17)
            hidden=torch.randn(1,16,1024).bfloat16();initial=torch.randn(1,16,16).bfloat16();mask=torch.ones(1,16,dtype=torch.long);head.active_columns=[2,6,11]
            full=head(hidden,initial,mask);part=scoped(head,hidden,initial,mask);err=(full[:,:,head.active_columns]-part[:,:,head.active_columns]).abs().float()
            (RES/'geo_chunk_check.json').write_text(json.dumps({'max_abs_logit_error':err.max().item(),'mean_abs_logit_error':err.mean().item(),'n_compared':err.numel()}))
    head.forward=MethodType(scoped,head)
    backbone=model.geolayoutlm_model
    visual=backbone.visual_encoder
    old_visual=visual.forward
    def v_cached(x):
        if visual._page_result is None:visual._page_result=old_visual(x)
        return visual._page_result
    visual._page_result=None
    visual.forward=v_cached
    model._phase_times={}
    def before(mod,_):mod._start=time.perf_counter()
    def mk(name):
        def after(mod,inp,out):
            model._phase_times[name]=model._phase_times.get(name,0.)+time.perf_counter()-mod._start
        return after
    for name,md in [('text',backbone.text_encoder),('image',visual),('refinement',head)]:
        md.register_forward_pre_hook(before);md.register_forward_hook(mk(name))
    if '--verify' in sys.argv:
        emb=backbone.text_encoder.embeddings
        with torch.inference_mode(),torch.autocast('cpu',dtype=torch.bfloat16,cache_enabled=False):
            seq=torch.randn(1,13,8);seq[:,8:]=seq[:,:5]
            reference=old_calc(emb,seq,'crel');new=chunked(emb,seq,'crel')
            er=(reference-new).abs().float()
            checker=RES/'geo_chunk_check.json';stats=json.loads(checker.read_text());stats.update(pos_values=er.numel(),pos_max_abs=er.max().item(),pos_mean_abs=er.mean().item());checker.write_text(json.dumps(stats))

    model._get_loss=lambda *args:None
    model.eval();return tok,model
def summarize(groups,pg,tok):
    packed=[];word=pg['ocr'];box=np.asarray(pg['boxes'])/1000
    for segment in groups:
        ll=[];bb=[]
        for idx in segment:
            ids=tok.encode(word[idx],add_special_tokens=False) or [tok.unk_token_id]
            x,y,z,d=box[idx];ll+=ids;bb.extend([[x,y,z,y,z,d,x,d]]*len(ids))
        if not ll:continue
        union=np.r_[box[segment,:2].min(0),box[segment,2:].max(0)].tolist()
        packed.append(dict(tokens=ll[:500],quad=bb[:500],box=union,text=' '.join(word[i] for i in segment)))
    return packed
def batch(pack,im,tok):
    ids=[tok.cls_token_id];quad=[[0.]*8];bb=[[0.]*4];first=[];ranks=[0];inner=[1]
    for j,g in enumerate(pack):
        first.append(len(ids));n=len(g['tokens']);ids+=g['tokens'];quad+=g['quad'];bb.extend([g['box']]*n);ranks.extend([j+1]*n);inner.extend([1]+[2]*(n-2)+[3] if n>=2 else [1])
    ids.append(tok.sep_token_id);quad.append([1.]*8);bb.append([1.]*4);ranks.append(0);inner.append(1)
    image=np.stack([np.asarray(im.resize((768,768),Image.Resampling.BILINEAR))]*3).astype('float32')
    vals=dict(input_ids=np.array(ids),image=image,bbox=(np.clip(bb,0,1)*1000).astype('int64'),bbox_4p_normalized=np.asarray(quad,'float32').clip(0,1),attention_mask=np.ones(len(ids),'int64'),line_rank_id=np.array(ranks),line_rank_inner_id=np.array(inner),first_token_idxes=np.array(first),block_mask=np.ones(len(first),'int64'))
    return {k:torch.as_tensor(v).unsqueeze(0) for k,v in vals.items()}
def main():
    torch.set_num_threads(int(__import__('os').environ.get('VERA_THREADS',2)));tok,model=load();print('weights strictly matched',flush=True)
    if '--verify-only' in sys.argv:return
    manifest=jread(RES/'funsd_manifest.json')+jread(RES/'external_manifest.json');pages=sorted({v['page'] for v in manifest if v['split']!='fit'})
    target=CACHE/'geo';target.mkdir(exist_ok=True)
    with torch.inference_mode(),torch.autocast(device_type='cpu',dtype=torch.bfloat16,cache_enabled=False):
        import os,gc,ctypes
        per_process=int(os.environ.get('VERA_GEO_PAGES_PER_LOAD','5'));new_count=0
        for nn,p in enumerate(pages):
            dst=target/(p+'.json.gz')
            if dst.exists():continue
            if (CACHE/'pause_geo_after_page').exists():return
            model.geolayoutlm_model.visual_encoder._page_result=None;model._phase_times.clear()
            model.geolayoutlm_model.text_encoder.embeddings._bbox_seconds=0.
            pg=readpage(p);im=img(p);pack=summarize(jread(CACHE/'geo_groups'/(p+'.json.gz')),pg,tok);n=len(pack);mat=np.full((n,n),-np.inf,np.float32);positions=np.zeros(n,dtype=bool);start=0;tic=time.perf_counter()
            def lexical_for(q):
                query=set(tokens(q['q'].split('"')[1]))
                def match(txt):
                    a=set(tokens(txt));return 2*len(a&query)/max(1,len(a)+len(query))+float(bool(a) and a==query)
                return np.asarray([match(g['text']) for g in pack])
            lexical_map={q['id']:lexical_for(q) for q in pg['qs']}
            active={int(j) for ar in lexical_map.values() for j in np.argsort(-ar,kind='stable')[:3]}
            nw=0
            while start<n:
                stop=start;length=0
                while stop<n and stop-start<150 and length+len(pack[stop]['tokens'])<=510:length+=len(pack[stop]['tokens']);stop+=1
                subset=pack[start:stop];d=batch(subset,im,tok)
                cols=sorted(c-start for c in active if start<=c<stop)
                if cols:
                    model.multi_pairs_geometric_head.active_columns=cols
                    head,_=model(d);nw+=1
                    values=head['logits4linking_list'][-1][0].float().numpy();mat[start:stop,start:stop]=np.maximum(mat[start:stop,start:stop],values)
                positions[start:stop]=True
                if stop==n:break
                start=max(start+1,stop-12)
            assert positions.all()
            results={}
            for q in pg['qs']:
                query=set(tokens(q['q'].split('"')[1]))
                if not n:results[q['id']]=[];continue
                def match(text):
                    a=set(tokens(text));return (2*len(a&query)/max(1,len(a)+len(query)))+float(bool(a) and a==query)
                lexical=np.array([match(g['text']) for g in pack]);ix=np.argsort(-lexical,kind='stable')[:3];pred=[]
                for mode in ('single','three'):
                    opts=ix[:1] if mode=='single' else ix
                    ss=mat[:,opts].copy()
                    for j,i in enumerate(opts):ss[i,j]=-np.inf
                    sr=(ss+3*(lexical[opts]-lexical[opts].max())[None,:]).max(1);pick=int(np.argmax(sr))
                    if not np.isfinite(sr[pick]):pred.append(dict(b=[0.,0.,.001,.001],base='',score=-99.,empty=True))
                    else:pred.append(dict(b=pack[pick]['box'],base=pack[pick]['text'],score=float(sr[pick])))
                results[q['id']]=pred
            jwrite(dst,dict(results=results,seconds=time.perf_counter()-tic,blocks=n,windows=nw,phase_times={**model._phase_times,'bbox':model.geolayoutlm_model.text_encoder.embeddings._bbox_seconds}))
            new_count+=1
            print(nn+1,len(pages),'seconds',round(time.perf_counter()-tic,2),flush=True)
            del pack,mat
            gc.collect();ctypes.CDLL('libc.so.6').malloc_trim(0)
            if per_process>0 and new_count>=per_process:break
if __name__=='__main__':main()
