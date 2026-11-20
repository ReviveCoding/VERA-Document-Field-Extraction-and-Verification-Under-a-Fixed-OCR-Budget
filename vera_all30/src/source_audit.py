import json,gzip,hashlib,collections,zipfile
from pathlib import Path
here=Path(__file__).resolve().parents[1];assets=here/'assets';res=here/'results'
def read(path):return json.loads(path.read_text())
def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def main():
    api=read(assets/'vrdu_meta.json');tree={r['path']:r for r in api['tree']};docs=read(res/'external_sources.json')
    for d in docs:
        rel=d['corpus']+'/main/pdfs/'+d['name'];data=(assets/rel).read_bytes();h=hashlib.sha1(('blob '+str(len(data))+'\0').encode()+data).hexdigest()
        assert len(data)==tree[rel]['size'] and h==tree[rel]['sha'] and hashlib.sha256(data).hexdigest()==d['sha256']
    assert len(docs)==60 and len({d['sha256'] for d in docs})==60
    fun=read(res/'funsd_manifest.json');ext=read(res/'external_manifest.json');by=collections.defaultdict(set)
    for q in fun+ext:by[q['split']].add(q['page'])
    assert not (by['fit'] & (by['gate']|by['select']|by['original']|by['additional'])) and not(by['gate']&by['select'])
    assert not ((by['gate']|by['select'])&(by['original']|by['additional']))
    assert len({q['id'] for q in fun+ext})==len(fun+ext)
    assert sum(q['split']=='external' for q in ext)==287
    e=read(res/'edit_observations.json');c=read(res/'edit_controls.json');assert all(v['page'] in by['fit'] for v in e+c)
    checkpoint=read(assets/'geo_digests.json');assert checkpoint['bf16']==digest(assets/'geo_bf16.safetensors')
    tr=read(assets/'trocr_meta.json');assert tr['sha']=='04e994ab854b0089d4929f48c2b4dbe2ce78a340'
    archive=here.parent/'outputs/vera_resumed/VERA_Executed_Field_Experiments_2026-11-20.zip';assert archive.stat().st_size==333655 and digest(archive)=='c52464a6c053dacb562a05bbbd83341efb60c8557fd53eb6a32e3cd6e5c5cd0e'
    with zipfile.ZipFile(archive) as z:assert z.read('report_ko.md')==(archive.parent/'report_ko.md').read_bytes()
    result=dict(pdf_blobs_verified=len(docs),vrdu_revision=api['sha'],trocr_revision=tr['sha'],trocr_weights_sha256=digest(assets/'trocr/model.safetensors'),geolayoutlm_code_revision=read(assets/'src_meta.json')['sha'],geolayoutlm_weights=checkpoint,funsd_zip_sha256=digest(here.parent/'vera_next/base/funsd.zip'),field_counts=dict(collections.Counter(q['split'] for q in fun+ext)),documents={k:len(v) for k,v in by.items()},overlap_original_additional=len(by['original']&by['additional']),fit_edits=len(e),fit_controls=len(c),supplemental_sha256=digest(archive))
    (res/'source_audit.json').write_text(json.dumps(result,indent=2))
if __name__=='__main__':main()
