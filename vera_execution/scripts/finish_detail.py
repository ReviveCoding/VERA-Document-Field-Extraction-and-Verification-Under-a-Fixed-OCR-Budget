"""Run the additional resolution control after the main scorer releases its CPU."""
import json,sys,time,os
from pathlib import Path
from driver import go,count
root=Path(__file__).resolve().parents[1]
while not (root/'results'/'release_qa.json').is_file():time.sleep(30)
script=str(root/'scripts'/'multitile.py')
for stage in ['encode','decode','score']:
    def progress():
        return len(list((root/'data'/'detail_tiles').glob('*.pt'))) if stage=='encode' else count(root/'results'/'doc_detail_predictions.jsonl')
    if stage=='encode' and progress()==292:continue
    if stage=='decode' and progress()==400:continue
    if stage=='score' and (root/'results'/'doc_detail_full_pairs.csv').is_file():continue
    go([sys.executable,script,stage,'--size','200'],'detail_final.txt',progress)
data=root/'results';pairs=(data/'doc_detail_predictions.jsonl').read_text().splitlines()
assert len(pairs)==400 and len({(r['arm'],r['id']) for r in map(json.loads,pairs)})==400
combined=data/'doc_detail_ocr_predictions.jsonl'
if not combined.is_file() or count(combined)!=400:
    go([sys.executable,script,'decode_ocr','--size','200'],'detail_ocr_final.txt',lambda:count(combined))
records=[json.loads(line) for line in combined.read_text().splitlines()]
assert len(records)==400 and len({(r['arm'],r['id']) for r in records})==400
go([sys.executable,str(root/'scripts'/'detail_interaction.py')],'detail_ocr_score.txt')
p=data/'release_qa.json';j=json.loads(p.read_text());j['exploratory_detail_generations']=400;j['detail_ocr_generations']=400;j['detail_input_pages']=73;j['detailed_tiles']=292;j['total_reported_document_generations']=j['doc_generations']+800;p.write_text(json.dumps(j,indent=2))
go([sys.executable,str(root/'scripts'/'make_report.py')],'report_final.txt')
