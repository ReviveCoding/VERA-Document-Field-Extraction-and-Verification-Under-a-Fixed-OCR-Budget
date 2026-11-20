"""Validate the PDF text geometry and the spreadsheet's retained numeric formula results."""
import csv,json,math,sys,zipfile
from pathlib import Path
from xml.etree import ElementTree as ET
import fitz
HERE=Path(__file__).resolve().parents[1];D=HERE.parent/'outputs/vera_next_67eba857'
doc=fitz.open(D/'VERA_Followup_Experiments_KO.pdf');text=[];pages=[]
for page in doc:
    spans=[sp for b in page.get_text('dict')['blocks'] if 'lines' in b for ln in b['lines'] for sp in ln['spans'] if sp['text'].strip()];t=page.get_text();text.append(t)
    assert len(t.replace(' ',''))>100,('short page',page.number+1,len(t))
    assert all(s['bbox'][0]>=-1 and s['bbox'][2]<=page.rect.width+1 and s['bbox'][1]>=-1 and s['bbox'][3]<=page.rect.height+1 for s in spans)
    pages.append({'page':page.number+1,'text_chars':len(t),'max_x':round(max(z['bbox'][2] for z in spans),2)})
assert 7<=len(doc)<=12
assert all(word in ''.join(text) for word in ['재판독','FUNSD','128/128','93','10%'])
z=zipfile.ZipFile(D/'VERA_Followup_Comparison_Tables.xlsx');ns={'m':'http://schemas.openxmlformats.org/spreadsheetml/2006/main'};sheets=ET.fromstring(z.read('xl/workbook.xml')).findall('m:sheets/m:sheet',ns);assert len(sheets)==6
fcount=0;lookup=json.loads((HERE/'workbook_input.json').read_text());last=[]
for i,sm in enumerate(lookup):
    page=ET.fromstring(z.read('xl/worksheets/sheet%d.xml'%(i+1)));cells={c.get('r'):c for c in page.findall('.//m:c',ns)}
    assert not [c for c in cells.values() if c.get('t')=='e'];row=4
    for block in sm['blocks']:
        start=row+2
        for j,data in enumerate(block['rows'],start=start):
            for k,typ in enumerate(block['types']):
                if typ.startswith('ratio') or typ=='formula_pp':
                    c=cells[chr(65+k)+str(j)];assert c.find('m:f',ns) is not None
                    v=float(c.find('m:v',ns).text);exp=data[k]*100 if typ=='formula_pp' else data[k]
                    assert math.isclose(v,exp,abs_tol=1.e-7),(sm['name'],j,k,v,exp);fcount+=1
        row=start+len(block['rows'])+2
    last.append(sm['name'])
print(json.dumps(dict(pdf_pages=pages,workbook_sheets=last,reconciled_formula_caches=fcount),ensure_ascii=False))
