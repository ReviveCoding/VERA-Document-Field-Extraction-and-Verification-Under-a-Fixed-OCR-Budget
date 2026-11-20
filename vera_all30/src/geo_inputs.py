from common import *
def groups(page):
    dd=dict(ocr=page['ocr'],boxes=page['boxes']);info=proposals(dd);ids=[x for x,t in zip(info[2],info[3]) if t==0];out=[]
    for grp in ids:
        run=[]
        for pos,id in enumerate(grp):
            run.append(id)
            if page['ocr'][id].strip().endswith(':') or pos==len(grp)-1:out.append(run);run=[]
    return out
if __name__=='__main__':
    man=jread(RES/'funsd_manifest.json')+jread(RES/'external_manifest.json')
    for page in sorted({r['page'] for r in man if r['split']!='fit'}):
        p=CACHE/'geo_groups'/(page+'.json.gz')
        if not p.exists():jwrite(p,groups(readpage(page)))
