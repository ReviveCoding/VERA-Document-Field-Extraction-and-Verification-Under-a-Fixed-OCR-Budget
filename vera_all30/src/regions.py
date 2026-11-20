from common import *
from concurrent.futures import ThreadPoolExecutor
import sqlite3,pickle
from functools import lru_cache

DB=CACHE/'reads.sqlite'
def dbconn():
    c=sqlite3.connect(DB,timeout=60)
    c.execute('pragma busy_timeout=60000')
    c.execute('create table if not exists reads(page text, rect text, reader text, raw text, conf real, secs real, primary key(page,rect,reader))')
    c.execute('create table if not exists trials(ordinal integer primary key,page text,rect text,reader text,raw text,conf real,secs real,source text)')
    c.execute("create trigger if not exists log_all_reads before insert on reads begin insert into trials(page,rect,reader,raw,conf,secs,source) values(new.page,new.rect,new.reader,new.raw,new.conf,new.secs,'live'); end")
    c.commit()
    return c

def clean_rect(rect,w,h):
    x,y,z,t=map(int,rect)
    x=min(w-1,max(0,x));y=min(h-1,max(0,y));return (x,y,max(x+1,min(w,z)),max(y+1,min(h,t)))

def rect_for(act,page):
    w,h=page['w'],page['h']
    rect=bbox_crop(act['box'],w,h)
    if act.get('right'):rect=right_crop(rect,w)
    return clean_rect(rect,w,h)

def rkey(rect):return ','.join(map(str,rect))
def static_actions(q,r,pg):
    w,h=pg['w'],pg['h'];b=r['box'][0].tolist()
    ref=(np.array(q['truth'])/np.array([w,h,w,h])).tolist()
    raw=dict(box=b,base=r['text'][0],right=False,index=0,score=float(r['feat'][0,0]))
    return {'01':raw,'02':dict(raw,right=True),'05':dict(raw,box=ref,right=False)}

@lru_cache(maxsize=7)
def image_for(page):return img(page)

def read_many(todo,workers=3):
    c=dbconn();exists=set(c.execute('select page,rect,reader from reads'));todo=sorted({(page,tuple(rect),mode) for page,rect,mode in todo if (page,rkey(rect),mode) not in exists})
    def run(task):
        page,rect,mode=task
        im=image_for(page).crop(rect)
        words,_,conf,sec=scan(im,int(mode[3:]),3)
        return page,rkey(rect),mode,' '.join(words),float(np.mean(conf)) if conf else 0.,sec
    with ThreadPoolExecutor(max_workers=workers) as ex:
        performed=0
        for start in range(0,len(todo),40):
            chunk=[t for t in todo[start:start+40] if c.execute('select 1 from reads where page=? and rect=? and reader=?',(t[0],rkey(t[1]),t[2])).fetchone() is None]
            rs=list(ex.map(run,chunk))
            performed+=len(rs)
            c.executemany('insert or ignore into reads values(?,?,?,?,?,?)',rs);c.commit()
            if start%400==0:print('reads',start+len(rs),'/',len(todo),flush=True)
    print('physical completed',performed,'scheduled',len(todo),flush=True)
    c.close()
def pre():
    from featurize import path_for
    man=jread(RES/'funsd_manifest.json')+(jread(RES/'external_manifest.json') if (RES/'external_manifest.json').exists() else [])
    truth={q['id']:q for q in man};todo=[]
    for p in sorted({q['page'] for q in man if q['split']!='fit'}):
        if not path_for(p).exists():continue
        with gzip.open(path_for(p),'rb') as fp:rows=pickle.load(fp)
        pg=readpage(p)
        for r in rows:
            aa=static_actions(truth[r['id']],r,pg)
            for k,act in aa.items():
                for reader in (['psm7','psm6'] if k in ('02','05') else ['psm7']):todo.append((p,rect_for(act,pg),reader))
    read_many(todo)
if __name__=='__main__':pre()
