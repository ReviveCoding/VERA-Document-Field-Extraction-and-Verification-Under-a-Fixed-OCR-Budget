"""Early stopping and bounded test menus, with a second untouched arithmetic stress family set."""
from code_probes import *
MORE=[('zero_prefix','next((j for j in range(1,len(v)+1) if sum(v[:j])==0),0)'),
      ('odd_run','sum((a+b)%2 for a,b in zip(v,v[1:]))'),('diff_max','max([0]+[abs(a-b) for a,b in zip(v,v[1:])])'),
      ('parity_prefix','sum(sum(v[:i+1])%2==0 for i in range(len(v)))'),('two_step','sum(a*c for a,c in zip(v,v[2:]))'),
      ('range_prefix','sum(max(v[:j])-min(v[:j]) for j in range(1,len(v)+1))'),('positive_index','sum(i for i,x in enumerate(v) if x>0)'),
      ('twice_k','sum(a+b==2*k for a,b in zip(v,v[1:]))')]
def more_tasks():
    ret=[];rng=random.Random(9717)
    for h,(fam,s) in enumerate(MORE):
        for j in range(12):
            vs=[s,'('+s+')+int(len(v)>=13)', '('+s+')+int(any(a==b and b<0 for a,b in zip(v,v[1:])))',
                '('+s+')+int(len(v)>=5 and v[0]==v[-1])',MORE[(h+1+(j%7))%8][1]]
            rng.shuffle(vs)
            ret.append(dict(id='stress2-'+fam+'-'+str(j),family=fam,k=rng.randint(2,7),expr=vs,truth=s,split='stress',public_inputs=[[],[0],[1,1]],evaluation_inputs=[]))
    return ret
def extended(k):
    v=bank(k);rng=random.Random(11017+k)
    for i in range(20):
        z=[rng.randrange(-2*k,2*k+1) for _ in range(6+i%14)]
        if i%4==0:z[-1]=z[0]
        if i%4==1:z[2:4]=[-k,-k]
        if i%4==2:z[1:4]=[0,k,0]
        if i%4==3:z[:3]=[k,k,k]
        v.append(z)
    assert len(set(map(tuple,v)))==len(v)
    return v
def evaluate(t, prep, order, cap, strategy, lookups, probe_inputs=None):
    """Select distinguishing probes and count every actual candidate execution."""
    functions, reference, survivors, calls, base_cost, _ = prep
    active = list(survivors)
    k = t["k"]
    inputs = extended(k) if probe_inputs is None else probe_inputs
    menu = (order + list(range(12, 32)))[:cap]
    used = set()
    predictions = {}

    for _ in range(lookups):
        if len(active) < 2:
            break
        selected = None
        best_score = None
        for j in menu:
            if j in used:
                continue
            counts = Counter()
            for candidate in active:
                key = j, candidate
                if key not in predictions:
                    predictions[key] = functions[candidate](inputs[j], k)
                counts[predictions[key]] += 1
            if len(counts) < 2:
                continue
            score = max(counts.values()), sum(size * size for size in counts.values())
            if best_score is None or score < best_score:
                selected, best_score = j, score
            if strategy == "first" or (strategy == "optimal_stop" and len(counts) == len(active)):
                break
        if selected is None:
            break
        truth = reference(inputs[selected], k)
        calls += 1
        active = [i for i in active if predictions[selected, i] == truth]
        used.add(selected)

    evaluations = len(predictions)
    return active, calls, base_cost + evaluations, evaluations


def main():
    tasks=make(include_inputs=True);new=stress_tasks();fresh=more_tasks();ref={s[0]:s[2] for s in SPECS}
    for t in tasks:t['truth']=ref[t['family']]
    original=tasks;rt=ranks_original(original)[11];ix={t['id']:i for i,t in enumerate(original)}
    old={r['id']:r for r in map(json.loads,(RES/'code_hidden.jsonl').open())}
    trainorder=json.loads((RES/'probe_menu.json').read_text())['order_fit_only']
    records=[];newaudits=[]
    for t in [t for t in tasks if t['split']=='test']+new+fresh:
        i=t['id'];prep=init(t);k=t['k'];vs=extended(k);rng=random.Random(key('vera-third-suite/'+i))
        if i in old:
            hide=old[i]['hidden64']
            # On reused suites, guard every evaluation against the expanded public bank.
            if set(map(tuple,hide)) & set(map(tuple,vs)):
                raise RuntimeError(('new-probe overlap',i))
        else:
            reserved=set(map(tuple,vs+t['public_inputs']));hide=[]
            forced=[[1,4,2,7,1,5,3,0,9,4,0,7,1,2],[-2,-2,k,1],[5,-3,k,0,5]]
            while len(hide)<64:
                v=forced.pop(0) if forced else [rng.randrange(-9,10) for _ in range(rng.randint(2,22))]
                if tuple(v) not in reserved:hide.append(v);reserved.add(tuple(v))
        fs,truth,*_=prep;refout=[truth(v,k) for v in hide];correct=[all(fn(v,k)==g for v,g in zip(hide,refout)) for fn in fs]
        if i not in old:newaudits.append(dict(id=i,family=t['family'],k=k,reference=t['truth'],expressions=t['expr'],hidden64=hide,passes=correct))
        ranks=rt[ix[i]] if i in ix else list(range(len(fs)));sp='original8' if i in ix else ('novel8' if i.startswith('stress2-') else 'new12')
        for nm,L,strategy,nq in [('three',0,'first',0),('full12',12,'full',2),('stop12',12,'optimal_stop',2),('stop4',4,'optimal_stop',2),('first4',4,'first',2),('first12',12,'first',2),('first32',32,'first',2),('stop32',32,'optimal_stop',2)]:
            active,calls,cost,plan=evaluate(t, prep, trainorder, L, strategy, nq, probe_inputs=vs);choice=next(a for a in ranks if a in active)
            records.append(dict(split=sp,id=i,family=t['family'],method=nm,correct=int(correct[choice]),survivors=len(active),calls=calls,executions=cost,planning=plan))
    (RES/'challenge_holdout.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in newaudits))
    df=pd.DataFrame(records);df.to_csv(RES/'planner_cases.csv',index=False)
    a=df.groupby(['split','method']).agg(n=('id','count'),correct=('correct','sum'),calls=('calls','sum'),executions=('executions','sum'),planning=('planning','sum'),ties=('survivors',lambda z:(z>1).sum())).reset_index()
    a.to_csv(RES/'planner_summary.csv',index=False);print(a.to_string(index=False),flush=True)
if __name__=='__main__':main()
