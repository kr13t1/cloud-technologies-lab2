import json, hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import networkx as nx
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import shortest_path
from collections import defaultdict
ROOT=Path(__file__).parent
C=json.loads((ROOT/'config.json').read_text())
N=C['nodes']; Q=C['requests']; F=round(N*C['failure_rate']); T=C['duration_s']; STEP=C['churn_s']; DT=C['link_ms']; TO=C['timeout_ms']; TTL=C['max_hops']; K=1+C['backups']
G=nx.random_regular_graph(C['degree'],N,seed=C['seed']); assert nx.is_connected(G)
A=nx.to_numpy_array(G,nodelist=range(N),dtype=np.int8)
ids=[hashlib.sha1(str(i).encode()).hexdigest()[:C['id_length']] for i in range(N)]; assert len(set(ids))==N

def prefix(a,b):
    return next((i for i,(x,y) in enumerate(zip(a,b)) if x!=y),len(a))

def distance(A,active):
    return shortest_path(csr_matrix(A*active[:,None]*active[None,:]),directed=True,unweighted=True)

all_active=np.ones(N,dtype=bool); D0=distance(A,all_active)
entries=[{} for _ in range(N)]
for u in range(N):
    groups=defaultdict(list)
    for v in range(N):
        if u!=v:
            l=prefix(ids[u],ids[v]); groups[l,ids[v][l]].append(v)
    entries[u]={k:sorted(vs,key=lambda v:(D0[u,v],v))[:K] for k,vs in groups.items()}

def ping_stats(known,active):
    D=distance(known,active)
    degree=known.sum(axis=1)*active
    # Count the messages emitted by all vertices in the synchronous BFS waves.
    traffic=np.stack([(D<h)@degree for h in range(1,TTL+1)],axis=1)
    return D,traffic

def ping_lookup(s,t,D,traffic):
    h=D[s,t]
    if np.isfinite(h) and h<=TTL and 2*h*DT<=TO:
        h=int(h); return True,h,2*h*DT,int(traffic[s,h-1]+h) if h else 0
    return False,np.nan,TO,int(traffic[s,-1])

def tapestry_lookup(s,t,active,D,tables):
    u=s; h=0; forward=0; wait=0; msgs=0
    while u!=t:
        l=prefix(ids[u],ids[t]); candidates=tables[u].get((l,ids[t][l]),[])
        nxt=None
        for v in candidates:
            msgs+=1
            if active[v] and np.isfinite(D[u,v]):
                nxt=v; d=int(D[u,v]); break
            wait+=C['retry_ms']
            if wait+2*forward>=TO: return False,np.nan,TO,msgs
        if nxt is None: return False,np.nan,TO,msgs
        assert prefix(ids[nxt],ids[t])>l
        forward+=d*DT; h+=1; u=nxt
        if wait+2*forward>TO: return False,np.nan,TO,msgs
    return True,h,wait+2*forward,msgs+h

def maintain(known,tables,active,D):
    p=int(A[active].sum()+A[np.ix_(active,active)].sum())
    new_known=known.copy(); new_known[active]=A[active]*active
    new_tables=list(tables); m=0
    for u in np.flatnonzero(active):
        contacts=set(v for tb in (entries[u],tables[u]) for vs in tb.values() for v in vs)
        live={v for v in contacts if active[v] and np.isfinite(D[u,v])}
        m+=len(contacts)+len(live)
        peers=sorted(live,key=lambda v:(D[u,v],v))[:2]
        for v in peers:
            m+=2
            discovered={w for vs in tables[v].values() for w in vs if w!=u}-live
            m+=len(discovered)
            valid={w for w in discovered if active[w] and np.isfinite(D[u,w])}
            m+=len(valid); live.update(valid)
        groups=defaultdict(list)
        for v in live:
            l=prefix(ids[u],ids[v]); groups[l,ids[v][l]].append(v)
        new_tables[u]={k:sorted(vs,key=lambda v:(D[u,v],v))[:K] for k,vs in groups.items()}
    return new_known,new_tables,p,m

def run():
    rng=np.random.default_rng(C['seed']); targets=rng.integers(N,size=Q); source_u=rng.random(Q); times=np.arange(Q)*T/Q
    fr=np.random.default_rng(C['seed']+1); mass=fr.choice(N,F,replace=False)
    off=set(fr.choice(N,F,replace=False)); dynamic={}
    for t in range(0,T,STEP):
        dynamic[t]=sorted(off)
        back=set(fr.choice(sorted(off),9,replace=False)); gone=set(fr.choice(sorted(set(range(N))-off),9,replace=False)); off=(off-back)|gone
    rows=[]; states=[]
    for scenario in ['stable','dynamic','mass_failure']:
        known=A.copy(); tables=entries; active=all_active.copy(); D=D0; PD,traffic=ping_stats(known,active)
        boundaries=sorted(set(range(0,T,STEP))|set(range(C['maintenance_offset_s'],T,C['maintenance_s']))|{T})
        for start,end in zip(boundaries,boundaries[1:]):
            nxt=all_active.copy()
            if scenario=='dynamic': nxt[dynamic[start//STEP*STEP]]=False
            if scenario=='mass_failure' and C['mass_start_s']<=start<C['mass_end_s']: nxt[mass]=False
            changed=not np.array_equal(nxt,active); active=nxt
            if changed: D=distance(A,active)
            pm=tm=0; maintenance=start%C['maintenance_s']==C['maintenance_offset_s'] and scenario!='stable'
            if maintenance: known,tables,pm,tm=maintain(known,tables,active,D)
            if changed or maintenance: PD,traffic=ping_stats(known,active)
            live=np.flatnonzero(active)
            for name,m,state in [('Ping-pong',pm,known[active].sum(axis=1).mean()),('Tapestry',tm,np.mean([sum(map(len,tables[u].values())) for u in live]))]:
                states.append((scenario,name,start,end,len(live),m,state))
            for i in np.flatnonzero((times>=start)&(times<end)):
                s=int(live[int(source_u[i]*len(live))]); t=int(targets[i]);
                if s==t: s=int(live[(int(source_u[i]*len(live))+1)%len(live)])
                for name,result in [('Ping-pong',ping_lookup(s,t,PD,traffic)),('Tapestry',tapestry_lookup(s,t,active,D,tables))]:
                    rows.append((scenario,name,i,times[i],s,t,bool(active[t]),*result))
        print(scenario,'complete',flush=True)
    df=pd.DataFrame(rows,columns=['scenario','algorithm','request','time','source','target','target_active','success','hops','latency','messages']); st=pd.DataFrame(states,columns=['scenario','algorithm','start','end','active','maintenance_messages','state_size'])
    assert len(df)==6*Q and not df.duplicated(['scenario','algorithm','request']).any()
    assert not df.loc[~df.target_active,'success'].any()
    assert df.loc[df.scenario=='stable','success'].all()
    assert (df.loc[df.success,'latency']<=TO).all()
    df.to_csv(ROOT/'requests.csv.gz',index=False,compression='gzip'); st.to_csv(ROOT/'states.csv',index=False)
    print('All assertions passed')

if __name__=='__main__':
    PD,tr=ping_stats(A,all_active)
    print('Control checks',ping_lookup(0,500,PD,tr),tapestry_lookup(0,500,all_active,D0,entries),flush=True)
    run()
