from simulate import *

def reference_ping(s,t,known,active):
    seen={s}; layer=[s]; messages=0
    for h in range(1,TTL+1):
        following=[]
        for u in layer:
            for v in np.flatnonzero(known[u]):
                messages+=1
                if active[v] and v not in seen:
                    seen.add(v); following.append(v)
        if t in following and 2*h*DT<=TO:
            return True,h,2*h*DT,messages+h
        if not following: break
        layer=following
    return False,None,TO,messages

rng=np.random.default_rng(123)
for active in (all_active.copy(), np.isin(np.arange(N),rng.choice(N,N-F,replace=False))):
    D=distance(A,active)
    for known,tables in ((A,entries),maintain(A,entries,active,D)[:2]):
        PD,tr=ping_stats(known,active)
        for _ in range(50):
            s=int(rng.choice(np.flatnonzero(active))); t=int(rng.integers(N))
            if s==t: continue
            a=reference_ping(s,t,known,active); b=ping_lookup(s,t,PD,tr)
            assert a[0]==b[0] and a[2:]==b[2:]
            if a[0]: assert a[1]==b[1]
            c=tapestry_lookup(s,t,active,D,tables)
            if c[0]: assert active[t] and 1<=c[1]<=C['id_length'] and c[2]<=TO and c[3]>=2*c[1]
            elif not active[t]: assert not c[0]
        if known is not A:
            assert all(active[v] for u in np.flatnonzero(active) for vs in tables[u].values() for v in vs)
d=pd.read_csv(ROOT/'requests.csv.gz'); st=pd.read_csv(ROOT/'states.csv')
assert d.groupby(['scenario','algorithm']).size().eq(Q).all()
for sc in d.scenario.unique():
    x=d[d.scenario==sc].sort_values(['algorithm','request'])
    p=x[x.algorithm=='Ping-pong']; t=x[x.algorithm=='Tapestry']
    assert np.array_equal(p[['time','source','target','target_active']].values,t[['time','source','target','target_active']].values)
assert st[st.scenario=='dynamic'].active.eq(N-F).all()
assert st[st.scenario=='stable'].active.eq(N).all()
assert st[(st.scenario=='mass_failure')&(st.start>=C['mass_start_s'])&(st.start<C['mass_end_s'])].active.eq(N-F).all()
assert not d.loc[~d.target_active,'success'].any()
assert d.loc[d.scenario=='stable','success'].all()
print('PASS: independent BFS checks, routing invariants, identical paired workloads, scenario counts and availability')
