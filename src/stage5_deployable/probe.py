"""Forced competitor search. All indices are drawn before evaluating risks."""
import time
import numpy as np
from .common import OUT, seed
from .decoding import decoder,setup,logical,cost,order,SIZE
from scipy import sparse
from functools import lru_cache
NPROBE=20000
BATCH=32
@lru_cache(maxsize=2)
def force_setup(key):
    m=setup(key);f=[]
    for row in m.l:
        A=sparse.vstack([m.h,sparse.csr_matrix(row.reshape(1,-1))],format='csc')
        f.append(decoder(A,m.p))
    allA=sparse.vstack([m.h,sparse.csr_matrix(m.l)],format='csc')
    return m,f,decoder(allA,m.p)
@lru_cache(maxsize=1000)
def baseline_chunk(key,ch):
    with np.load(OUT/key/f'd{ch:04}.npz') as z:return {int(r['uid']):r for r in z['rows']}
@lru_cache(maxsize=20)
def selection(key):
    m=setup(key);idx=np.random.default_rng(seed('sonda/'+key)).permutation(len(m.a['inv']))
    pos=np.empty(len(m.S),np.int32);pos[order(key,len(m.S))]=np.arange(len(m.S))
    return idx,m.a['inv'],pos
def probe(job):
    key,ch=job;path=OUT/key/f'g{ch:04}.npz'
    if path.exists():return
    m,f,base=force_setup(key);idx,inv,pos=selection(key)
    selected=idx[ch*BATCH:min((ch+1)*BATCH,NPROBE)];g=np.full((len(selected),2),np.inf)
    failed=np.zeros((len(selected),2),np.int16);calls=0;invalid=0;t=time.perf_counter()
    shot_seconds=np.empty(len(selected))
    for i,index in enumerate(selected):
        begin=time.perf_counter()
        u=inv[index];s=m.S[u];r=baseline_chunk(key,int(pos[u])//SIZE)[int(u)]
        preds=[int(r['ls']),int(r['rc'])];costs=[float(r['wls']),float(r['wr'])]
        if not r['rvalid']:
            bits=np.asarray([(preds[1]>>j)&1 for j in range(len(f))],np.uint8)
            z=np.asarray(base.decode(np.r_[s,bits]),np.uint8)
            if np.array_equal(m.hcsr@z%2,s) and logical(z,m.obs)==preds[1]:costs[1]=cost(z,m.llrs)
            else:costs[1]=np.nan;invalid+=1
        for j,solver in enumerate(f):
            for bit in {1-((p>>j)&1) for p in preds}:
                z=np.asarray(solver.decode(np.r_[s,np.uint8(bit)]),np.uint8);calls+=1
                ok=np.array_equal((m.hcsr@z)&1,s) and ((logical(z,m.obs)>>j)&1)==bit
                for d in range(2):
                    if bit!=1-((preds[d]>>j)&1):continue
                    if ok and np.isfinite(costs[d]):g[i,d]=min(g[i,d],cost(z,m.llrs)-costs[d])
                    else:failed[i,d]+=1
        shot_seconds[i]=time.perf_counter()-begin
    tmp=path.with_suffix('.tmp.npz')
    np.savez(tmp,idx=selected,g=g,failed=failed,calls=calls,invalid=invalid,shot_seconds=shot_seconds,seconds=time.perf_counter()-t);tmp.replace(path)
