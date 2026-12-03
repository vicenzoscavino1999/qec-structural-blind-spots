from functools import lru_cache
import math
import time
import numpy as np
from scipy import sparse
from .bb_model import CHECK, D, base, engine, seed
from .decoding import cost, logical, newrelay
from .ordered import ordered_class
@lru_cache(maxsize=3)
def forced(tag,it):
    m=engine(tag)
    def build(l):
        return ordered_class()(sparse.vstack([m.h,sparse.csr_matrix(l)],format='csc'),error_channel=m.p.tolist(),max_iter=it,
            bp_method='minimum_sum',ms_scaling_factor=.625,schedule='parallel',lsd_order=0,omp_thread_count=1)
    return [build(l.reshape(1,-1)) for l in m.L],build(m.L)
def gap(tag,it,m,s,r):
    sol,fix=forced(tag,it);beg=time.perf_counter();g=np.full(2,np.inf);elapsed=np.zeros(2)
    preds=[int(r['ls']),int(r['rc'])];costs=[r['wls'],r['wr']];bad=np.zeros(2,np.int32);calls=0;rescued=0
    if not r['rv']:
        t=time.perf_counter();bits=np.array([(preds[1]>>j)&1 for j in range(len(sol))],np.uint8)
        z=np.asarray(fix.decode(np.r_[s,bits]),np.uint8)
        if np.array_equal((m.hcsr@z)&1,s) and logical(z,m.obs)==preds[1]:costs[1]=cost(z,m.llrs);rescued=1
        else:costs[1]=np.nan;rescued=-1
        elapsed[1]+=time.perf_counter()-t
    syn=np.empty(len(s)+1,dtype=np.uint8);syn[:-1]=s
    for j,dec in enumerate(sol):
        bits=(1-((preds[0]>>j)&1),1-((preds[1]>>j)&1))
        for v in ((bits[0],) if bits[0]==bits[1] else (0,1)):
            t=time.perf_counter();syn[-1]=v;z=np.asarray(dec.decode(syn),np.uint8);nz=np.flatnonzero(z)
            # Exact parity on all detector rows and on the specified logical row.
            logical_mask=int(np.bitwise_xor.reduce(m.obs[nz],initial=0))
            ok=np.array_equal((m.hcsr@z)&1,s) and ((logical_mask>>j)&1)==v
            w=math.fsum(m.llrs[i] for i in nz) if ok else np.inf
            dt=time.perf_counter()-t;calls+=1
            for i in range(2):
                if bits[i]!=v:continue
                elapsed[i]+=dt
                if ok and np.isfinite(costs[i]):g[i]=min(g[i],w-costs[i])
                else:bad[i]+=1
    return g,time.perf_counter()-beg,elapsed,bad,calls,rescued
def segment(job):
    tag,lo,hi,its=job;path=CHECK/f'{tag}_{lo:05}_{hi:05}.npz'
    if path.exists():return path.name
    m=engine(tag);relay=newrelay(m,seed(tag+'/'+str(lo)));nr=hi-lo;nt=len(its)
    rows=np.zeros(nr,dtype=D);g=np.zeros((nt,nr,2));tm=np.zeros((nt,nr));per=np.zeros(g.shape);bad=np.zeros(g.shape,np.int16);calls=np.zeros((nt,nr),np.int16);rescue=calls.copy()
    for it in its:forced(tag,it)
    for pos,i in enumerate(range(lo,hi)):
        rows[pos]=base(m,i,relay)
        for j in (range(nt) if i%2==0 else reversed(range(nt))):
            g[j,pos],tm[j,pos],per[j,pos],bad[j,pos],calls[j,pos],rescue[j,pos]=gap(tag,its[j],m,m.S[i],rows[pos])
    tmp=path.with_suffix('.part.npz');np.savez(tmp,rows=rows,g=g,tm=tm,per=per,bad=bad,calls=calls,rescue=rescue,it=its);tmp.replace(path)
    return path.name
def gather(tag):
    fs=sorted(CHECK.glob(tag+'_[0-9][0-9][0-9][0-9][0-9]_*.npz'));parts={}
    last=0
    for p in fs:
        with np.load(p) as z:
            if int(z['rows']['id'][0])!=last:break
            last=int(z['rows']['id'][-1])+1
            for k in ('rows','g','tm','per','bad','calls','rescue'):parts.setdefault(k,[]).append(z[k])
    return {k:np.concatenate(z,axis=0 if k=='rows' else 1) for k,z in parts.items()}
