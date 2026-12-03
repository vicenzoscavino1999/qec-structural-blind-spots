"""Decode unique syndromes. Per-cell fixed chunks are independently restartable."""
import sys
import time
import numpy as np
from .common import OUT, arrays, pack_obs, seed
import math
from functools import lru_cache
from types import SimpleNamespace
import relay_bp
from .ordered import ordered_class, lee_score

def decoder(h,p,always=False):
    x=ordered_class()(h,error_channel=p.tolist(),max_iter=30,bp_method='minimum_sum',
        ms_scaling_factor=.625,schedule='parallel',lsd_order=0,omp_thread_count=1,always_run_lsd=always)
    if always:x.set_do_stats(True)
    return x
def rank(cols):
    basis={}
    for v in cols:
        while v:
            k=v.bit_length()
            if k not in basis:
                basis[k]=v;break
            v^=basis[k]
    return len(basis)
def logical(bits,obs):
    return int(np.bitwise_xor.reduce(obs[np.flatnonzero(bits)],initial=0))
def cost(bits,w):
    return math.fsum(w[i] for i in np.flatnonzero(bits))
@lru_cache(maxsize=2)
def setup(key):
    a,h,l,p,S=arrays(key);obs=pack_obs(l.T)
    det=[sum(1<<int(i) for i in h.indices[h.indptr[j]:h.indptr[j+1]]) for j in range(len(p))]
    aug=[d|(int(o)<<h.shape[0]) for d,o in zip(det,obs)]
    @lru_cache(maxsize=65536)
    def blind(U):
        return rank(det[i] for i in U)==rank(aug[i] for i in U)
    w=np.log((1-p)/p)
    return SimpleNamespace(a=a,h=h,hcsr=h.tocsr(),l=l,p=p,S=S,obs=obs,llrs=w,total=float(np.sum(w)),ls=decoder(h,p,True),rankblind=blind)
def newrelay(m,seedval):
    return relay_bp.RelayDecoderF64(m.hcsr,error_priors=m.p,pre_iter=80,num_sets=300,set_max_iter=60,
        gamma0=.125,gamma_dist_interval=(-.24,.66),stop_nconv=1,seed=int(seedval))
D=np.dtype([('uid','<i4'),('ls','<i4'),('bp','?'),('lee','<f8'),('blind','?'),('rc','<i4'),('success','?'),('iters','<i4'),('wls','<f8'),('wr','<f8'),('rvalid','?')])
SIZE=384
def decode(job):
    key,chunk=job;folder=OUT/key;folder.mkdir(exist_ok=True);path=folder/(f'd{chunk:04}.npz')
    if path.exists():return
    m=setup(key);u=order(key,len(m.S))[chunk*SIZE:(chunk+1)*SIZE]
    with_relay=key[0]!='w';re=newrelay(m,seed(key+'/'+str(chunk))) if with_relay else None
    rows=np.zeros(len(u),dtype=D);t_l=t_r=t_rank=0.;calls=0
    tick=time.perf_counter()
    for i,uid in enumerate(u):
        s=m.S[uid];t=time.perf_counter()
        if not s.any():
            rows[i]=(uid,0,True,0,True,0,True,1 if with_relay else 0,0,0,True);continue
        x=np.asarray(m.ls.decode(s),dtype=np.uint8)
        assert np.array_equal((m.hcsr@x)&1,s)
        stats=m.ls.statistics
        lee=lee_score(m,stats,m.total);con=bool(m.ls.converge)
        clusters=[tuple(sorted(q['final_bits'])) for q in stats['individual_cluster_stats'].values() if q['active']]
        assert clusters
        pred=logical(x,m.obs);wls=cost(x,m.llrs);t_l+=time.perf_counter()-t;t=time.perf_counter()
        b=all([m.rankblind(U) for U in clusters]);t_rank+=time.perf_counter()-t
        rp=0;ok=False;it=0;wr=0;rv=False
        if with_relay:
            t=time.perf_counter();rr=re.decode_detailed(s);z=np.asarray(rr.decoding,np.uint8)
            ok=bool(rr.success);it=int(rr.iterations);rp=logical(z,m.obs);wr=cost(z,m.llrs)
            rv=np.array_equal((m.hcsr@z)&1,s);assert not ok or rv
            t_r+=time.perf_counter()-t
        rows[i]=(uid,pred,con,lee,b,rp,ok,it,wls,wr,rv);calls+=1
    tmp=path.with_suffix('.tmp.npz')
    np.savez(tmp,rows=rows,seconds=time.perf_counter()-tick,lee_seconds=t_l,rank_seconds=t_rank,relay_seconds=t_r,calls=calls);tmp.replace(path)
@lru_cache(maxsize=20)
def order(key,n):
    return np.random.default_rng(seed('orden/'+key)).permutation(n)
def main(keys,workers=6):
    from concurrent.futures import ProcessPoolExecutor
    if not keys:keys=['k4Z1','k4X1','k6Z1','k6X1','k4Z2','w3Z10','w3X10','w7Z1','w7X1','w5Z10','w5X10','w7Z10','b72_3','b144_3','b72_4','b144_4']
    tasks={k:[(k,i) for i in range((len(np.load(OUT/(k+'.npz'))['U'])+SIZE-1)//SIZE) if not (OUT/k/f'd{i:04}.npz').exists()] for k in keys}
    # Keep model setup local. First complete hardware, then each simulation rate.
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for k,jobs in tasks.items():
            for _ in pool.map(decode,jobs):pass
            print(k,'decoded',flush=True)
if __name__=='__main__':main(sys.argv[1:])
