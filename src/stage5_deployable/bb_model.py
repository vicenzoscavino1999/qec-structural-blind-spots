"""Three-round BB144 Z experiment. All new state is local to this directory."""
import sys,time,hashlib
sys.dont_write_bytecode=True
from .common import OUT,pack_obs
from .decoding import decoder,rank,logical,cost,lee_score
from functools import lru_cache
from types import SimpleNamespace
import numpy as np
from ..core import codes
from scipy import sparse
SEED=2026120202
def seed(word):
    return int.from_bytes(hashlib.blake2s(f'{SEED}/{word}'.encode(),digest_size=4).digest(),'little')
CHECK=OUT/'bb144'
def setupdir():CHECK.mkdir(exist_ok=True)
def inputs(tag,p,n,seedval):
    setupdir();file=CHECK/(tag+'.npz')
    if file.exists():return
    c=codes.bb_memory_circuit(12,3,p,z_detectors_only=True);m=codes.dem_to_data(tag,c);assert not m.silent_probs
    S,y=c.compile_detector_sampler(seed=seedval).sample(n,separate_observables=True)
    h=m.H_csc.tocsc()
    np.savez(file,nd=h.shape[0],rows=h.indices,ptr=h.indptr,p=m.probs,L=m.obs_matrix,
        S=np.asarray(S,np.uint8),y=pack_obs(y),ties=np.random.default_rng(seed('ties/'+tag)).permutation(n),
        circuit_sha=hashlib.sha256(str(c).encode()).hexdigest(),seed=seedval,rate=p)
@lru_cache(maxsize=3)
def engine(tag):
    a=np.load(CHECK/(tag+'.npz'));p=a['p'];L=a['L'];h=sparse.csc_matrix((np.ones(len(a['rows']),np.uint8),a['rows'],a['ptr']),shape=(int(a['nd']),len(p)))
    obs=pack_obs(L.T);det=[sum(1<<int(i) for i in h.indices[h.indptr[j]:h.indptr[j+1]]) for j in range(len(p))]
    aug=[d|(int(v)<<h.shape[0]) for d,v in zip(det,obs)]
    @lru_cache(maxsize=50000)
    def b(cl):return rank(det[j] for j in cl)==rank(aug[j] for j in cl)
    w=np.log((1-p)/p)
    return SimpleNamespace(p=p,L=L,h=h,hcsr=h.tocsr(),llrs=w,total=float(np.sum(w)),obs=obs,b=b,ls=decoder(h,p,True),S=a['S'],y=a['y'],ties=a['ties'])
D=np.dtype([('id','i4'),('y','i4'),('ls','i4'),('rc','i4'),('lee','f8'),('bp','?'),('blind','?'),('zero','?'),('wls','f8'),('wr','f8'),('rv','?'),('rs','?'),('iters','i4'),('tlee','f8'),('trank','f8'),('trelay','f8')])
def base(m,i,re=None):
    s=m.S[i];start=time.perf_counter()
    if not s.any():return (i,m.y[i],0,0,0,True,True,True,0,0,True,True,1,time.perf_counter()-start,0,0)
    x=np.asarray(m.ls.decode(s),np.uint8);assert np.array_equal((m.hcsr@x)&1,s)
    st=m.ls.statistics;v=lee_score(m,st,m.total);bp=bool(m.ls.converge);lp=logical(x,m.obs);wc=cost(x,m.llrs)
    tl=time.perf_counter()-start;start=time.perf_counter()
    clusters=[tuple(sorted(q['final_bits'])) for q in st['individual_cluster_stats'].values() if q['active']]
    assert clusters
    blind=all([m.b(C) for C in clusters]);tr=time.perf_counter()-start
    rp=0;wr=0.;rv=False;success=False;it=0;rt=0.
    if re is not None:
        start=time.perf_counter();res=re.decode_detailed(s);z=np.asarray(res.decoding,np.uint8)
        rp=logical(z,m.obs);wr=cost(z,m.llrs);rv=np.array_equal((m.hcsr@z)&1,s);success=bool(res.success);it=int(res.iterations)
        assert not success or rv
        rt=time.perf_counter()-start
    return (i,m.y[i],lp,rp,v,bp,blind,False,wc,wr,rv,success,it,tl,tr,rt)
