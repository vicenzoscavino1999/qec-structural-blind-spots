"""Global Kunlun minima for every observed syndrome and every logical class."""
import time
import numpy as np
from .common import OUT, arrays, dump, pack_obs
import ctypes as ct
from .ordered import coset_library
from decimal import Decimal,localcontext
from fractions import Fraction
from functools import lru_cache
from numpy.ctypeslib import ndpointer
def consolidated(key):
    from .decoding import D
    a=np.load(OUT/(key+'.npz')); n=len(a['U']);rows=np.zeros(n,dtype=D);done=np.zeros(n,bool);times=np.zeros(5)
    for f in (OUT/key).glob('d[0-9][0-9][0-9][0-9].npz'):
        with np.load(f) as z:
            v=z['rows'];u=v['uid'];assert not done[u].any()
            rows[u]=v;done[u]=True
            times+=[float(z[x]) for x in ('seconds','lee_seconds','rank_seconds','relay_seconds','calls')]
    return rows,done,times
def exact(key):
    path=OUT/(key+'_exact.npz')
    if path.exists():return
    start=time.perf_counter();a,h,L,p,S=arrays(key);nd,k=h.shape[0],len(L);n=len(p)
    state=pack_obs(S).astype(np.uint32)[:,None] | (np.arange(1<<k,dtype=np.uint32)[None,:]<<nd)
    cols=(pack_obs(h.toarray().T)|(pack_obs(L.T)<<nd)).astype(np.uint32)
    odds=[(1-Fraction.from_float(float(x)))/Fraction.from_float(float(x)) for x in p]
    weights=[]
    for o in odds:
        def scaled(prec):
            with localcontext() as ctx:
                ctx.prec=prec
                # Decimal.ln is correctly rounded; bound each log by its two neighbours.
                x=Decimal(o.numerator).ln();y=Decimal(o.denominator).ln()
                lo=(x.next_minus()-y.next_plus()).next_minus()*(1<<44)
                hi=(x.next_plus()-y.next_minus()).next_plus()*(1<<44)
                assert int(lo)==int(hi)
                return int(lo)
        weights.append(scaled(70))
    weights=np.array(weights,np.uint64);assert int(weights.min())>n
    num=np.array([o.numerator for o in odds],np.uint64);den=np.array([o.denominator for o in odds],np.uint64)
    groups=np.array([odds.index(i) for i in odds],np.int32)
    target=np.ascontiguousarray(state.ravel());mask=np.zeros((len(target),3),np.uint64);hw=np.zeros(len(target),np.uint8);ctrs=np.zeros(3,np.uint64)
    dll=ct.CDLL(str(coset_library()));fn=dll.cosets
    def ptr(t):return ndpointer(dtype=t,flags='C_CONTIGUOUS')
    fn.argtypes=[ct.c_int,ct.c_int,ptr('uint32'),ptr('uint64'),ptr('uint64'),ptr('uint64'),ptr('int32'),ct.c_int,ptr('uint32'),ptr('uint64'),ptr('uint8'),ptr('uint64')]
    ret=fn(nd+k,n,cols,weights,num,den,groups,len(target),target,mask,hw,ctrs);assert ret==0,ret
    # All exact products are formed from the certified witness labels as needed.
    bits=np.unpackbits(mask.view(np.uint8),axis=1,count=n,bitorder='little')
    q=(bits.astype(np.int64)@weights.astype(np.int64)).reshape(state.shape)
    # Costs <= n units above these lower sums. Only candidates within n units can exchange order.
    hw=hw.reshape(state.shape);rows,done,_=consolidated(key)
    assert done.all()
    inv=a['inv'];pub=a['pub'];puid=np.zeros(len(S),np.int32);puid[inv]=pub
    assert np.array_equal(puid[inv],pub)
    preds=np.stack([puid,rows['ls'],rows['rc']],axis=1)
    @lru_cache(maxsize=180000)
    def value(m):
        v=Fraction(1);w=int.from_bytes(m,'little')
        while w:
            bit=w&-w;v*=odds[bit.bit_length()-1];w^=bit
        return v
    ext=np.zeros(preds.shape);ranks=np.zeros(preds.shape,np.int32);dg=np.zeros(preds.shape,np.int16)
    c_cost=np.zeros(preds.shape);f_cost=c_cost.copy();cw=np.zeros_like(dg);fw=cw.copy()
    exact_gap=[[] for _ in range(3)]
    for i,(qrow,prow) in enumerate(zip(q,preds)):
        def product(j):return value(mask[i*(1<<k)+int(j)].tobytes())
        top=np.argpartition(qrow,1)[:2];threshold=max(qrow[top])+n
        cand=np.flatnonzero(qrow<=threshold)
        winners=sorted(((product(j),int(j)) for j in cand))[:2]
        wtop=np.argsort(hw[i],kind='stable')[:2]
        for d,pred in enumerate(prow):
            cc=product(pred);ff=next(v for v,j in winners if j!=pred)
            ratio=ff/cc;exact_gap[d].append(ratio);ext[i,d]=np.log(float(ratio))
            c_cost[i,d]=np.log(float(cc));f_cost[i,d]=np.log(float(ff))
            cw[i,d]=hw[i,pred];fw[i,d]=hw[i,next(j for j in wtop if j!=pred)];dg[i,d]=int(fw[i,d])-int(cw[i,d])
    for d,values in enumerate(exact_gap):
        order={x:j for j,x in enumerate(sorted(set(values)))};ranks[:,d]=[order[x] for x in values]
    np.savez(path,gap=ext,rank=ranks,C_LLR=c_cost,F_LLR=f_cost,delta_wt=dg,C_wt=cw,F_wt=fw,states=target,witness=mask,min_wt=hw)
    dump(OUT/(key+'_exact.json'),dict(estados_consultados=len(target),estados_certificados=int(ctrs[0]),candidatos=int(ctrs[1]),operaciones_producto_entero=int(ctrs[2]),segundos=time.perf_counter()-start))
