"""Paired selection with common ties, acquisition blocks and exact discordance tests."""
import numpy as np
from functools import lru_cache
from scipy.stats import beta,binomtest
from scipy.special import gammaln
import math
@lru_cache(maxsize=50000)
def cp(k,n):
    if not n:return None
    return [float(beta.ppf(.025,k,n-k+1)) if k else 0.,float(beta.ppf(.975,k+1,n-k)) if k<n else 1.]
def ratio(k,j):
    return k/j if j else ('+inf' if k else None)
def interval(v):
    v=np.asarray(v);good=~np.isnan(v);v=v[good]
    if not len(v):return None
    z=np.quantile(v,[.025,.975],method='inverted_cdf')
    return [float(x) if np.isfinite(x) else ('+inf' if x>0 else '-inf') for x in z]
def div(a,b):
    with np.errstate(divide='ignore',invalid='ignore'):return a/b
@lru_cache(maxsize=20000)
def mcnemar(b,c):
    n=b+c
    p=float(binomtest(b,n,.5).pvalue) if n else 1.
    if p:return p
    k=min(b,c);base=gammaln(n+1)-gammaln(k+1)-gammaln(n-k+1)-n*math.log(2)
    term=total=1.
    for i in range(k,0,-1):
        term*=i/(n-i+1);total+=term
        if term<1e-17*total:break
    lg=(base+math.log(2*total))/math.log(10);ex=math.floor(lg)
    return f'{10**(lg-ex):.12g}e{ex}'
def blind(mask,fail,rb,zero):
    f=mask&fail;den=int(f.sum());z=int((f&rb&zero).sum());nz=int((f&rb&~zero).sum());b=z+nz
    return dict(n=int(mask.sum()),fallos=den,ciegos=b,s_cero=z,s_no_cero=nz,ambiguos=den-b,fraccion=b/den if den else None,IC95_CP=cp(b,den))
def permutations(r,g,tie):
    return {'Lee':np.lexsort((tie,r['lee'])),'BP':np.lexsort((tie,~r['bp'])),
            'G':np.lexsort((tie,-np.asarray(g,dtype=float))),'Hibrido':np.lexsort((tie,r['lee'],-np.asarray(g,dtype=float)))}
def kmask(n,ind,k):
    m=np.zeros(n,bool);m[ind[:k]]=True;return m
def tol_count(n,q):return (q*n+50)//100
