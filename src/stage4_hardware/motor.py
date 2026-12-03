"""Decode canonical islands with the frozen project entry points. Checkpoint complete batches."""
from functools import lru_cache
import json
import math
import numpy as np
import stim
from ..core import codes
from ..core import island_decoder as idc
from .sources import CACHE,CELLS,archivos,indices,local
from .kunlun import read_numeric

DT=np.dtype([('idx','<u4'),('y','u1'),('pred','u1'),('comp','u1'),('acc','u1'),('zero','u1'),
            ('blind','u1'),('nz','u1'),('high','u1'),('fb','u1'),('nu','<u2'),('size','<u2')])
def mask(x):return sum(1<<int(i) for i in np.flatnonzero(x))
class PublishedDEM:
    def __init__(self,dem):self.dem=dem
    def detector_error_model(self,*,decompose_errors,ignore_decomposition_failures):
        assert not decompose_errors
        return self.dem
def load_cell(key):
    fam,k,b,t,n,m=CELLS[key]
    paths=[local(x) for x in archivos(key)];ids=indices(key)
    if fam=='willow':
        events,truth,metadata,circuit,baseline,demfile=paths
        c=stim.Circuit.from_file(circuit);dem=stim.DetectorErrorModel.from_file(demfile)
        meta=json.loads(metadata.read_bytes())
        assert (n,k,b,t)==tuple(meta[a] for a in ('shots','distance','basis','rounds'))
        assert (dem.num_detectors,dem.num_observables)==(c.num_detectors,1)
        def read(path,width):
            packed=np.fromfile(path,dtype=np.uint8).reshape(n,(width+7)//8)
            return np.unpackbits(packed[ids],axis=1,count=width,bitorder='little')
        S=read(events,c.num_detectors);y=read(truth,1).ravel();r=read(baseline,1).ravel()
    else:
        c=None;dem=stim.DetectorErrorModel()
        pars=read_numeric(paths[0]);h=pars[f'H{b}_{t}'].tocsc();d=pars[f'Hdec{b}_{t}']
        nd=d.shape[0]
        assert (h.tocsr()[:nd]!=d).nnz==0 and h.shape[0]-nd==k
        omitted=0; sig={}
        for j,p in enumerate(pars[f'channel_probs{b}_{t}']):
            rr=sorted(map(int,h.indices[h.indptr[j]:h.indptr[j+1]]))
            if not rr:omitted+=1;continue
            ds=tuple(x for x in rr if x<nd);obs=tuple(x-nd for x in rr if x>=nd)
            assert ds and (ds,obs) not in sig and 0<p<1
            sig[ds,obs]=p
            dem.append('error',float(p),[stim.DemTarget.relative_detector_id(dj) for dj in ds]+[stim.DemTarget.logical_observable_id(jj) for jj in obs])
        assert omitted==1 and (dem.num_detectors,dem.num_observables)==(nd,k)
        with np.load(CACHE/'kunlun'/key/'filas.npz',allow_pickle=False) as z:
            S=z['S'];y=z['y'];r=z['pred'];assert np.array_equal(ids,z['ids'])
    model=codes.dem_to_data(key,PublishedDEM(dem),decompose_errors=False)
    model.circuit=c
    assert not model.silent_probs and S.shape==(m,model.num_detectors) and len(y)==len(r)==m
    if fam=='kunlun':
        assert model.num_mechanisms==len(sig)
        for ds,obs,p in zip(model.mech_dets,model.mech_obs,model.probs):
            assert p==sig[ds,tuple(j for j in range(k) if (int(obs)>>j)&1)]
    return model,S,y,r,ids
def make_decoder(model):
    dec=idc.IslandDecoder(model,inner='mlc')
    empty=np.zeros(model.num_detectors,dtype=np.uint8)
    cols=dec.growth.mech_bitmask; nd=model.num_detectors
    @lru_cache(maxsize=1800)
    def ranks(mechs):
        basis={}
        for e in mechs:idc._insert_basis(cols[e],basis)
        nu=len(mechs)-len(basis)
        if nu>12:return nu,False
        aug={}
        for e in mechs:idc._insert_basis(cols[e]|(int(model.mech_obs[e])<<nd),aug)
        return nu,len(aug)==len(basis)
    @lru_cache(maxsize=5000)
    def local_result(ds,mechs,lit):
        isl=idc.Island(ds,mechs,lit,0)
        v=dec.decode_shot(empty,([isl],0))
        nu,structural=ranks(mechs)
        within = False
        if not v.mle_fallbacks:
            exact = v.max_post_fail_exact
            assert exact is not None and (exact == 0) == structural
            within = 1000 * exact.numerator <= exact.denominator
            assert (v.max_post_fail <= 0.001) == within and (v.max_post_fail == 0) == (exact == 0)
        return mask(v.obs_pred),float(v.max_post_fail),v.mle_fallbacks,nu,structural,within
    @lru_cache(maxsize=16000)
    def decision(raw):
        syndrome=np.frombuffer(raw,np.uint8)
        islands,_=dec.growth.grow(syndrome)
        pred=0;pf=0.;fb=0;nu=0;size=0;structural=True;high=False;within=True
        for isl in islands:
            y,p,fall,n,blind,allowed=local_result(isl.dets,isl.mechs,isl.syn_mask)
            pred^=y;fb+=fall;nu=max(nu,n);size=max(size,len(isl.dets));structural &= blind
            if math.isnan(p):pf=float('nan')
            elif not math.isnan(pf):pf=max(pf,p)
            high|=p>0.001
            within &= allowed
        acc=not fb and within
        assert acc == (not fb and pf <= 0.001)
        assert not acc or nu<=12
        return pred,acc,pf==0,acc and structural,bool(islands),high,bool(fb),nu,size
    return dec,decision
