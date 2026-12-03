"""Prepare deterministic hardware/simulation populations, without contacting the network."""
import hashlib
import json
import time
import numpy as np
from ..stage4_hardware.sources import CACHE, CELLS, archivos, local
from .common import OUT, SEED, dump, pack_obs
import stim
from ..core import codes
from ..stage4_hardware.motor import PublishedDEM
from ..stage4_hardware.kunlun import reconstruct
def prepare(key):
    path=OUT/(key+'.npz')
    if path.exists():return
    start=time.perf_counter();pub=np.array([],dtype=np.int32);diag={}
    if key.startswith('k'):
        _,k,b,t,n,m=CELLS[key]
        pars,S,y,_=reconstruct(key)
        with np.load(CACHE/'kunlun'/key/'filas.npz') as z:
            assert np.array_equal(S,z['S']) and np.array_equal(y,z['y'])
            ids=z['ids'];pub=z['pred'].astype(np.int32)
        h=pars[f'H{b}_{t}'].tocsc();nd=h.shape[0]-k;non=np.diff(h.indptr)>0
        rawp=np.asarray(pars[f'channel_probs{b}_{t}'])
        diag['prior_columna_sin_efecto']=rawp[~non].tolist()
        diag['reproduccion_publicada']=json.loads((CACHE/'kunlun'/key/'control.json').read_bytes())
        hd=h[:nd,non].tocsc();L=h[nd:,non].toarray().astype(np.uint8);pr=rawp[non]
        assert (hd!=pars[f'Hdec{b}_{t}'].tocsc()[:,non]).nnz==0 and (~non).sum()==1
    elif key.startswith('w'):
        f=[local(x) for x in archivos(key)]
        dem=stim.DetectorErrorModel.from_file(f[5]);model=codes.dem_to_data(key,PublishedDEM(dem),decompose_errors=False)
        hd,L,pr=model.H_csc,model.obs_matrix,model.probs
        n=50000;ids=np.arange(n)
        S=np.unpackbits(np.fromfile(f[0],dtype=np.uint8).reshape(n,-1),axis=1,count=hd.shape[0],bitorder='little')
        y=np.fromfile(f[1],dtype=np.uint8);pub=np.fromfile(f[4],dtype=np.uint8).astype(np.int32)
        assert len(y)==len(pub)==n and max(y.max(),pub.max())<=1 and not model.silent_probs
    else:
        ell=6 if key.startswith('b72') else 12;rate=int(key.split('_')[-1])/1000
        circ=codes.bb_memory_circuit(ell,3,rate,z_detectors_only=True)
        model=codes.dem_to_data(key,circ);hd,L,pr=model.H_csc,model.obs_matrix,model.probs
        S,bits=circ.compile_detector_sampler(seed=SEED).sample(50000,separate_observables=True)
        y=pack_obs(bits);ids=np.arange(len(S))
        assert not model.silent_probs
        diag['circuit_sha256']=hashlib.sha256(str(circ).encode()).hexdigest()
    order=np.argsort(ids);S=np.asarray(S[order],np.uint8);y=y[order];ids=ids[order]
    if len(pub):pub=pub[order]
    U,inv=np.unique(np.packbits(S,axis=1,bitorder='little'),axis=0,return_inverse=True)
    kw={}
    if key.startswith('w'):
        import pymatching
        graph=pymatching.Matching.from_detector_error_model(dem);aux=pymatching.Matching();d=hd.shape[0]
        marked=0
        for u,v,e in graph.edges():
            mark=bool(e['fault_ids']);w=e['weight']
            if mark:
                assert v is None and e['fault_ids']=={0}
                aux.add_edge(u,d,weight=w);marked+=1
            elif v is None:aux.add_boundary_edge(u,weight=w)
            else:aux.add_edge(u,v,weight=w)
        su=np.unpackbits(U,axis=1,count=d,bitorder='little')
        mw,w=graph.decode_batch(su,return_weights=True)
        sw=np.column_stack([su,np.zeros(len(su),np.uint8)])
        _,w0=aux.decode_batch(sw,return_weights=True);sw[:,-1]=1
        _,w1=aux.decode_batch(sw,return_weights=True)
        tol=1e-4
        assert np.max(np.abs(w-np.minimum(w0,w1)))<tol
        call=np.where(mw[:,0]==0,w0,w1)
        assert np.max(np.abs(w-call))<tol
        kw=dict(mw=mw[:,0],gap=np.abs(w1-w0),w0=w0,w1=w1)
        diag.update(aristas=graph.num_edges,unarias_marcadas=marked,binarias_marcadas=0,max_diferencia_peso=float(np.max(np.abs(w-call))))
    assert np.all((pr>0)&(pr<.5)) and len(np.unique(ids))==len(ids)
    hd=hd.tocsc();hd.sort_indices()
    np.savez(path,U=U,inv=inv.ravel().astype(np.int32),y=y,idx=ids,pub=pub,L=L,p=pr,nd=hd.shape[0],ptr=hd.indptr,rows=hd.indices,**kw)
    diag.update(n=len(ids),unicos=len(U),tiempo=time.perf_counter()-start)
    dump(OUT/(key+'_origen.json'),diag)
