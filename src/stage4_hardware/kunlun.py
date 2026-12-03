"""Reconstruct Kunlun measurements and reproduce the release's BP+OSD baseline."""
import io
import pickle
import sys
import time
from .sources import CACHE,CELLS,archivos,indices,local,atomic,save

class NumericPickle(pickle.Unpickler):
    def find_class(self,m,n):
        allowed={('numpy.core.multiarray','_reconstruct'),('numpy','ndarray'),('numpy','dtype'),
                 ('numpy.core.multiarray','scalar'),('scipy.sparse._coo','coo_matrix')}
        if (m,n) not in allowed:raise ValueError((m,n))
        return super().find_class(m,n)
def read_numeric(p):
    with p.open('rb') as f:return NumericPickle(f).load()
def reconstruct(key):
    import numpy as np
    from scipy.io import loadmat
    _,k,b,t,n,m=CELLS[key]
    model,ref,raw=[local(p) for p in archivos(key)]
    pars=read_numeric(model); data=read_numeric(raw); mat=loadmat(ref,simplify_cells=True)
    h=pars['h'+b.lower()].astype(np.uint8); l=pars['l'+b.lower()].astype(np.uint8)
    names=[f'q_{s}{i}' for s in 'LR' for i in range(9)]
    check_ids={(4,'Z'):[0,1,2,5,6,7,8],(4,'X'):[0,1,3,4,5,6,7],
               (6,'Z'):[0,1,2,6,7,8],(6,'X'):[0,1,3,4,6,7]}[k,b]
    checks=[f'q_{b}{i}' for i in check_ids]
    assert data['cycle_num']==t and mat['num_cycles']==t
    events=mat['dict_cycle_'+b.lower()+'_devents']
    assert len(events['cycle_1'])==n and mat.get('num_instance_'+b.lower(),n)==n
    def binary(x):
        a=np.asarray(x)
        if not ((a==0)|(a==1)).all():raise ValueError('Non-binary retained measurement')
        return a.astype(np.uint8)
    synd=[];truth=[];off=0
    for group,initial in enumerate(data['random_initial_state']):
        assert sorted(initial,key=lambda name:name[2:])==names
        x0=binary([initial[name] for name in names])
        xf=binary(np.column_stack([data['final_cycle_states'][name][group] for name in names]))
        obs=((xf@l.T)&1)^((l@x0)&1)
        assert np.array_equal(obs,((xf^x0)@l.T)&1)
        truth.append(obs@np.array([1<<j for j in range(k)],np.int64))
        prev_parity=(h@x0)&1;prev_meas=None; blocks=[]
        for j in range(1,t+1):
            frame='cycle_'+str(j)
            anc=binary(np.column_stack([data['states'][frame][name][group] for name in checks]))
            parity=anc if j==1 else anc^prev_meas
            ev=parity^prev_parity
            assert np.array_equal(ev,events[frame][off:off+len(xf)])
            blocks.append(ev);prev_parity=parity;prev_meas=anc
        last=((xf@h.T)&1)^prev_parity
        assert np.array_equal(last,events['final'][off:off+len(xf)])
        synd.append(np.column_stack(blocks+[last]));off+=len(xf)
    assert off==n
    ids=indices(key)
    return pars,np.vstack(synd)[ids],np.concatenate(truth)[ids].astype(np.uint8),mat
def baseline(key):
    # Keep ldpc 0.1.53 apart from the project's ldpc 2.x (used by IslandDecoder).
    # Run this module in the separately installed author environment.
    from ldpc import bposd_decoder
    import ldpc, importlib.metadata as md
    import numpy as np
    assert md.version('ldpc')=='0.1.53'
    start=time.time()
    _,k,b,t,n,m=CELLS[key]; pars,S,y,mat=reconstruct(key)
    h=pars[f'H{b}_{t}'].tocsc(); d=pars[f'Hdec{b}_{t}']; p=pars[f'channel_probs{b}_{t}']
    assert (h.tocsr()[:d.shape[0]]!=d).nnz==0 and h.shape[0]==d.shape[0]+k
    dec=bposd_decoder(d,channel_probs=p,max_iter=10000,bp_method='ms',ms_scaling_factor=0,osd_method='osd_cs',osd_order=7)
    def solve(s):
        dec.decode(s)
        v=np.asarray(h@dec.osdw_decoding).ravel()%2
        if not np.array_equal(v[:len(s)],s):raise ValueError('BP+OSD returned a correction outside the syndrome')
        return sum(int(a)<<j for j,a in enumerate(v[-k:]))
    uniq,inv=np.unique(S,axis=0,return_inverse=True); distinct=np.fromiter((solve(s) for s in uniq),np.uint8,count=len(uniq))
    pred=distinct[inv.reshape(-1)]
    assert all(solve(S[i])==pred[i] for i in np.linspace(0,len(S)-1,min(len(S),32),dtype=int))
    failures=int(np.count_nonzero(pred!=y))
    published=int(round(float(mat['logical_error_probability'])*n))
    published_bits=np.rint(np.asarray(mat['logical_error_probability_per_qubit'])*n).astype(int).ravel().tolist()
    bit_errors=[int(np.count_nonzero((pred^y)&(1<<j))) for j in range(k)]
    stage=CACHE/'kunlun'/key
    buf=io.BytesIO();np.savez(buf,S=S,y=y,pred=pred,ids=indices(key));atomic(stage/'filas.npz',buf.getvalue())
    save(stage/'control.json',dict(filas_con_sindrome_cotejado=n,filas_emparejadas=m,sindromes_distintos=len(uniq),
          parametros='ldpc 0.1.53, min-sum escala 0, OSD-CS 7, máximo 10000, matriz y channel_probs publicados',
          version=md.version('ldpc'),BP_fallos=failures,publicado_fallos_archivo=published,BP_fallos_por_logico=bit_errors,
          publicado_fallos_por_logico_archivo=published_bits,coincide_censo=(failures==published and bit_errors==published_bits) if n==m else None,segundos=time.time()-start))
    print(key,'BP+OSD',m,'published',published,'observed',failures,'s',round(time.time()-start,2),flush=True)
if __name__=='__main__':
    baseline(sys.argv[1])
