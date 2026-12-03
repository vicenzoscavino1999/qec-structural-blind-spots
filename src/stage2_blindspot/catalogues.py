"""Replay accepted failures, distinguish logical classes, and check the circuit-distance orbits."""
from collections import Counter
from functools import reduce
from operator import xor
from pathlib import Path
import subprocess
import tempfile

import numpy as np
from ..core import codes
from ..core.finite_model import bitmask, dataset
from ..core.island_decoder import IslandDecoder
from ..core.mlc_estable import accepts
from ..core.native import build
from . import projections


def image(values, history):
    return reduce(xor,(values[e] for e in history),0)


def orbit_check(model, reps, size):
    """Generator translations preserve the zero logical class on ker H (and hence its complement)."""
    width=size//6
    lookup={ends:i for i,ends in enumerate(model.mech_dets)}
    assert len(lookup)==model.num_mechanisms
    def translate(v,dx,dy):
        t,site=divmod(v,size)
        x,y=divmod(site,6)
        return t*size+6*((x+dx)%width)+(y+dy)%6
    def permute(ends,dx,dy):
        return lookup[tuple(sorted(translate(v,dx,dy) for v in ends))]
    covered=set()
    for anchor in reps:
        orbit={permute(model.mech_dets[anchor],x,y) for x in range(width) for y in range(6)}
        assert len(orbit)==size and not covered.intersection(orbit)
        covered.update(orbit)
    assert len(covered)==len(lookup)
    basis={}
    for edge,(ends,mark) in enumerate(zip(model.mech_dets,model.mech_obs,strict=True)):
        col=bitmask(ends)|(int(mark)<<model.num_detectors)
        other=int(model.mech_obs[permute(ends,1,0)]) | (int(model.mech_obs[permute(ends,0,1)])<<model.num_observables)
        while col:
            pivot=col.bit_length()
            if pivot not in basis:
                basis[pivot]=(col,other)
                break
            c,l=basis[pivot]
            col ^= c
            other ^= l
        if not col:
            assert other==0
    return len(basis)


def distance(exe,model,cert):
    lower,upper=cert["lower"],cert["upper"]
    assert not model.silent_probs
    masks=list(map(bitmask,model.mech_dets))
    marks=list(map(int,model.mech_obs))
    history=cert["witness"]
    assert len(set(history))==len(history)==upper and image(masks,history)==0 and image(marks,history)==cert["mark"]!=0
    records=cert["scans"][str(lower-1)]
    anchors=[a for a,_,_ in records]
    assert len(set(anchors))==32 and all(nodes>0 and cycle is None for _,nodes,cycle in records)
    assert orbit_check(model,anchors,cert["orbit"])==(150 if cert["orbit"]==36 else 294)
    lines=[f"{model.num_detectors} {len(masks)} {lower-1} {len(anchors)}"]
    lines.extend(" ".join(map(str,(label,len(ds),*ds))) for label,ds in zip(marks,model.mech_dets,strict=True))
    lines.extend(map(str,anchors))
    result=subprocess.check_output([str(exe)],input="\n".join(lines)+"\n",text=True)
    found=[list(map(int,line.split())) for line in result.splitlines()]
    # An unlimited scan of each representative must close without a nonzero logical cycle.
    assert len(found)==32 and all(row==[anchor,nodes,-1] for row,(anchor,nodes,_) in zip(found,records,strict=True))
    return masks,marks


def prediction(decoder,syndrome):
    n=decoder.dem.num_detectors
    bits=np.unpackbits(np.frombuffer(syndrome.to_bytes((n+7)//8,"little"),np.uint8),bitorder="little",count=n)
    shot=decoder.decode_shot(bits)
    assert accepts(shot) and shot.structural_zero
    return bitmask(np.flatnonzero(shot.obs_pred))


def check_bb72(data,decoder,masks,marks):
    # Any two histories of weight <=2 with equal syndrome must have the same logical mark.
    pairs={0:0}
    for i,(mask,mark) in enumerate(zip(masks,marks,strict=True)):
        assert pairs.setdefault(mask,mark)==mark
        for j in range(i):
            s,l=mask^masks[j],mark^marks[j]
            assert pairs.setdefault(s,l)==l
    syndromes=set()
    for a,b,c,key in data:
        history=(a,b,c)
        s=int(key)
        assert len(set(history))==3 and s==image(masks,history) and s not in syndromes and s not in pairs
        syndromes.add(s)
        wrong=image(marks,history)
        pred=prediction(decoder,s)
        assert wrong!=pred
        # Complete search of weight <=3: remove one label, look up every compatible pair.
        for col,label in zip(masks,marks,strict=True):
            assert pairs.get(s^col) != (pred^label)
    assert len(syndromes)==2988


def check_bb144(data,decoder,masks,marks):
    witnesses=data["bb144"]
    intervals=data["intervals"]
    assert len(witnesses)==len(intervals)==4032
    assert data["header"]==["peso","w_loc","w_global","w_ext","w_ext_fail_lo","w_ext_fail_hi","Delta_lo","Delta_hi","categorias"]
    decisions={}
    grouped=Counter()
    improved=0
    seen=set()
    dmin=data["distances"]["BB144"]["lower"]
    for i,(entry,record) in enumerate(zip(witnesses,intervals,strict=True)):
        history,key,logical,stated,wloc=entry
        j,weight,local,global_w,external,lo,hi,dlo,dhi,kind=record
        assert len(set(history))==len(history)==weight and tuple(sorted(history)) not in seen
        seen.add(tuple(sorted(history)))
        s=int(key)
        if s not in decisions:
            decisions[s]=prediction(decoder,s)
        assert (image(masks,history),image(marks,history))==(s,logical) and logical!=decisions[s]==stated
        assert i==j and local==wloc and global_w<=local and external<=lo<=hi<=weight
        assert (lo-global_w,hi-global_w)==(dlo,dhi)
        better=max(dlo,dmin-2*local)
        assert 2<=better<=dhi
        if better>dlo:
            assert (s,local,dlo,better,dhi)==(0,0,8,9,11)
            improved+=1
        grouped[tuple(record[1:])]+=1
    assert improved==8 and len(decisions)==3533
    assert grouped=={tuple(row[:-1]):row[-1] for row in data["groups"]}


def run():
    data=dataset("catalogues")
    with tempfile.TemporaryDirectory() as work:
        exe=build(Path(__file__).with_name("distance.cpp"),work)
        for name,ell in (("BB72",6),("BB144",12)):
            model=codes.dem_to_data(name,codes.bb_memory_circuit(ell,3,.002))
            record=data["distances"][name]
            assert (record["lower"],record["upper"])==((6,6) if ell==6 else (9,11))
            masks,marks=distance(exe,model,record)
            decoder=IslandDecoder(model,inner="mlc")
            if ell==6:
                check_bb72(data["bb72"],decoder,masks,marks)
            else:
                check_bb144(data,decoder,masks,marks)
    count=projections.verify()
    return f"BB72 2,988 distinct F<C; BB144 4,032 histories with Delta>=2; d_circ=6 and [9,11]; {count}/12 exact projected masses"
