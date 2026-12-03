"""Canonical recomposition, exhaustive HGP10 DEM law and the vector certificate."""
from fractions import Fraction
from itertools import combinations
from pathlib import Path
import subprocess
import tempfile

import numpy as np
from ..core import codes
from ..core.finite_model import bitmask, dataset, surface
from ..core.island_decoder import IslandDecoder, verify_canonical_recomposition
from ..core.mlc_estable import accepts
from ..core.native import build


def joint_law(circuit):
    """Convolve the original, undecomposed Stim instructions with exact integer weights."""
    d = circuit.num_detectors
    mass = [1] + [0] * ((1 << (d + circuit.num_observables)) - 1)
    den = 1
    for inst in circuit.detector_error_model(decompose_errors=False).flattened():
        if inst.type != "error":
            continue
        col = 0
        for t in inst.targets_copy():
            if t.is_relative_detector_id():
                col ^= 1 << t.val
            elif t.is_logical_observable_id():
                col ^= 1 << (d+t.val)
        if col:
            a,b = inst.args_copy()[0].as_integer_ratio()
            mass = [(b-a)*v+a*mass[i^col] for i,v in enumerate(mass)]
            den *= b
    assert sum(mass)==den
    return mass,den


def hgp10(data):
    matrices = codes.self_hgp_matrices(np.ones((1,3),dtype=np.uint8))
    def circuit(p):
        return codes.build_self_hgp_circuit(matrices,3,p,z_detectors_only=True)
    model = codes.dem_to_data("HGP10 Z",circuit(.002))
    assert (model.num_detectors,model.num_observables,model.num_mechanisms)==(12,4,64)
    decoder = IslandDecoder(model,inner="mlc")
    count = 1 << model.num_detectors
    predicted, keep, fallback_count = [], [], 0
    for s in range(count):
        bits=((s >> np.arange(model.num_detectors)) & 1).astype(np.uint8)
        result=decoder.decode_shot(bits)
        predicted.append(bitmask(np.flatnonzero(result.obs_pred)))
        if accepts(result):
            keep.append(s)
        fallback_count+=int(bool(result.mle_fallbacks))
    assert keep==data["accepted"] and fallback_count==data["fallback_count"]
    for rate, reference in data["global"].items():
        mass,den=joint_law(circuit(float(rate)))
        total=sum(mass[s+count*k] for k in range(16) for s in keep)
        joint=total-sum(mass[s+count*predicted[s]] for s in keep)
        wrong=den-sum(mass[s+count*k] for s,k in enumerate(predicted))
        for key, value in {"P_accept":Fraction(total,den),"P_log":Fraction(wrong,den),
                           "P_fail_and_accept":Fraction(joint,den),"risk":Fraction(joint,total)}.items():
            lo,hi=map(Fraction,reference[key])
            assert lo<=value<=hi, (rate,key)
    comparisons=0
    for solvers in data["comparisons"].values():
        for rules in solvers.values():
            for result in rules.values():
                for bounds in result["cuts"].values():
                    for key,(lower,upper) in bounds.items():
                        lo,hi=map(Fraction,result["exact"][key])
                        assert Fraction(lower)<=lo<=hi<=Fraction(upper)
                        comparisons+=1
    return comparisons


def vector_recurrence(data):
    scalar, vector = data["surface_scalar"],data["surface_vector"]
    assert set(vector)=={"mlc","mle","relay","lsd","bp_lsd"} and vector==scalar
    records = sum(len(rates) for rules in vector.values() for rates in rules.values())
    assert records==44
    with tempfile.TemporaryDirectory() as work:
        exe=build(Path(__file__).with_name("recurrence_check.cpp"),work)
        lines=subprocess.check_output([str(exe)],text=True).splitlines()
    decoded=[(int(hi)<<64)+int(lo) for hi,lo in (row.split() for row in lines)]
    assert len(decoded)==15
    scale=1<<96
    # Independent exhaustive reference: neighbouring pairs conflict, parities XOR, rejections OR.
    for lane in range(3):
        exact=[Fraction(0)]*4
        for n in range(5):
            for group in combinations(range(4),n):
                if any(b==a+1 for a,b in zip(group,group[1:])):
                    continue
                parity, reject, weight = 0,False,Fraction(1)
                for e in group:
                    channel=(e+lane)%4
                    parity ^= channel & 1
                    reject |= channel>=2
                    weight *= Fraction(e+1,64)
                exact[2*reject+parity]+=weight
        got=decoded[5*lane:5*lane+5]
        assert got[:4]==[v*scale for v in exact]
        assert sum(exact)*scale<=got[4]<=sum(exact)*scale+32
    return records


def run():
    data=dataset("certification")
    report=verify_canonical_recomposition(surface(.002)[0],num_trials=32,seed=42026)
    assert report=={"tested_compatible_pairs":32,"mismatches":0}
    comparisons=hgp10(data["hgp10"])
    records=vector_recurrence(data)
    return f"32 compatible pairs x 4 solvers; HGP10 4,096 syndromes / 4 exact laws; {comparisons} HGP10 bands; {records} scalar/vector certificates"
