"""Reconstruct matched masks, their exclusive rows, and feasible interior explanations."""
from collections import defaultdict
from functools import lru_cache
from decimal import Decimal, localcontext
import hashlib
import numpy as np

from ..core.extracts import array, extract
from .statistics import exact_tail


def seed(key):
    return int.from_bytes(hashlib.blake2s(("20261202/"+key).encode(),digest_size=4).digest(),"little")


def mask(order, count):
    a = np.zeros(len(order),bool)
    a[order[:count]] = True
    return a


def retained(n,q):
    return (n*q+50)//100


def exclusive(left,right,fail,reference):
    b,c = (int((m & fail).sum()) for m in (left & ~right,right & ~left))
    m = int((left & ~right).sum())
    assert (right & ~left).sum() == m and (b,c) == (reference["b"],reference["c"])
    return m,b,c


def rank(columns):
    basis = {}
    for x in columns:
        while x:
            j = x.bit_length()
            if j not in basis:
                basis[j] = x
                break
            x ^= basis[j]
    return len(basis)


def interior_count(cell, matching, packed):
    geo = cell["geometry"]
    ids = array(geo["uid"])
    assert len(ids) == len(matching)
    cols = [sum(1 << d for d in ends) for ends in geo["detectors"]]
    nd = max(x.bit_length() for x in cols)
    marks = geo["marks"]
    unique, first, inv = np.unique(ids, return_index=True, return_inverse=True)
    assert np.array_equal(matching[first][inv.ravel()], matching)
    assert np.array_equal(packed[first][inv.ravel()],packed)
    assert {str(i) for i in unique} == set(geo["proofs"])
    for i,label,observed in zip(unique,matching[first],packed[first],strict=True):
        syn, inside, correction = geo["proofs"][str(i)]
        assert set(correction) <= set(inside)
        assert rank(cols[e] for e in inside) == rank(cols[e] | (marks[e]<<nd) for e in inside)
        syndrome = observable = 0
        for e in correction:
            syndrome ^= cols[e]
            observable ^= marks[e]
        assert observable == label and syndrome == sum(1<<v for v in syn)
        assert syndrome == int.from_bytes(observed.tobytes(),"little")
    return len(ids)


@lru_cache(maxsize=1)
def calculate():
    d = extract("deployable")
    groups, interior, denominator = defaultdict(list), defaultdict(int), defaultdict(int)
    for key,cell in d["cells"].items():
        report = d["pilot"]["celdas"][key]
        y,lee = array(cell["y"]),array(cell["lee"])
        positions = array(cell["position"]) if cell["position"] is not None else slice(None)
        ties = np.random.default_rng(seed("empates/"+key)).permutation(cell["n"])[positions]
        order = np.lexsort((ties,lee))
        bp,blind = (array(cell[k]).astype(bool) for k in ("bp","blind"))
        for j,(name,encoded) in enumerate(cell["pred"].items()):
            fail = array(encoded) != y
            gap = array(cell["gap"][min(j,len(cell["gap"])-1)]).astype(np.int64)
            ordg = np.lexsort((ties,-gap))
            for q, entry in report["decodificadores"][name]["curvas"].items():
                k = retained(len(y),int(q)) if q != "BP_nativo" else int(bp.sum())
                a,b = mask(order,k), mask(ordg,k)
                for label,m in (("Lee",a),("G",b)):
                    stats = entry["riesgos"][label]
                    assert (int((fail&m).sum()),k) == (stats["k"],stats["n"]), (key,name,q,label)
                triple = exclusive(a,b,fail,entry["pares"]["Lee/G"])
                if not j and q == "90" and (key[0] in "wk" or key == "b72_4"):
                    family = {"k":"Kunlun","w":"Willow","b":"BB72"}[key[0]]
                    groups[family].append(triple)
                    if key[0] != "b":
                        unanim = a & fail & blind
                        denominator[family] += int(unanim.sum())
                        hits = unanim & (array(cell["pred"]["BP+LSD"]) == y)
                        if key == "w7Z10":
                            packed = array(d["willow_long_events"])
                            from ..stage4_hardware.sources import archivos
                            source = extract("hardware")["validation"]["entradas"][archivos(key)[0]]["sha256"]
                            assert hashlib.sha256(packed.tobytes()).hexdigest()==source
                        else:
                            hw = extract("hardware")["cells"][key]
                            packed = array(hw["syndrome"])[np.argsort(array(hw["rows"]["idx"]))]
                        interior[family] += interior_count(cell,y[hits],packed[hits])
                if key == "w3X10" and q == "80" and j < 2:
                    ratio = (fail&a).sum()/(fail&b).sum()
                    assert f"{ratio:.3f}" == {"PyMatching":"1.061","Google-RL":"0.890"}[name]
            if key == "w3X10" and not j:
                populations = np.bincount(gap)
                assert (len(populations),populations.max(),populations[gap[ordg[24999]]]) == (693,9172,2841)
    assert dict(interior) == {"Willow":1271,"Kunlun":5622}
    assert dict(denominator) == {"Willow":6152,"Kunlun":51967}
    bb = d["bb144"]
    rows = {k:array(v) for k,v in bb.items() if isinstance(v,dict)}
    assert np.array_equal(rows["id"],np.arange(4440))
    ties, y = rows["ties"], rows["y"]
    n = len(y)
    order = np.lexsort((ties,rows["lee"]))
    direct, k = retained(n,80),retained(n,90)
    band = order[direct:]
    assert len(band) == 888
    times = {}
    for j,(key,name) in enumerate((("ls","BP+LSD"),("rc","Relay-BP"))):
        scores = rows["g"][:,j]
        fail = rows[key] != y
        a,b = mask(order,k),mask(np.lexsort((ties,-scores)),k)
        staged = mask(order,direct)
        within = np.lexsort((ties[band],-scores[band]))
        staged[band[within[:k-direct]]] = True
        pr = d["second"]["BB144"]["estadisticas"][name]["curvas"]["90"]
        old = d["second"]["pareto"]["BB144/"+name]["retenciones"]["90"]["bandas"]["20"]
        groups[name] = [exclusive(a,b,fail,pr["pares"]["Lee/G"])]
        groups["band/"+name] = [exclusive(a,staged,fail,old["Lee_sobre_dos_etapas"])]
        assert staged.sum() == k and (staged&fail).sum() == old["riesgo"]["k"]
        base = rows["tlee"].sum()+(rows["trelay"].sum() if key=="rc" else 0.)
        probe = rows["per"][:,j]
        ms, full = 1000*(base+probe[band].sum())/n, 1000*(base+probe.sum())/n
        times[name] = dict(full_ms=full,band_ms=ms,speed=full/ms)
    return dict(groups),dict(interior),times


def log_tail(rows):
    p = exact_tail(tuple(rows))
    with localcontext() as ctx:
        ctx.prec = 40
        return float((Decimal(p.numerator)/Decimal(p.denominator)).ln())


def earlier_comparisons(_report=None):
    groups,interior,_ = calculate()
    return {k:log_tail(groups[k]) for k in ("Willow","Kunlun","BB72")},interior


def bb144_comparisons(_report=None):
    groups,_,times = calculate()
    keys = ("BP+LSD","Relay-BP")
    return ({k:log_tail(groups[k]) for k in keys},
            {k:{**times[k],"log_p":log_tail(groups["band/"+k])} for k in keys})
