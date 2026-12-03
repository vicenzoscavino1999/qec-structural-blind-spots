"""Rebuild the original row populations and compare freshly decoded ranks to the extracts."""
import argparse
import os
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from ..core.extracts import array, extract
from ..core.finite_model import ROOT
from . import bb_model, bb_probe
from .build_ordered import build
from .common import OUT
from .cosets import consolidated, exact
from .decoding import decode, setup
from .ordered import coset_library, ordered_file
from .prepare import prepare
from .probe import probe
from .control_dem import run as synthetic


def dense_rank(values):
    return np.unique(values,return_inverse=True)[1].ravel()


def check_union_supports(key):
    """Match the native decoder's active union and correction to each signed witness."""
    proofs = extract("paper_inputs")["unanimous_unions"][key]
    model = setup(key)
    for packed, (support, correction) in proofs.items():
        bits = np.frombuffer(bytes.fromhex(packed), dtype=np.uint8)
        syndrome = np.unpackbits(bits, bitorder="little")[:model.h.shape[0]]
        if not syndrome.any():
            assert support == correction == []
            continue
        chosen = np.flatnonzero(model.ls.decode(syndrome)).tolist()
        clusters = model.ls.statistics["individual_cluster_stats"].values()
        union = sorted({e for cluster in clusters if cluster["active"] for e in cluster["final_bits"]})
        assert union == support and chosen == correction, (key, packed)


def rebuild_cell(key, pool, sources, d):
    prepare(key)
    cell = d["cells"][key]
    prefix = "piloto_desplegables/trabajo/"+key+"/"
    chunks = sorted(int(Path(f).stem[1:]) for f in sources if f.startswith(prefix+"d") and f.endswith(".npz"))
    assert chunks
    list(pool.map(decode,[(key,i) for i in chunks]))
    if key.startswith("k"):
        exact(key)
    with np.load(OUT/(key+".npz")) as raw:
        rows,done,_ = consolidated(key)
        pos = array(cell["position"]) if cell["position"] is not None else np.arange(len(raw["y"]))
        inv = raw["inv"][pos]
        assert done[inv].all() and np.array_equal(raw["y"][pos],array(cell["y"]))
        assert np.array_equal(dense_rank(rows["lee"][inv]),array(cell["lee"]))
        for field in ("bp","blind"):
            assert np.array_equal(rows[field][inv],array(cell[field]))
        predictors = {"BP+LSD":rows["ls"][inv],"Relay-BP":rows["rc"][inv]}
        if key.startswith("w"):
            predictors.update({"Google-RL":raw["pub"][pos],"PyMatching":raw["mw"][inv]})
            unit=d["pilot"]["celdas"][key]["brecha"]["unidad"]
            weights=np.stack((raw["w0"],raw["w1"]))/unit
            assert np.max(np.abs(weights-np.rint(weights)))<1e-4
            gaps=[abs(np.diff(np.rint(weights),axis=0)[0])[inv]]
        elif key.startswith("k"):
            predictors["OSD-CS7"]=raw["pub"][pos]
            with np.load(OUT/(key+"_exact.npz")) as cert:
                gaps=cert["rank"][inv].T
        else:
            chosen=d["pilot"]["celdas"][key]["brecha"]["lotes_incluidos"]
            list(pool.map(probe,[(key,i) for i in chosen]))
            positions,scores=[],[]
            for i in chosen:
                with np.load(OUT/key/f"g{i:04}.npz") as z:
                    positions.extend(z["idx"])
                    scores.extend(z["g"])
            order=np.argsort(raw["idx"][positions])
            assert np.array_equal(np.asarray(positions)[order],pos)
            gaps=np.asarray(scores)[order].T
        for name,stored in cell["pred"].items():
            assert np.array_equal(predictors[name],array(stored)),(key,name)
        for fresh,stored in zip(gaps,cell["gap"],strict=True):
            assert np.array_equal(dense_rank(fresh),array(stored)),key
    if key.startswith(("w", "k")):
        check_union_supports(key)
    print(key,len(pos),"matched predictions, Lee ranks, gaps and ties",flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers",type=int,default=4)
    parser.add_argument("--sdist",type=Path,help="Optional verified ldpc 2.4.1 source archive")
    parser.add_argument("--cell",action="append",help="Rebuild only the named cell(s)")
    parser.add_argument("--synthetic",action="store_true",help="Also rerun the five matched DEM samples")
    parser.add_argument("--bb144",action="store_true",help="Also rerun the 4440-row BB144 forced search")
    args=parser.parse_args()
    if not __debug__ or args.workers<1:
        parser.error("Use Python without -O and a positive worker count.")
    for name in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","RAYON_NUM_THREADS","NUMEXPR_NUM_THREADS"):
        os.environ[name]="1"
    OUT.mkdir(parents=True,exist_ok=True)
    if not ordered_file().is_file():
        build(ordered_file().parent,args.sdist)
    coset_library()
    d=extract("deployable")
    keys=list(d["cells"]) if args.cell is None else list(dict.fromkeys(args.cell))
    if args.synthetic:
        keys=list(dict.fromkeys([*keys,"w3Z10","w5Z10","w7Z10","k4Z1","k6Z1"]))
    if any(key not in d["cells"] for key in keys):
        parser.error("Unknown transfer cell")
    sources=json.loads((ROOT/"data/manifest.json").read_bytes())["deployable.json.gz"]["sources"]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for key in keys:
            rebuild_cell(key,pool,sources,d)
        if args.bb144:
            bb_model.inputs("main",.0055,6144,bb_model.seed("principal"))
            list(pool.map(bb_probe.segment,[("main",i,i+12,(30,)) for i in range(0,4440,12)]))
            got=bb_probe.gather("main")
            ref=d["bb144"]
            for field in ("id","y","ls","rc","lee","bp","blind","zero","wls","wr","rv","rs","iters"):
                assert np.array_equal(got["rows"][field],array(ref[field])),field
            assert np.array_equal(got["g"][0],array(ref["g"]))
            print("BB144 4440 forced gaps per predictor matched. New timings are in the work directory.",flush=True)
    if args.synthetic:
        with TemporaryDirectory() as tmp:
            synthetic(Path(tmp),args.workers)


if __name__=="__main__":
    main()
