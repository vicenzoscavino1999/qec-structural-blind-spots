"""Independently regenerate all synthetic syndromes and outcomes from the released priors."""
from hashlib import sha256

import numpy as np
from scipy import sparse
import stim

from ..core.extracts import array, extract


def run():
    data = extract("dem_control")
    n, seed = data["synthetic_shots_per_model"],data["seed"]
    assert (n,seed) == (50000,2026120203)
    for key, model in data["models"].items():
        meta = data["cells"][key]["model"]
        if "stim" in model:
            dem = stim.DetectorErrorModel(model["stim"])
            s,y,_ = dem.compile_sampler(seed=seed).sample(shots=n)
        else:
            cols = model["columns"]
            h = sparse.csc_matrix((np.ones(sum(map(len,cols)),np.uint8),
                                    [r for col in cols for r in col],
                                    np.cumsum([0]+list(map(len,cols)))),shape=(model["nrows"],len(cols)))
            x = (np.random.default_rng(seed).random((n,len(cols))) < array(model["p"])).astype(np.uint8)
            joint = (h@x.T).T & 1
            s,y = joint[:,:model["nd"]],joint[:,model["nd"]:]
        packed = np.packbits(s,axis=1,bitorder="little")
        y = np.packbits(y,axis=1,bitorder="little")
        assert sha256(packed.tobytes()).hexdigest() == meta["syndromes_sha256"],key
        assert sha256(y.tobytes()).hexdigest() == meta["logical_outcomes_sha256"],key
        for pop in ("hardware","DEM"):
            d = data["cells"][key][pop]["BP+LSD"]
            assert d["lee"]["k"]-d["gap"]["k"] == d["b"]-d["c"]
            assert d["lee"]["n"] == d["gap"]["n"] and d["RR"] == d["lee"]["k"]/d["gap"]["k"]
    return n*len(data["models"])
