"""Load the deterministic cluster-merge extension only inside a replay process."""
import importlib.util
import math
import os
from functools import lru_cache
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from ..core.native import build
from .common import OUT


def ordered_file():
    return OUT/"native"/("_bplsd_decoder.pyd" if os.name=="nt" else "_bplsd_decoder.so")


@lru_cache(maxsize=1)
def ordered_class():
    path = ordered_file()
    if not path.is_file():
        raise RuntimeError("Build the ordered ldpc extension with the raw replay entry point.")
    spec = importlib.util.spec_from_file_location("ordered._bplsd_decoder",path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.BpLsdDecoder


def lee_score(model, stats, total_llr):
    masses = [math.fsum(float(model.llrs[i]) for i in sorted(c["final_bits"]))
              for c in stats["individual_cluster_stats"].values() if c["active"]]
    if not masses:
        raise ValueError("Nonzero syndrome has no active LSD cluster")
    return math.hypot(*sorted(masses))/total_llr


def coset_library():
    target = OUT/"native"/("cosets.dll" if os.name=="nt" else "cosets.so")
    if not target.is_file():
        target.parent.mkdir(parents=True,exist_ok=True)
        with TemporaryDirectory() as directory:
            library = build(Path(__file__).with_name("cosets.cpp"),directory,shared=True)
            shutil.copyfile(library,target)
    return target
