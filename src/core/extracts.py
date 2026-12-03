"""Read typed numerical columns from the portable, hash-anchored extracts."""
import base64
import gzip
import json
from hashlib import sha256
from functools import lru_cache

import numpy as np

from .finite_model import ROOT

MANIFEST_SHA256 = "c8063794a0cd6958a3765ac155944264503652eaac1ed81273e6ec21e026a6dd"


@lru_cache(maxsize=1)
def input_manifest():
    raw = (ROOT/"data/manifest.json").read_bytes()
    assert sha256(raw).hexdigest() == MANIFEST_SHA256, "Input manifest digest"
    return json.loads(raw)


@lru_cache(maxsize=4)
def extract(name):
    filename = name+".json.gz"
    record = input_manifest()[filename]
    raw = (ROOT/"data"/filename).read_bytes()
    assert sha256(raw).hexdigest() == record["sha256"], filename
    return json.loads(gzip.decompress(raw))


def array(field):
    raw = base64.b64decode(field["bytes"], validate=True)
    dtype = np.dtype(field["dtype"])
    assert dtype.kind in "biuf" and not dtype.hasobject
    return np.frombuffer(raw, dtype=dtype).reshape(field["shape"])
