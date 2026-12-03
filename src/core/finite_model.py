"""Shared input conventions for the finite DEM calculations."""
from fractions import Fraction
from functools import cache
from pathlib import Path
import gzip
import json

from . import codes

ROOT = Path(__file__).resolve().parents[2]


def dataset(name):
    with gzip.open(ROOT / "data" / (name + ".json.gz"), "rt", encoding="utf-8") as stream:
        return json.load(stream)


def rational(pair):
    """Large exact integers are hexadecimal to avoid platform decimal parsing limits."""
    a, b = pair
    return Fraction(int(a, 16), int(b, 16))


@cache
def surface(rate):
    circuit = codes.build_surface_code_circuit(7, 3, rate)
    model, selected = codes.extract_exact_observable_sector_dem("surface Z", circuit)
    raw = codes.projected_probabilities(model.dem, selected, exact=True)
    assert not any(not ends for ends, _ in raw)
    rates = [raw[(ends, (0,) if mark else ())] for ends, mark in zip(model.mech_dets, model.mech_obs, strict=True)]
    coords = circuit.get_detector_coordinates()
    return model, [coords[d] for d in selected], rates


def bitmask(indices):
    return sum(1 << int(i) for i in indices)
