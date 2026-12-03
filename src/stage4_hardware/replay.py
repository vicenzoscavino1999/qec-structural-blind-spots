"""Replay paired hardware records from packed detector bits and exact model priors."""
import argparse
from fractions import Fraction
import re
from pathlib import Path
import subprocess

import numpy as np
import stim

from ..core import codes
from ..core.extracts import array, extract
from ..core.finite_model import ROOT
from .global_ml import kunlun_global_comparison
from .motor import DT, PublishedDEM, make_decoder
from .temporal import analyze, cp, digest, verify_totals


def rows_for(cell):
    rows = np.empty(len(array(cell["rows"]["idx"])), dtype=DT)
    for name in DT.names:
        rows[name] = array(cell["rows"][name])
    return rows


def model_for(key, cell):
    dem = stim.DetectorErrorModel()
    for ends, mark, probability in cell["columns"]:
        targets = [stim.DemTarget.relative_detector_id(i) for i in ends]
        targets += [stim.DemTarget.logical_observable_id(i) for i in range(cell["no"]) if mark >> i & 1]
        dem.append("error", float.fromhex(probability), targets)
    model = codes.dem_to_data(key, PublishedDEM(dem))
    assert (model.num_detectors, model.num_observables) == (cell["nd"], cell["no"])
    return model


def check_cell(key, cell, rows):
    model = model_for(key, cell)
    packed = array(cell["syndrome"])
    defined = ~rows["fb"].astype(bool)
    assert np.all(rows["nu"][~defined] > 12) and not rows["acc"][~defined].any()
    different, inverse = np.unique(packed[defined], axis=0, return_inverse=True)
    _, decide = make_decoder(model)
    predictions = [decide(s.tobytes()) for s in np.unpackbits(different, axis=1, count=cell["nd"], bitorder="little")]
    fields = ("pred", "acc", "zero", "blind", "nz", "high", "fb", "nu", "size")
    assert np.array_equal(np.asarray(predictions)[inverse.ravel()], np.column_stack([rows[n][defined] for n in fields])), key
    if key in ("k4Z1", "k4X1"):
        syndromes = np.unpackbits(packed, axis=1, count=cell["nd"], bitorder="little")
        counts, risk = kunlun_global_comparison(model, syndromes, rows, 10776 if key == "k4Z1" else None)
        assert counts == {"k4Z1": (443, 41173), "k4X1": (573, 39750)}[key]
        if risk is not None:
            assert Fraction("0.9933205") < risk[0] <= risk[1] < Fraction("0.9933215")
    return int(defined.sum())


def from_cache(cache):
    """Check public file hashes and independent raw detector/outcome/prediction rows."""
    from . import sources, motor, kunlun
    sources.CACHE = motor.CACHE = kunlun.CACHE = Path(cache).resolve()
    hw = extract("hardware")
    for key, cell in hw["cells"].items():
        for name in sources.archivos(key):
            assert sources.filehash(sources.local(name)) == hw["validation"]["entradas"][name]["sha256"]
        model, s, y, comp, idx = motor.load_cell(key)
        raw = rows_for(cell)
        assert np.array_equal(idx, raw["idx"]) and np.array_equal(y, raw["y"]) and np.array_equal(comp, raw["comp"])
        assert np.array_equal(np.packbits(s, axis=1, bitorder="little"), array(cell["syndrome"]))
        if key.startswith("k"):
            _, s2, y2, _ = kunlun.reconstruct(key)
            assert np.array_equal(s, s2) and np.array_equal(y, y2)
        _, decide = make_decoder(model)
        for i in np.linspace(0, len(idx)-1, 32, dtype=int):
            assert tuple(decide(s[i].tobytes())) == tuple(raw[i][n] for n in DT.names[2:] if n != "comp")


def check_printed_risks(analysis):
    """The four conditional-risk tables have 60 cells, including 12 undefined ratios."""
    paper = subprocess.check_output(["pdftotext","-layout",str(ROOT/"manuscript/main.pdf"),"-"]).decode()
    numeric, undefined = 0, 0
    for number,pop,method in ((15,"con_pfail_definido","islas"),(16,"con_pfail_definido","comparador"),
                              (17,"aceptados","islas"),(18,"aceptados","comparador")):
        table = paper.split(f"Table {number-1}:",1)[1].split(f"Table {number}:",1)[0]
        lines = [s.split() for s in table.splitlines() if re.match(r"^\s*[WK]\d[XZ]\d+∗?\s+\d+/\d+\s",s)]
        assert len(lines)==15 and len({s[0] for s in lines})==15
        for fields in lines:
            label=fields[0]
            key=label[0].lower()+label[1:].rstrip("∗")
            view="confirmatorio_sin_piloto" if label.endswith("∗") else "principal"
            scope=analysis[key]["lecturas"][view]
            strata=scope["2_punto_ciego"][pop][method]
            lo,hi=strata["pfail_cero"],strata["pfail_positivo"]
            if pop=="aceptados":
                pair=scope["1_dependencia_temporal"]["aceptados"][method]
                assert (lo["k"]+hi["k"],lo["n"]+hi["n"]) == (pair["k"],pair["n"])
            expected="–"
            if lo["n"] and hi["n"] and hi["k"]:
                milli=round(Fraction(1000*lo["k"]*hi["n"],lo["n"]*hi["k"]))
                expected=f"{milli//1000}.{milli%1000:03d}"
                numeric+=1
            else:
                undefined+=1
            assert fields[-1]==expected and fields[1]==f"{lo['k']}/{lo['n']}"
    assert (numeric,undefined)==(48,12)


def run(cache=None):
    hw = extract("hardware")
    cells, selected, ndefined = {}, {}, 0
    for key, cell in hw["cells"].items():
        rows = rows_for(cell)
        meta = hw["validation"]["instancias"][key]
        assert digest(rows.tobytes()) == meta["filas_emparejadas_sha256"]
        assert digest(rows["idx"].astype("<u4").tobytes()) == meta["seleccion_sha256_indices_uint32_le"]
        views = {"principal": rows}
        if "piloto" in meta:
            keep = ~np.isin(rows["idx"], meta["piloto"]["indices_base_cero"])
            assert (~keep).sum() == meta["piloto"]["n"]
            views["confirmatorio_sin_piloto"] = rows[keep]
        for label, view in views.items():
            verify_totals(view, meta[label], key)
        cells[key] = views
        selected[key] = rows[rows["acc"].astype(bool)]
        ndefined += check_cell(key, cell, rows)
    assert sum(len(c["principal"]) for c in cells.values()) == 600109 and ndefined == 397920
    actual = analyze(cells, hw["validation"])
    assert actual == hw["temporal"]["instancias"], "Temporal bootstrap, exact sizes, CP or retention curves"
    check_printed_risks(actual)
    for view in (v for family in actual.values() for v in family["lecturas"].values()):
        for risk in view["1_dependencia_temporal"].values():
            if isinstance(risk, dict) and "b" in risk:
                assert risk["b"]-risk["c"] == risk["islas"]["k"]-risk["comparador"]["k"]
    willow = np.concatenate([rows for key, rows in selected.items() if key.startswith("w")])
    errors = willow["y"] != willow["pred"]
    assert f"{100*willow['zero'][errors].mean():.1f}" == "95.6"
    keys = ("w3Z10", "w5Z10", "w7Z10")
    assert [f"{100*len(selected[k])/len(cells[k]['principal']):.2f}" for k in keys] == ["38.94", "20.24", "5.10"]
    last = selected["w7Z10"]
    assert len(last) == 102 and np.array_equal(last["pred"], last["y"]) and f"{100*cp(0,102)[1]:.3f}" == "3.552"
    if cache:
        from_cache(cache)
    return "600109 paired rows, 15 readings, 397920 integer posteriors, 0 disagreements; full Kunlun ML 443/41173 and 573/39750"


def rebuild(legacy_python):
    """Reconstruct the two published comparators in isolated interpreter processes."""
    from .sources import preparar, CELLS, CACHE
    from .motor import load_cell
    hw = extract("hardware")
    fetched = preparar()
    assert {k:v["sha256"] for k,v in fetched.items()} == {k:v["sha256"] for k,v in hw["validation"]["entradas"].items()}
    for key in CELLS:
        if key.startswith("k"):
            subprocess.run([legacy_python, "-B", "-m", "src.stage4_hardware.kunlun", key], check=True)
        model, s, y, comp, idx = load_cell(key)
        _, decide = make_decoder(model)
        rows = np.empty(len(y), dtype=DT)
        for i, syndrome in enumerate(s):
            pred, *flags = decide(syndrome.tobytes())
            rows[i] = (idx[i], y[i], pred, comp[i], *flags)
        assert digest(rows.tobytes()) == hw["validation"]["instancias"][key]["filas_emparejadas_sha256"], key
        print(key, len(rows), "matched", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--legacy-python", required=True, help="Python with ldpc==0.1.53, NumPy and SciPy")
    rebuild(parser.parse_args().legacy_python)
