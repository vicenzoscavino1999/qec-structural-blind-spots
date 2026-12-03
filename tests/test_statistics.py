"""Independent checks on conditional inference, costs, and measured per-row timings."""
from fractions import Fraction
from itertools import combinations
from functools import reduce
from math import comb, isclose, log, prod
from operator import xor
import math
import unittest

import networkx as nx
import numpy as np
from scipy.special import logsumexp
from scipy.stats import hypergeom

from src.core.extracts import array, extract
from src.stage5_deployable.comparisons import calculate
from src.stage5_deployable.statistics import exact_tail

def conditional_log_p(strata):
    """Two symmetric tails of the convolution of fixed-margin hypergeometrics.

    Given the masks and the total exclusive errors in each file, their locations
    are exchangeable within that file under this null. Files are independent.
    Work in log probability to keep even extremely small hardware tails.
    """
    left = sum(b for _, b, _ in strata)
    right = sum(c for _, _, c in strata)
    cutoff = min(left, right) - sum(max(0, b+c-m) for m, b, c in strata)
    assert cutoff >= 0
    state = np.array([0.0])
    for m, b, c in strata:
        if not m:
            continue
        t = b + c
        lo, hi = max(0, t-m), min(m, t)
        coefficients = hypergeom.logpmf(np.arange(lo, min(hi, lo+cutoff)+1), 2*m, m, t)
        merged = np.full(min(cutoff+1, len(state)+len(coefficients)-1), -np.inf)
        for j, log_prob in enumerate(coefficients):
            end = min(len(merged), j+len(state))
            merged[j:end] = np.logaddexp(merged[j:end], state[:end-j] + log_prob)
        state = merged
    return min(0.0, math.log(2) + float(logsumexp(state)))


def kunlun_witness():
    data = extract("deployable")
    geo = data["cells"]["k4Z1"]["geometry"]
    w = data["witnesses"]["kunlun"]
    detectors = [sum(1<<d for d in ds) for ds in geo["detectors"]]
    marks = geo["marks"]
    inside = set(w["inside"])
    target,predicted,measured = (w[n] for n in ("target","pred","y"))
    assert (target,predicted,measured) == (7456,4,10)
    odds = [(1-p)/p for p in (Fraction(float.fromhex(s)) for s in w["p"])]
    histories = []
    for weight in range(1, 4):
        for labels in combinations(range(len(odds)), weight):
            if reduce(xor, (detectors[e] for e in labels), 0) == target:
                mark = reduce(xor, (marks[e] for e in labels), 0)
                histories.append((prod(odds[e] for e in labels), mark, labels))
    base = min(h for h in histories if h[1] == predicted)
    rivals = [h for h in histories if h[1] != predicted]
    best = min(rivals)
    exterior = min(h for h in rivals if not inside.issuperset(h[2]))
    # Every history of weight >= 4 costs at least the product of the four cheapest factors.
    assert min(odds) > 1 and prod(sorted(odds)[:4]) > max(base[0], exterior[0])
    assert best[1:] == (measured, (35, 36, 64)) and inside.issuperset(best[2])
    global_gap, outside_gap = (log(h[0] / base[0]) for h in (best, exterior))
    assert (f"{global_gap:.5f}", f"{outside_gap:+.5f}") == ("-0.33081", "+0.06504")
    return global_gap,outside_gap


class TransferTests(unittest.TestCase):
    def test_conditional_probabilities(self):
        from decimal import Decimal, localcontext
        expected = {"Kunlun":"1.13e-1104","Willow":"7.79e-89","BB72":"7.99e-11","BP+LSD":"9.31e-16",
                    "Relay-BP":"0.0726","band/BP+LSD":"4.48e-19","band/Relay-BP":"0.00197"}
        groups,_,_ = calculate()
        self.assertEqual(set(groups),set(expected))
        for name, text in expected.items():
            with self.subTest(name=name),localcontext() as ctx:
                p = exact_tail(tuple(groups[name]))
                ctx.prec=40
                actual = Decimal(p.numerator)/Decimal(p.denominator)
                self.assertEqual(+actual.quantize(Decimal(text)),Decimal(text))
                reference = conditional_log_p(groups[name])
                self.assertAlmostEqual(float(actual.ln()),reference,places=8)

    def test_enumerated_conditional_law(self):
        for triples in (((2,0,1),(3,2,1)),((2,2,2),(1,0,0)),((3,2,0),(4,4,2)),((3,3,3),)):
            distribution = {0:1}
            for m,b,c in triples:
                t = b+c
                out = {}
                for chosen in combinations(range(2*m),t):
                    k = sum(i<m for i in chosen)
                    for j,v in distribution.items():
                        out[k+j] = out.get(k+j,0)+v
                distribution=out
            cut=min(sum(b for _,b,_ in triples),sum(c for _,_,c in triples))
            prob = min(Fraction(1),Fraction(2*sum(v for j,v in distribution.items() if j<=cut),sum(distribution.values())))
            self.assertEqual(exact_tail(triples),prob)

    def test_willow_grid(self):
        w = extract("deployable")["witnesses"]["willow"]
        unit = max(abs(float.fromhex(e[2])) for e in w["edges"])/(2**24-1)
        graph = nx.MultiGraph()
        for a,b,hex_w,marked in w["edges"]:
            value = float.fromhex(hex_w)
            self.assertTrue(value >= 0 and (not marked or b is None))
            graph.add_edge(a,w["nd"]+marked if b is None else b,raw=Fraction(value),grid=round(value/unit))
        results = []
        for name in ("grid","raw"):
            costs=nx.single_source_dijkstra_path_length(graph,77,weight=name)
            gap=abs(costs[w["nd"]]-costs[w["nd"]+1])
            results.append(f"{float(gap*unit if name=='grid' else gap):.9f}")
        self.assertEqual(results,["3.761776336","3.761776731"])

    def test_kunlun_and_bb_competitors(self):
        self.assertEqual(tuple(f"{x:+.5f}" for x in kunlun_witness()),("-0.33081","+0.06504"))
        b = extract("deployable")["bb144"]
        g = array(b["g"]); both = array(b["ls"]) == array(b["rc"])
        self.assertEqual(int(both.sum()),4091)
        self.assertEqual(int(np.count_nonzero(g[both,0]*g[both,1]<0)),86)
        self.assertEqual(tuple(f"{v:+.5f}" for v in g[65]),("-1.95546","+10.97397"))
        self.assertEqual(int(array(b["ls"])[65]),3286)
        self.assertAlmostEqual(array(b["wls"])[65]+g[65,0],array(b["wr"])[65]+g[65,1],places=12)

    def test_measured_latency(self):
        b = extract("deployable")["bb144"]
        times = calculate()[2]
        lee,ties = array(b["lee"]),array(b["ties"])
        band = set(sorted(range(4440),key=lambda i:(lee[i],ties[i]))[3552:])
        self.assertEqual(len(band),888)
        base,relay,probe = (array(b[k]) for k in ("tlee","trelay","per"))
        for j,(name,expected) in enumerate((("BP+LSD",("134.53","959.14","7.13")),("Relay-BP",("148.17","972.72","6.56")))):
            base_ms = math.fsum(base)+(math.fsum(relay) if j else 0)
            ms,full = [1000*(base_ms+math.fsum(probe[i,j] for i in sub))/4440 for sub in (band,range(4440))]
            self.assertEqual(tuple(f"{x:.2f}" for x in (ms,full,full/ms)),expected)
            self.assertAlmostEqual(times[name]["band_ms"],ms,places=10)
