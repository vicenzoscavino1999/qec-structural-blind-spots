"""Numerical and algebraic counterexamples run on the public entry point."""
from collections import Counter
from fractions import Fraction
import math
import unittest

import numpy as np
import stim

from src.core import codes, island_decoder, mlc_estable
from src.core.finite_model import surface


class GivenDEM:
    def __init__(self, lines):
        self.dem = stim.DetectorErrorModel("\n".join(lines))

    def detector_error_model(self, **kwargs):
        return self.dem


def shot(edges, rates):
    model = codes.dem_to_data("test", GivenDEM([f"error({p!r}) {e}" for e,p in zip(edges,rates,strict=True)]))
    return island_decoder.IslandDecoder(model, inner="mlc").decode_shot(np.ones(model.num_detectors,np.uint8))


class CoreSafety(unittest.TestCase):
    def test_seven_detector_cancellation(self):
        unary = [f"D{i}" for i in range(7)]
        record = shot([" ".join(unary), unary[0] + " L0", *unary[1:]], [.002]*8)
        p = Fraction(.002)
        expected = p**6 / (p**6 + (1-p)**6)
        self.assertEqual(record.max_post_fail_exact, expected)
        self.assertFalse(record.structural_zero)
        self.assertGreater(record.max_post_fail, 0)
        self.assertTrue(math.isclose(record.max_post_fail, float(Fraction(1,1+499**6)),rel_tol=1e-15))
        self.assertIs(mlc_estable.IslandDecoder, island_decoder.IslandDecoder)

    def test_rank_and_tiny_positive_mass(self):
        record = shot(["D0", "D0 D1", "D1"], [.25]*3)
        self.assertTrue(record.structural_zero)
        self.assertEqual(record.max_post_fail_exact, 0)
        unary = [f"D{i}" for i in range(12)]
        tiny = shot([" ".join(unary), unary[0] + " L0", *unary[1:]], [1e-40]*13)
        self.assertFalse(tiny.structural_zero)
        self.assertGreater(tiny.max_post_fail_exact, 0)
        self.assertEqual(tiny.max_post_fail, math.ulp(0.))

    def test_fixed_prior_offsets(self):
        edges = ["D0 L0", "D0", "D1"]
        model = codes.dem_to_data("fixed", GivenDEM(["error(0.25) "+e for e in edges]))
        idx = next(i for i,b in enumerate(model.mech_obs) if b)
        model.probs[idx], model.llrs[idx] = 1., -math.inf
        # The marked deterministic edge both satisfies D0 and shifts the prediction by one.
        result = island_decoder.IslandDecoder(model, inner="mlc").decode_shot(np.array([1,0],np.uint8))
        self.assertEqual(result.obs_pred.tolist(), [1])
        self.assertTrue(result.structural_zero)
        self.assertEqual(result.max_post_fail_exact, 0)

    def test_repeat_shift_and_correlation(self):
        raw = stim.DetectorErrorModel("repeat 2 {\n error(0.125) D0 ^ D1 L0\n shift_detectors 2\n}")
        self.assertEqual(codes.projected_probabilities(raw, [0,1,2,3], exact=True),
                         {((0,1),(0,)):Fraction(1,8), ((2,3),(0,)):Fraction(1,8)})

    def test_integer_threshold(self):
        center = float(Fraction(1,2998))
        for rate in [math.nextafter(center,0), center, math.nextafter(center,1)]:
            r=shot(["D0","D0 L0"], [.25,rate])
            p=Fraction(rate)
            z0, z1=(1-p)/4, 3*p/4
            self.assertEqual(r.max_post_fail_exact,z1/(z0+z1))
            self.assertEqual(mlc_estable.accepts(r),1000*z1<=z0+z1)
            self.assertEqual(r.max_post_fail<=1e-3,mlc_estable.accepts(r))
        self.assertFalse(mlc_estable.accepts(r))
        self.assertEqual(float(r.max_post_fail_exact),1e-3)
        unary=[f"D{i}" for i in range(8)]
        tie=shot([" ".join(unary),unary[0]+" L0",*unary[1:]], [.25]*8+[27/64])
        self.assertEqual(tie.max_post_fail_exact,Fraction(1,1000))
        self.assertTrue(mlc_estable.accepts(tie))

    def test_surface_geometry(self):
        model,coords,_=surface(.0005)
        types=Counter((len(ds),int(bit)) for ds,bit in zip(model.mech_dets,model.mech_obs,strict=True))
        self.assertEqual((model.num_detectors,model.num_mechanisms,model.num_observables),(96,403,1))
        self.assertEqual(types,{(2,0):371,(1,1):16,(1,0):16})
        marked={ds[0] for ds,bit in zip(model.mech_dets, model.mech_obs,strict=True) if bit}
        opposite={ds[0] for ds,bit in zip(model.mech_dets, model.mech_obs,strict=True) if len(ds)==1 and not bit}
        self.assertEqual(marked,{v for v,coord in enumerate(coords) if coord[1]==2})
        self.assertEqual(opposite,{v for v,coord in enumerate(coords) if coord[1]==12})
        self.assertFalse(model.silent_probs)

    def test_class_ties_and_fallback(self):
        self.assertEqual(shot(["D0","D0 L0"],[.002,.002]).obs_pred.tolist(),[0])
        self.assertEqual(shot(["D0","D0 L0"],[.002,math.nextafter(.002,1)]).obs_pred.tolist(),[1])
        many=shot(["D0"+(" L"+str(i) if i else "") for i in range(15)], [.002]*15)
        self.assertGreater(many.mle_fallbacks,0)
        self.assertIsNone(many.structural_zero)
        self.assertFalse(mlc_estable.accepts(many))
