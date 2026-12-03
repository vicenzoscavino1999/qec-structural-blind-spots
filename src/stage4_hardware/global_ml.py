from fractions import Fraction
import numpy as np

def kunlun_global_comparison(model, syndromes, records, witness=None):
    """Enclose all joint syndrome/class masses for the one-round [[18,4,4]] prior."""
    nd, k = model.num_detectors, model.num_observables
    assert (nd, k) == (14, 4) and not model.silent_probs
    states = np.arange(1 << (nd + k))
    lo = np.zeros(len(states))
    lo[0] = 1.0
    hi = lo.copy()

    def down(value):
        return np.maximum(0.0, np.nextafter(value, -np.inf))

    def up(value):
        return np.nextafter(value, np.inf)

    for ds, mark, p in zip(model.mech_dets, model.mech_obs, model.probs, strict=True):
        column = sum(1 << d for d in ds) | (int(mark) << nd)
        flipped = states ^ column
        # p is the published input double. Round the complement and each positive
        # multiplication and addition outwards, including subnormal results.
        lo = down(down(lo * down(1 - p)) + down(lo[flipped] * p))
        hi = up(up(hi * up(1 - p)) + up(hi[flipped] * p))
    lo, hi = (x.reshape(1 << k, 1 << nd).T for x in (lo, hi))
    observed = syndromes @ (1 << np.arange(nd))
    ids, inverse = np.unique(observed, return_inverse=True)
    winner = lo[ids].argmax(axis=1)
    other_upper = hi[ids].copy()
    other_upper[np.arange(len(ids)), winner] = -np.inf
    assert np.all(lo[ids, winner] > other_upper.max(axis=1))
    accepted = records["acc"].astype(bool)
    different = winner[inverse.ravel()] != records["pred"]
    counts = int(np.count_nonzero(accepted & different)), int(accepted.sum())
    if witness is None:
        return counts, None

    (i,) = np.flatnonzero(observed == witness)
    c = int(records["pred"][i])
    assert accepted[i] and records["zero"][i] and c == 7 and winner[inverse.ravel()[i]] == 6
    rivals = np.arange(1 << k) != c
    fail_lo = sum(map(Fraction, lo[witness, rivals]))
    fail_hi = sum(map(Fraction, hi[witness, rivals]))
    risk = (fail_lo / (fail_lo + Fraction(hi[witness, c])),
            fail_hi / (fail_hi + Fraction(lo[witness, c])))
    return counts, risk
