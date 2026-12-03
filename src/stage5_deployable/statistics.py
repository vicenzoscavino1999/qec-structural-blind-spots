"""Exact two-sided fixed-margin test over independent files."""
from fractions import Fraction
from functools import lru_cache

from math import comb, gcd


@lru_cache(maxsize=16)
def exact_tail(strata):
    """Each triple contains equal exclusive arm size m and left/right error counts."""
    left = sum(b for m, b, c in strata)
    right = sum(c for m, b, c in strata)
    cutoff = min(left, right) - sum(max(0, b+c-m) for m,b,c in strata)
    assert cutoff >= 0
    pieces = []
    for m, b, c in strata:
        assert 0 <= b <= m and 0 <= c <= m
        t = b+c
        lo, hi = max(0,t-m), min(t,m)
        den = comb(2*m,t)
        w = comb(m,lo)*comb(m,t-lo)
        weights = [w]
        for k in range(lo,min(hi,lo+cutoff)):
            w, rem = divmod(w*(m-k)*(t-k), (k+1)*(m-t+k+1))
            assert rem == 0
            weights.append(w)
        common = gcd(den, *weights)
        pieces.append(([w//common for w in weights], den//common))
    while len(pieces) > 1:
        pieces.sort(key=lambda x: len(x[0])*x[1].bit_length())
        (a,da),(b,db) = pieces[:2]
        den = da*db
        # Every coefficient is bounded by the total integer mass, including
        # counts omitted from either right tail. Hence packed digits never carry.
        slot = (den.bit_length()+7)//8
        count = min(cutoff+1,len(a)+len(b)-1)
        def packed(poly):
            return int.from_bytes(b"".join(v.to_bytes(slot,"little") for v in poly),"little")
        product = packed(a)*packed(b)
        size = slot*count
        low = (product & ((1 << (8*size))-1)).to_bytes(size,"little")
        weights = [int.from_bytes(low[j:j+slot],"little") for j in range(0,size,slot)]
        pieces[:2] = [(weights,den)]
    weights, den = pieces[0]
    return min(Fraction(1), Fraction(int(2*sum(weights)),int(den)))
