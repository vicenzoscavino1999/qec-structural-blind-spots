"""Exact Kunlun coset comparisons and same-predictor hardware/DEM contrasts."""
import ctypes as ct
from decimal import Decimal, localcontext
from fractions import Fraction
from functools import lru_cache
from numpy.ctypeslib import ndpointer
from .control_dem import (CELLS, SEED, SHOTS, mat, np, n_island, pack_obs, willow_gap)
from .metrics import cp, interval, div, mcnemar
from .common import OUT
from .ordered import coset_library
from ..core.extracts import extract
ORDER = ('w3Z10', 'w5Z10', 'w7Z10', 'k4Z1', 'k6Z1')


def kunlun_gap(key, syndromes, predictions):
    original, h, logicals, priors = mat(key)
    nd, n = h.shape
    k = len(logicals)
    columns = (pack_obs(h.toarray().T) | (pack_obs(logicals.T) << nd)).astype('uint32')
    odds = [(1-Fraction.from_float(float(p)))/Fraction.from_float(float(p)) for p in priors]
    weights = []
    with localcontext() as ctx:
        ctx.prec = 70
        for odds_ratio in odds:
            a, b = Decimal(odds_ratio.numerator).ln(), Decimal(odds_ratio.denominator).ln()
            lo = (a.next_minus()-b.next_plus()).next_minus() * (1<<44)
            hi = (a.next_plus()-b.next_minus()).next_plus() * (1<<44)
            assert int(lo) == int(hi)
            weights.append(int(lo))
    assert min(weights) > n
    target = (pack_obs(syndromes)[:, None] | (np.arange(1<<k)[None, :] << nd)).astype('uint32').ravel()
    witnesses = np.zeros((len(target), 3), 'uint64')
    hamming = np.zeros(len(target), 'uint8')
    counters = np.zeros(3, 'uint64')
    library = ct.CDLL(str(coset_library()))
    solve = library.cosets
    def ptr(dtype):
        return ndpointer(dtype=dtype, flags='C_CONTIGUOUS')
    solve.argtypes = [ct.c_int,ct.c_int,ptr('uint32'),ptr('uint64'),ptr('uint64'),ptr('uint64'),
                      ptr('int32'),ct.c_int,ptr('uint32'),ptr('uint64'),ptr('uint8'),ptr('uint64')]
    w = np.array(weights, dtype='uint64')
    status = solve(nd+k, n, columns, w, np.array([o.numerator for o in odds], 'uint64'),
                   np.array([o.denominator for o in odds], 'uint64'), np.array([odds.index(o) for o in odds], 'int32'),
                   len(target), target, witnesses, hamming, counters)
    assert status == 0
    bits = np.unpackbits(witnesses.view('uint8'), axis=1, count=n, bitorder='little')
    lower = (bits.astype('int64') @ w.astype('int64')).reshape(-1, 1<<k)
    @lru_cache(maxsize=120000)
    def product(mask):
        m = int.from_bytes(mask, 'little')
        v = Fraction(1)
        while m:
            bit = m & -m
            v *= odds[bit.bit_length()-1]
            m ^= bit
        return v
    exact = []
    for i, (row, pred) in enumerate(zip(lower, predictions)):
        pred = int(pred)
        best_other = min(int(v) for j,v in enumerate(row) if j != pred)
        def value(j):
            return product(witnesses[(i<<k)+int(j)].tobytes())
        numerator = min(value(j) for j in np.flatnonzero(row <= best_other+n) if j != pred)
        exact.append(numerator / value(pred))
    ranks = {x:i for i,x in enumerate(sorted(set(exact)))}
    # Compare the complete rational ordering, including ties, on common syndromes.
    old = {u.tobytes():i for i,u in enumerate(original['U'])}
    common = [(i,old[u.tobytes()]) for i,u in enumerate(np.packbits(syndromes,axis=1,bitorder='little')) if u.tobytes() in old]
    ii,jj = np.array(common).T
    with np.load(OUT/(key+'_exact.npz')) as archive:
        certificates = archive['rank'][jj,1]
    gap = np.array([ranks[v] for v in exact], 'int64')
    assert np.array_equal(np.unique(certificates,return_inverse=True)[1],np.unique(gap[ii],return_inverse=True)[1])
    original.close()
    return gap, {'syndrome_class_targets':len(target), 'independent_order_checks':len(ii), 'distinct_ratios':len(ranks)}


def proportion(k, n):
    k, n = int(k), int(n)
    return {'k':k,'n':n,'rate':k/n if n else None,'IC95_CP':cp(k,n)}


def count(mask, event):
    return proportion(np.count_nonzero(mask & event), np.count_nonzero(mask))


def synthetic(key, cache, meta):
    z = np.load(cache/(key+'.npz'))
    inv, y = z['inv'], z['y']
    packed = np.load(cache/(key+'_U.npy'))
    decisions = np.load(cache/(key+'_decoded.npy'))
    assert len(y) == SHOTS and len(inv) == len(y) and len(decisions) == len(packed)
    s = np.unpackbits(packed,axis=1,count=meta['detectors'],bitorder='little')
    if key.startswith('w'):
        gap = willow_gap(key,s)
    else:
        gap, meta['exact_cosets'] = kunlun_gap(key,s,decisions['prediction'])
    r = decisions[inv]
    ni = n_island(key)
    acc = r['accepted'][:ni]
    zero = r['zero'][:ni] & acc
    fail = r['island_prediction'][:ni] != y[:ni]
    islands = dict(n=ni, acceptance=proportion(acc.sum(),ni), retained=count(acc,fail),
                   zero_risk=count(zero,fail), zero_failure_share=count(acc & fail, zero))
    tie = np.random.default_rng(np.random.SeedSequence([SEED, CELLS.index(key), 1])).permutation(SHOTS)
    lee, ext = (np.zeros(SHOTS, bool) for _ in range(2))
    n = SHOTS*9//10
    lee[np.lexsort((tie, r['lee']))[:n]] = True
    ext[np.lexsort((tie,-gap[inv]))[:n]] = True
    fail = r['prediction'] != y
    rb = r['blind']
    # Same masks, truths and resampled acquisition blocks for both scores.
    rng = np.random.default_rng(np.random.SeedSequence([SEED, CELLS.index(key), 2]))
    chunks = SHOTS//1000
    mult = rng.multinomial(chunks,np.full(chunks,1/chunks),size=4000)
    def bs(m):
        return mult @ m.reshape(chunks,1000).sum(axis=1)
    b,c = int((fail&lee&~ext).sum()),int((fail&ext&~lee).sum())
    lc, gc = count(lee,fail), count(ext,fail)
    assert lc['k']-gc['k'] == b-c and gc['k'] and lc['n'] == gc['n'] == n
    dep = dict(n=SHOTS,lee=lc,gap=gc,RR=lc['k']/gc['k'],
               IC95_RR=interval(div(div(bs(fail&lee),bs(lee)),div(bs(fail&ext),bs(ext)))),
               b=b,c=c,p=mcnemar(b,c),blind_all=proportion(rb.sum(),SHOTS),blind_retained=count(lee,rb),
               blind_failure_share=count(lee&fail,rb),blind_nonempty_failures=int((lee&fail&rb&s.any(axis=1)[inv]).sum()))
    z.close()
    return {'islands':islands,'BP+LSD':dep}


def from_hardware(key, hw, pilot):
    h = hw['instancias'][key]['principal']
    point = h['punto_ciego']
    def fmt(x):
        return proportion(x['k'],x['n'])
    islands = dict(n=h['n'],acceptance=fmt(h['aceptacion']),retained=fmt(h['aceptados']['islas']),
                   zero_risk=fmt(point['riesgo_islas_pfail_cero']),zero_failure_share=fmt(point['fallos_cero_entre_fallos_aceptados']))
    d = pilot['celdas'][key]['decodificadores']['BP+LSD']
    v = d['curvas']['90']
    pair = v['pares']['Lee/G']
    blind = d['ciegos']['Lee90']
    # Recover the blind fraction among *all* Lee-retained shots from the identical saved scores and ties.
    from .cosets import consolidated
    from .common import seed
    with np.load(OUT/(key+'.npz')) as data:
        rows, done, _ = consolidated(key)
        assert done.all()
        r = rows[data['inv']]
        perm = np.random.default_rng(seed('empates/'+key)).permutation(len(r))
        selected = np.lexsort((perm,r['lee']))[:blind['n']]
        outcome = r['ls'] != data['y']
        assert int(outcome[selected].sum()) == blind['fallos']
        assert int((r['blind']&outcome)[selected].sum()) == blind['ciegos']
        br = proportion(r['blind'][selected].sum(),len(selected))
    dep = dict(n=v['n_origen'],lee=fmt(v['riesgos']['Lee']),gap=fmt(v['riesgos']['G']),
               RR=pair['RR'],IC95_RR=pair['IC95_RR'],b=pair['b'],c=pair['c'],p=pair['p'],
               blind_all=proportion(d['n_ciegos_estructurales'],v['n_origen']),blind_retained=br,
               blind_failure_share=proportion(blind['ciegos'],blind['fallos']),blind_nonempty_failures=blind['s_no_cero'])
    return {'islands':islands,'BP+LSD':dep}


def difference(a,b):
    return None if a is None or b is None else 100*(a-b)


def contrasts(hw,sim):
    out={}
    for label,name,field,reference in [('island_zero','islands','zero_risk',.001),('island_retained','islands','retained',.001),
            ('island_blind_failure_share','islands','zero_failure_share',None),('LSD_blind_failure_share','BP+LSD','blind_failure_share',None),
            ('LSD_Lee_risk','BP+LSD','lee',None),('LSD_gap_risk','BP+LSD','gap',None)]:
        a,b = hw[name][field]['rate'],sim[name][field]['rate']
        out[label] = {'hardware_minus_DEM_pp':difference(a,b)}
        if reference is not None:
            out[label].update(DEM_minus_local_cut_pp=difference(b,reference),hardware_minus_local_cut_pp=difference(a,reference))
    return out


def finish(cache, metadata, started):
    control = extract("dem_control")
    for key in CELLS:
        expected = control["cells"][key]
        sim = synthetic(key, cache, metadata[key])
        real = from_hardware(key, extract("hardware")["validation"], extract("deployable")["pilot"])
        assert metadata[key] == expected["model"], key
        assert real == expected["hardware"] and sim == expected["DEM"], key
        assert contrasts(real,sim) == expected["contrasts_pp"], key
    print("250000 synthetic shots matched all published conditional risks and paired contrasts.",flush=True)
