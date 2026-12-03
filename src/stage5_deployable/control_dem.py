"""Sample the published laws and apply the same island and BP+LSD policies as on hardware."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
import time

from .common import digest, pack_obs, np, mat
from ..stage4_hardware.sources import archivos, local
from ..stage4_hardware.kunlun import read_numeric
from ..stage4_hardware.motor import PublishedDEM, make_decoder, load_cell
from .decoding import setup, logical, lee_score
from ..core import codes
import pymatching
import stim

SEED = 2026120203
CELLS = ('w7Z10', 'w5Z10', 'w3Z10', 'k4Z1', 'k6Z1')
SHOTS = 50000
STATS = np.dtype([('prediction', 'u1'), ('lee', '<f8'), ('blind', '?'),
                  ('island_prediction', 'u1'), ('accepted', '?'), ('zero', '?')])


def n_island(key):
    return 2000 if key == 'w7Z10' else SHOTS


def prepare(key, cache):
    original, h, logicals, priors = mat(key)
    if key.startswith('w'):
        path = local(archivos(key)[-1])
        dem = stim.DetectorErrorModel.from_file(path)
        model = codes.dem_to_data(key, PublishedDEM(dem), decompose_errors=False)
        assert (h != model.H_csc).nnz == 0 and np.array_equal(logicals, model.obs_matrix)
        assert np.array_equal(priors, model.probs) and not model.silent_probs
        det, obs, _ = dem.compile_sampler(seed=SEED).sample(shots=SHOTS)
        s, y = det.astype(np.uint8), pack_obs(obs)
    else:
        path = local(archivos(key)[0])
        pars = read_numeric(path)
        full = pars['HZ_1'].tocsc().astype(np.uint8)
        hdec = pars['HdecZ_1'].tocsc().astype(np.uint8)
        prob = np.asarray(pars['channel_probsZ_1'])
        nd = hdec.shape[0]
        effective = np.diff(full.indptr) != 0
        assert np.count_nonzero(~effective) == 1 and (full[:nd] != hdec).nnz == 0
        assert (hdec[:, effective] != h).nnz == 0
        assert np.array_equal(priors, prob[effective]) and np.array_equal(logicals, full[nd:, effective].toarray())
        # Draw all released columns including the column with zero detector and logical signatures.
        rng = np.random.default_rng(SEED)
        faults = (rng.random((SHOTS, len(prob))) < prob).astype(np.uint8)
        joint = ((full @ faults.T).T & 1).astype(np.uint8)
        s, y = joint[:, :nd], pack_obs(joint[:, nd:])
    packed, inv = np.unique(np.packbits(s, axis=1, bitorder='little'), axis=0, return_inverse=True)
    inv = inv.ravel()
    needed = np.zeros(len(packed), bool)
    needed[inv[:n_island(key)]] = True
    np.save(cache / (key + '_U.npy'), packed)
    np.save(cache / (key + '_I.npy'), needed)
    np.savez(cache / (key + '.npz'), inv=inv, y=y)
    original.close()
    return len(packed), {'model_file': str(path.name), 'model_sha256': digest(path),
                         'syndromes_sha256': hashlib.sha256(np.packbits(s,axis=1,bitorder='little').tobytes()).hexdigest(),
                         'logical_outcomes_sha256': hashlib.sha256(y.astype('u1').tobytes()).hexdigest(),
                         'unique_syndromes': len(packed), 'detectors': h.shape[0], 'logical_bits': len(logicals)}


@lru_cache(maxsize=1)
def runtime(key, cache):
    m = setup(key)
    model = load_cell(key)[0]
    _, islands = make_decoder(model)
    return (m, islands, np.load(cache / (key+'_U.npy'), mmap_mode='r'),
            np.load(cache / (key+'_I.npy'), mmap_mode='r'))


def decode(job):
    key, lo, hi, cache = job
    m, islands, packed, needed = runtime(key, cache)
    syndromes = np.unpackbits(packed[lo:hi], axis=1, count=m.h.shape[0], bitorder='little')
    rows = np.zeros(hi-lo, dtype=STATS)
    for i, s in enumerate(syndromes):
        if s.any():
            x = np.asarray(m.ls.decode(s), dtype=np.uint8)
            assert np.array_equal((m.hcsr @ x) & 1, s)
            stats = m.ls.statistics
            groups = [tuple(sorted(c['final_bits'])) for c in stats['individual_cluster_stats'].values() if c['active']]
            assert groups
            rows['prediction'][i] = logical(x, m.obs)
            rows['lee'][i] = lee_score(m, stats, m.total)
            rows['blind'][i] = all(m.rankblind(g) for g in groups)
        else:
            rows['blind'][i] = True
        if needed[lo+i]:
            pred, accept, zero, structural, *_ = islands(s.tobytes())
            assert not accept or zero == structural
            rows['island_prediction'][i] = pred
            rows['accepted'][i] = accept
            rows['zero'][i] = zero
    return key, lo, rows


def willow_gap(key, syndromes):
    dem = stim.DetectorErrorModel.from_file(local(archivos(key)[-1]))
    graph = pymatching.Matching.from_detector_error_model(dem)
    constrained = pymatching.Matching()
    terminal = dem.num_detectors
    for a, b, data in graph.edges():
        w = data['weight']
        if data['fault_ids']:
            assert b is None and data['fault_ids'] == {0}
            constrained.add_edge(a, terminal, weight=w)
        elif b is None:
            constrained.add_boundary_edge(a, weight=w)
        else:
            constrained.add_edge(a, b, weight=w)
    grid = max(abs(data['weight']) for _, _, data in graph.edges())/(2**24-1)
    ext = np.column_stack((syndromes, np.zeros(len(syndromes), np.uint8)))
    _, w0 = constrained.decode_batch(ext, return_weights=True)
    ext[:, -1] = 1
    _, w1 = constrained.decode_batch(ext, return_weights=True)
    mw, base = graph.decode_batch(syndromes, return_weights=True)
    assert np.allclose(base, np.minimum(w0, w1), rtol=0, atol=1e-4)
    assert np.allclose(base, np.where(mw[:,0],w1,w0), rtol=0, atol=1e-4)
    for w in (w0,w1):
        assert np.max(np.abs(w/grid - np.rint(w/grid))) < 1e-4
    return np.abs(np.rint(w0/grid).astype('int64') - np.rint(w1/grid).astype('int64'))


def run(cache, workers):
    import json
    started = time.perf_counter()
    metadata, unique = {}, {}
    jobs = []
    for key in CELLS:
        n, metadata[key] = prepare(key, cache)
        unique[key] = np.empty(n, dtype=STATS)
        jobs.extend((key, lo, min(lo+400, n), cache) for lo in range(0,n,400))
    (cache / 'inputs.json').write_text(json.dumps(metadata, indent=2), encoding='utf8')
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for key, lo, rows in pool.map(decode, jobs):
            unique[key][lo:lo+len(rows)] = rows
            if lo + len(rows) == len(unique[key]):
                np.save(cache/(key+'_decoded.npy'),unique[key])
                print(key, 'decoded', round(time.perf_counter()-started, 1), flush=True)
    from .synthetic_stats import finish
    finish(cache, metadata, started)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=10)
    parser.add_argument('--scratch', type=Path, help='Keep intermediate arrays here to inspect or reanalyse.')
    args = parser.parse_args()
    if args.scratch:
        args.scratch.mkdir(parents=True, exist_ok=True)
        run(args.scratch.resolve(), args.workers)
    else:
        with TemporaryDirectory() as directory:
            run(Path(directory), args.workers)
