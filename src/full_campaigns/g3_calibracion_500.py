"""Benchmark the first 500 G3 calibration histories. No evaluation or validation mode."""
import argparse
from functools import lru_cache, reduce
import hashlib
import importlib.util
import json
import math
import multiprocessing as mp
import operator
import os
from pathlib import Path
import pickle
import threading
import time
import warnings

for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "RAYON_NUM_THREADS"):
	os.environ[variable] = "1"

import ldpc
import numpy as np
import psutil
import relay_bp
from threadpoolctl import threadpool_info
import island_decoder as isl
import g4_bb144 as z_model
import g4_bb144_xz as xz_model

N = 500
SEED = 941302981
GRID = (1e-15, 1e-8, 1e-4, .001, .01, .1, .2, .3, .4, .5)
# Three distinct b's bound the number of policies used at the three planned quotas.
# These are timing scenarios chosen before seeing any rejection flags.
PRODUCTION = (.01, .1, .5)


def digest(data):
	return hashlib.sha256(data).hexdigest()


def lee_score(model, stats, total_llr):
	# ldpc exposes cluster members in native hash-table order. Sum the identical
	# sets in a canonical order to keep inverse-confidence ties reproducible.
	masses = [math.fsum(float(model.llrs[i]) for i in sorted(cluster["final_bits"]))
			  for cluster in stats["individual_cluster_stats"].values() if cluster["active"]]
	if not masses:
		raise ValueError("No active LSD clusters for a nonzero syndrome")
	return math.hypot(*sorted(masses)) / total_llr


def load_g3_lsd(folder):
	"""Only the current process uses the ordered-merge build."""
	binary = Path(folder) / "native" / "_bplsd_decoder.pyd"
	spec = importlib.util.spec_from_file_location("g3._bplsd_decoder", binary)
	module = importlib.util.module_from_spec(spec)
	spec.loader.exec_module(module)
	ldpc.BpLsdDecoder = module.BpLsdDecoder


def prepare(folder):
	folder.mkdir(parents=True, exist_ok=True)
	circuit, xz = xz_model.design(.002)
	zc, z = z_model.design(.002)
	assert [i for i in circuit.flattened() if i.name != "DETECTOR"] == [
		i for i in zc.flattened() if i.name != "DETECTOR"]
	assert (z.num_detectors, xz.num_detectors, xz.num_mechanisms) == (288, 432, 14616)
	syn, obs = circuit.compile_detector_sampler(seed=SEED).sample(N, separate_observables=True)
	rng = np.random.default_rng(SEED + 1)
	data = ({"Z": z, "XZ": xz},
			{"Z": np.ascontiguousarray(syn[:, xz_model.Z_IDS], dtype=np.uint8),
			 "XZ": np.ascontiguousarray(syn, dtype=np.uint8)},
			rng.integers(0, 2**63, N, dtype=np.uint64),
			np.concatenate([rng.permutation(100) for _ in range(5)]))
	with (folder / "inputs.pkl").open("wb") as f:
		pickle.dump(data, f, protocol=5)
	np.save(folder / "observables.npy", obs)
	print("BB144 T3", syn.shape, obs.shape, digest(syn.tobytes()), flush=True)


def relay(H, prior, syndrome, seed):
	decoder = relay_bp.RelayDecoderF64(H, error_priors=prior, pre_iter=80, num_sets=300,
									   set_max_iter=60, gamma0=.125,
									   gamma_dist_interval=(-.24, .66), stop_nconv=1, seed=int(seed))
	result = decoder.decode_detailed(syndrome)
	return np.asarray(result.decoding, dtype=np.uint8), bool(result.success), int(result.iterations)


class Engine:
	def __init__(self, model, cache):
		self.m = model
		self.H = model.H_csc.tocsr()
		kw = dict(error_channel=model.probs.tolist(), max_iter=30, bp_method="minimum_sum",
				  ms_scaling_factor=.625, schedule="parallel", lsd_order=0, omp_thread_count=1)
		self.bp = ldpc.BpLsdDecoder(model.H_csc, **kw)
		self.lee = ldpc.BpLsdDecoder(model.H_csc, always_run_lsd=True, **kw)
		self.lee.set_do_stats(True)
		self.growth = isl.IslandGrowth(model)
		self.total_llr = float(np.sum(model.llrs))
		self.det_columns = [sum(1 << int(d) for d in ds) for ds in model.mech_dets]
		self.uf_order = np.argsort(model.llrs, kind="stable")
		self.uf_degrees = np.diff(model.H_csc.indptr)
		self.labels = list(map(int, model.mech_obs))
		self.solve_small = lru_cache(maxsize=2048 if cache else 0)(self.solve)

	def uf(self, syndrome):
		"""Delfosse–Londe–Beverland Alg. 1. Simultaneous Tanner balls, restricted GF(2).

        The interior submatrix is block diagonal by connected component (Lemma 3.1).
        Solving its direct sum preserves this decomposition. Within each component
        choose the pivot basis by prior LLR then original column index.
        """
		checks = syndrome.astype(bool)
		target = sum(1 << int(i) for i in np.flatnonzero(checks))
		zero = np.zeros(self.m.num_mechanisms, dtype=np.uint8)
		if not target:
			return zero
		while True:
			neighbours = self.m.H_csc.T @ checks.astype(np.uint8)
			variables = neighbours > 0
			for interior in (neighbours == self.uf_degrees, variables):
				# Odd radius: only variables whose checks have already entered.
				# Even radius: all neighbouring checks have now entered.
				basis = {}
				for index in self.uf_order[interior[self.uf_order]]:
					j = int(index)
					v, combination = self.det_columns[j], 1 << j
					while v:
						pivot = v.bit_length()
						entry = basis.get(pivot)
						if entry is None:
							basis[pivot] = (v, combination)
							break
						v ^= entry[0]
						combination ^= entry[1]
				v, solution = target, 0
				while v and (entry := basis.get(v.bit_length())) is not None:
					v ^= entry[0]
					solution ^= entry[1]
				if not v:
					while solution:
						bit = solution & -solution
						zero[bit.bit_length()-1] = 1
						solution ^= bit
					return zero
			# Use a boolean sparse product: a high-degree check can exceed 255 hits.
			expanded = np.asarray((self.H @ variables.astype(np.int32)) > 0) | checks
			if np.array_equal(expanded, checks):
				raise ValueError("Infeasible syndrome on the full Tanner component")
			checks = expanded

	def solve(self, method, ds, es, syndrome, ticks):
		island = isl.Island(ds, es, syndrome, ticks)
		fallback, risk, ok, iterations = False, 0., True, 0
		if method == "mlc":
			correction, _, risk, fallback = isl.inner_mlc_solve(self.m, island)
		elif method == "local_bp":
			correction = isl.inner_bp_lsd_solve(self.m, island)
		else:
			mat, syn, probs, _ = isl._build_local_sparse(self.m, island)
			seed = int.from_bytes(hashlib.blake2b(repr((SEED, ds, es, syndrome, ticks)).encode(),
												  digest_size=8).digest(), "little")
			correction, ok, iterations = relay(mat.tocsr(), probs, syn, seed)
		selected = tuple(es[j] for j in np.flatnonzero(correction))
		residual = reduce(operator.xor, (self.det_columns[e] for e in selected), 0)
		return selected, bool(ok and residual == syndrome), bool(fallback), float(risk), iterations

	def run(self, syn, seed, levels, *, local_relay=True):
		m = self.m
		marks, costs, calls = {}, {}, {}
		def checked(c):
			valid = bool(np.array_equal((self.H @ c) & 1, syn))
			return int(np.bitwise_xor.reduce(m.mech_obs[np.flatnonzero(c)], initial=np.uint64(0))), valid
		start = time.perf_counter()
		islands, _ = self.growth.grow(syn)
		costs["growth"] = time.perf_counter() - start
		local_methods = ("mlc", "local_bp", "local_relay") if local_relay else ("mlc", "local_bp")
		for method in local_methods:
			start = time.perf_counter()
			valid, fallback, risk, selected, iters = True, False, 0., [], 0
			for item in islands:
				solve = self.solve_small if len(item.mechs) <= 12 else self.solve
				corr, ok, fb, rf, it = solve(method, item.dets, item.mechs, item.syn_mask, item.ticks)
				selected.extend(corr)
				valid &= ok
				fallback |= fb
				if math.isfinite(rf):
					risk = max(risk, rf)
				iters += it
			obs = reduce(operator.xor, (self.labels[e] for e in selected), 0)
			marks[method] = [obs, valid, digest(np.array(sorted(selected), dtype="<u4").tobytes())]
			if method == "mlc":
				marks["island_score"] = [int(fallback), max((len(i.dets) for i in islands), default=0)
										 if fallback else risk]
			if method == "local_relay":
				calls[method] = [len(islands), iters]
			costs[method] = time.perf_counter() - start
		for name, decode in (("global_bp", self.bp.decode), ("uf", self.uf), ("lee", self.lee.decode)):
			start = time.perf_counter()
			c = np.asarray(decode(syn), dtype=np.uint8)
			obs, valid = checked(c)
			marks[name] = [obs, valid, digest(c.tobytes())]
			if name == "lee":
				marks["lee_score"] = lee_score(m, self.lee.statistics, self.total_llr) if syn.any() else 0.
			costs[name] = time.perf_counter() - start
		start = time.perf_counter()
		base, converged, it = relay(self.H, m.probs, syn, seed)
		obs, valid = checked(base)
		marks["relay"] = [obs, valid and converged, digest(base.tobytes())]
		calls["relay"] = [1, it]
		costs["relay"] = time.perf_counter() - start
		first = np.flatnonzero(base)
		for z in levels:
			tag = "xie_" + str(z)
			start = time.perf_counter()
			reject, ns, iterations, invalid = not marks["relay"][1], 0, 0, False
			chosen = first
			probs = m.probs
			if not reject and first.size:
				for _ in range(2):
					probs = probs.copy()
					probs[chosen] = probs[chosen] ** (1 + z)
					c, ok, it = relay(self.H, probs, syn, seed)
					pred, feasible = checked(c)
					iterations += it
					ns += 1
					invalid = not (ok and feasible)
					reject = invalid or pred != obs
					if reject:
						break
					chosen = np.flatnonzero(c)
			marks[tag] = [bool(reject), invalid]
			costs[tag] = time.perf_counter() - start
			calls[tag] = [ns, iterations]
		return marks, costs, calls


def init(folder, cache, ready):
	global engines, inputs, seeds, tie_key
	load_g3_lsd(folder)
	# scipy forwards this HiGHS option to the native library. Preserve solver settings.
	original = isl.opt.milp
	def single_milp(*args, options=None, **kwargs):
		with warnings.catch_warnings():
			warnings.filterwarnings("ignore", message="Unrecognized options detected.*threads")
			return original(*args, options={**(options or {}), "threads": 1}, **kwargs)
	isl.opt.milp = single_milp
	with (Path(folder) / "inputs.pkl").open("rb") as f:
		models, inputs, seeds, tie_key = pickle.load(f)
	engines = {name: Engine(m, cache) for name, m in models.items()}
	ready.put((os.getpid(), [(i["internal_api"], i["num_threads"]) for i in threadpool_info()]))


def task(args):
	sector, ids, levels = args
	engine = engines[sector]
	before = engine.solve_small.cache_info().hits
	rows = [(i, *engine.run(inputs[sector][i], seeds[i], levels)) for i in ids]
	return rows, engine.solve_small.cache_info().hits - before


def rank(rows, ties, levels):
	masks = {}
	for name in ("mlc","lee", *("xie_" + str(z) for z in levels)):
		for q in (5, 10, 20):
			retained = []
			for start in range(0, len(rows), 100):
				batch = rows[start:start+100]
				if len(batch) != 100:
					continue
				def key(row):
					i, d = row[:2]
					if name == "mlc":
						score = [not d[name][1], *d["island_score"]]
					elif name == "lee":
						score = [not d[name][1], d["lee_score"]]
					else:
						score = [not d["relay"][1], d[name][0]]
					return (*score, int(ties[i]))
				kept = sorted(i for i, *_ in sorted(batch, key=key, reverse=True)[q:])
				assert len(kept) == 100-q
				retained.extend(kept)
			masks[f"{name}/{q}"] = digest(np.asarray(retained, dtype="<u4").tobytes())
	return masks


def benchmark(folder, workers, n, mode, label, sectors):
	with (folder / "inputs.pkl").open("rb") as f:
		_, _, _, ties = pickle.load(f)
	ctx = mp.get_context("spawn")
	ready = ctx.Queue()
	setup = time.perf_counter()
	peak = {"rss_mib": 0., "min_available_mib": float("inf")}
	done = threading.Event()
	def monitor():
		root = psutil.Process()
		while not done.is_set():
			procs = [root] + root.children(recursive=True)
			total = 0
			for p in procs:
				try:
					total += p.memory_info().rss
				except psutil.NoSuchProcess:
					pass
			peak["rss_mib"] = max(peak["rss_mib"], total/2**20)
			peak["min_available_mib"] = min(peak["min_available_mib"], psutil.virtual_memory().available/2**20)
			done.wait(.2)
	thread = threading.Thread(target=monitor, daemon=True)
	thread.start()
	levels = GRID if mode == "grid" else PRODUCTION
	try:
		with ctx.Pool(workers, initializer=init, initargs=(folder, mode != "latency", ready)) as pool:
			threads = [ready.get(timeout=180) for _ in range(workers)]
			metadata = dict(workers=workers, blocks=n, mode=mode, levels=levels, threads=threads,
							setup=time.perf_counter()-setup)
			for sector in sectors:
				start = time.perf_counter()
				jobs = [(sector, range(i, min(i+5,n)), levels) for i in range(0,n,5)]
				rows, hits = [], 0
				for batch, count in pool.imap_unordered(task, jobs):
					rows.extend(batch)
					hits += count
					if len(rows) % 100 == 0:
						print(label, sector, len(rows), round(time.perf_counter()-start, 2), flush=True)
				rows.sort(key=lambda r: r[0])
				assert [r[0] for r in rows] == list(range(n))
				masks = rank(rows, ties, levels)
				elapsed = time.perf_counter() - start
				result = dict(**metadata, sector=sector, elapsed=elapsed, peak=peak.copy(), hits=hits,
							  masks=masks, rows=rows)
				(folder / f"{label}_{sector}.json").write_text(json.dumps(result), encoding="utf-8")
				print("DONE",label,sector,round(elapsed,2), flush=True)
	finally:
		done.set()
		thread.join()


if __name__ == "__main__":
	parser = argparse.ArgumentParser(description=__doc__)
	parser.add_argument("folder", type=Path)
	parser.add_argument("mode", choices=["prepare","grid","production","latency"])
	parser.add_argument("--workers", type=int, default=1)
	parser.add_argument("--blocks", type=int, choices=range(1,N+1), default=N, metavar="1..500")
	parser.add_argument("--label", default="run")
	parser.add_argument("--sectors", nargs="+", choices=["Z","XZ"], default=["Z","XZ"])
	args = parser.parse_args()
	if args.mode == "prepare":
		prepare(args.folder)
	else:
		benchmark(args.folder, args.workers, args.blocks, args.mode, args.label, args.sectors)
