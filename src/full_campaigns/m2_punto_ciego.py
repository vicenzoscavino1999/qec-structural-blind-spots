"""M2 · Bloque 1 de docs/PLAN_ETAPA_MATEMATICA.md: punto ciego local y soporte exterior.

Verificador de docs/M2_PUNTO_CIEGO_Y_EXTERIOR.md. Etapas:
  escala  comprueba p_e = kappa_e p + O(p^2), kappa_e > 0, en todas las instancias;
  v1      auditoría exacta, síndrome a síndrome, en d = 3 (T = 3) y HGP10 (T = 3);
  d5, bb72, d7  regeneración dirigida de los fallos aceptados y su clasificación.

Ninguna etapa modifica resultados previos ni el decodificador. Cada etapa escribe un fichero
nuevo results/m2_punto_ciego_<etapa>.json y se niega a sobrescribirlo. Con --prueba no escribe
en results (o solo en --salida) y procesa una submuestra para medir el coste.
"""
from __future__ import annotations

import argparse
import itertools
import os
import hashlib
import json
import math
import platform
import sys
from collections import Counter, defaultdict
from decimal import ROUND_CEILING, ROUND_FLOOR, Decimal, localcontext
from fractions import Fraction
from fractions import Fraction as F
from functools import lru_cache
from pathlib import Path
from time import perf_counter

import numpy as np
import scipy
import stim

import certified_postsel_demo as cert
import island_decoder as idc
import g4_surface_temporal as st
import g4_hgp_pequeno as hp

ROOT = Path(__file__).resolve().parent
RATES = st.RATES
RULE = st.RULE
ACEPTA = cert.RULES[RULE]
BIG = 1 << 20
REL = 1e-10


class Discrepancia(AssertionError):
	"""Cualquier discrepancia detiene el bloque (regla del autor)."""


def exigir(cond, msg):
	if not cond:
		raise Discrepancia(msg)


# ---------------------------------------------------------------------------
# Utilidades
# ---------------------------------------------------------------------------

def huella(path):
	h = hashlib.sha256()
	with open(path, "rb") as f:
		for chunk in iter(lambda: f.read(1 << 20), b""):
			h.update(chunk)
	return h.hexdigest()


def entorno():
	return {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
			"stim": stim.__version__, "platform": platform.platform()}


def _json(o):
	if isinstance(o, (np.integer,)):
		return int(o)
	if isinstance(o, (np.floating,)):
		return float(o)
	if isinstance(o, np.ndarray):
		return o.tolist()
	if isinstance(o, Fraction):
		return f"{o.numerator}/{o.denominator}"
	if isinstance(o, (set, frozenset)):
		return sorted(o)
	raise TypeError(type(o))


def guardar(etapa, datos, salida=None, prueba=False):
	if prueba and salida is None:
		print(json.dumps(datos, indent=1, ensure_ascii=False, default=_json)[:6000])
		return None
	path = Path(salida) if salida else ROOT / "results" / f"m2_punto_ciego_{etapa}.json"
	if path.exists():
		raise FileExistsError(f"No se sobrescribe {path}")
	path.write_text(json.dumps(datos, indent=1, ensure_ascii=False, default=_json) + "\n", encoding="utf-8")
	print(f"Escrito {path}")
	return path


def fuentes(*nombres):
	return {n: huella(ROOT / n) for n in nombres}


def instancia(nombre, p):
	"""(circuito, modelo DEM, detectores seleccionados o None) a la tasa p."""
	if nombre == "d3t3":
		return st.design(3, p)
	if nombre == "d5t3":
		return st.design(3, p, 5)
	if nombre == "d7t3":
		return st.design(3, p, 7)
	if nombre == "hgp10":
		c, m = hp.design(p)
		return c, m, None
	if nombre == "bb72":
		import g4_bb72 as bb
		c, m = bb.design(p)
		return c, m, None
	raise ValueError(nombre)


def obs_tupla(mask, k):
	return tuple(i for i in range(k) if (int(mask) >> i) & 1)


def claves(model):
	out = {}
	for e in range(model.num_mechanisms):
		out[(tuple(model.mech_dets[e]), obs_tupla(model.mech_obs[e], model.num_observables))] = e
	return out


def modelos_por_tasa(nombre):
	"""Modelos a las cuatro tasas, con el mismo orden de mecanismos (se comprueba)."""
	mods = [instancia(nombre, p)[1] for p in RATES]
	ref = mods[0]
	for m in mods[1:]:
		exigir(m.num_mechanisms == ref.num_mechanisms and list(m.mech_dets) == list(ref.mech_dets)
			   and np.array_equal(m.mech_obs, ref.mech_obs)
			   and set(m.silent_probs) == set(ref.silent_probs), f"{nombre}: mecanismos distintos entre tasas")
	PR = np.array([m.probs for m in mods])
	silent = {o: np.array([m.silent_probs[o] for m in mods]) for o in ref.silent_probs}
	return ref, PR, silent


# ---------------------------------------------------------------------------
# Etapa escala: p_e = kappa_e p + O(p^2) con kappa_e > 0
# ---------------------------------------------------------------------------

# Derivada en p = 0 de la probabilidad de cada componente de Pauli independiente en que Stim
# descompone el canal: DEPOLARIZE1 -> q1 = (1 - sqrt(1 - 4p/3))/2, DEPOLARIZE2 -> q2 =
# (1 - (1 - 16p/15)^(1/8))/2; X_ERROR y Z_ERROR -> p.
DERIVADA = {"DEPOLARIZE1": Fraction(1, 3), "DEPOLARIZE2": Fraction(1, 15),
			"X_ERROR": Fraction(1), "Y_ERROR": Fraction(1), "Z_ERROR": Fraction(1)}


def kappas(circuit, model, sel, p0):
	pos = None if sel is None else {d: i for i, d in enumerate(sel)}
	k = model.num_observables
	kap = defaultdict(Fraction)
	puertas = Counter()
	for ex in circuit.explain_detector_error_model_errors(reduce_to_one_representative_error=False):
		dets, obs = set(), set()
		for t in ex.dem_error_terms:
			dt = t.dem_target
			if dt.is_relative_detector_id():
				d = int(dt.val)
				if pos is None:
					dets ^= {d}
				elif d in pos:
					dets ^= {pos[d]}
			elif dt.is_logical_observable_id():
				obs ^= {int(dt.val)}
		if not dets and not obs:
			continue
		clave = (tuple(sorted(dets)), tuple(sorted(obs)))
		for loc in ex.circuit_error_locations:
			g = loc.instruction_targets.gate
			args = list(loc.instruction_targets.args)
			exigir(g in DERIVADA, f"canal sin derivada conocida: {g}")
			exigir(args == [p0], f"canal {g} con argumentos {args} distintos de p")
			kap[clave] += DERIVADA[g]
			puertas[g] += 1
	vis = claves(model)
	sil = {((), o): o for o in model.silent_probs}
	exigir(set(kap) == set(vis) | set(sil), "las claves explicadas no coinciden con los mecanismos del modelo")
	return kap, vis, sil, puertas


def etapa_escala(args):
	nombres = args.instancias or ["d3t3", "hgp10", "d5t3", "d7t3", "bb72"]
	out = {"etapa": "escala", "tasas": RATES, "entorno": entorno(),
		   "fuentes": fuentes("m2_punto_ciego.py", "codes.py", "g4_surface_temporal.py", "g4_hgp_pequeno.py",
							  "g4_bb72.py"),
		   "instancias": {}}
	for nombre in nombres:
		t0 = perf_counter()
		c0, m0, sel = instancia(nombre, RATES[0])
		kap, vis, sil, puertas = kappas(c0, m0, sel, RATES[0])
		kmin = min(kap.values())
		exigir(kmin > 0, f"{nombre}: kappa nulo")
		filas = {}
		for p in RATES:
			_, m, _ = instancia(nombre, p)
			exigir(claves(m) == vis and set(m.silent_probs) == set(o for (_, o) in sil),
				   f"{nombre}: mecanismos distintos a p = {p}")
			rel = []
			for clave, e in vis.items():
				rel.append(float(m.probs[e]) / (float(kap[clave]) * p) - 1.0)
			for clave, o in sil.items():
				rel.append(float(m.silent_probs[o]) / (float(kap[clave]) * p) - 1.0)
			rel = np.abs(np.array(rel))
			filas[repr(p)] = {"max_desviacion_relativa": float(rel.max()),
							  "max_desviacion_relativa_sobre_p": float(rel.max() / p)}
		# Primer orden exacto: la desviación relativa debe decrecer como O(p).
		dev = [filas[repr(p)]["max_desviacion_relativa"] for p in RATES]
		exigir(all(dev[i + 1] < dev[i] for i in range(len(dev) - 1)), f"{nombre}: la desviación no decrece con p")
		exigir(dev[-1] < 1e-3, f"{nombre}: desviación relativa {dev[-1]} a p = 1e-5")
		out["instancias"][nombre] = {
			"mecanismos_visibles": len(vis), "atomos_silenciosos": len(sil),
			"localizaciones_por_canal": dict(puertas),
			"kappa_min": kmin, "kappa_max": max(kap.values()),
			"por_tasa": filas, "segundos": perf_counter() - t0}
		print(nombre, out["instancias"][nombre], flush=True)
	guardar("escala", out, args.salida, args.prueba)


# ---------------------------------------------------------------------------
# Programación dinámica exacta (masas en binary64 positivas, mínimos y alcanzabilidad)
# ---------------------------------------------------------------------------

def firma(model, e, pos, r):
	return sum(1 << pos[d] for d in model.mech_dets[e]) | (int(model.mech_obs[e]) << r)


def dp_sobre(model, PR, mechs, dets, extra=()):
	"""DP sobre los estados (detectores de `dets`, observables). Devuelve masas (tasas x estados),
    pesos mínimos (estados) y el desplazamiento de los observables."""
	pos = {d: j for j, d in enumerate(dets)}
	r = len(dets)
	k = model.num_observables
	n = 1 << (r + k)
	idx = np.arange(n, dtype=np.int64)
	P = np.zeros((PR.shape[0], n))
	P[:, 0] = 1.0
	W = np.full(n, BIG, dtype=np.int64)
	W[0] = 0
	for e in mechs:
		j = idx ^ firma(model, e, pos, r)
		pe = PR[:, e][:, None]
		P = (1.0 - pe) * P + pe * P[:, j]
		W = np.minimum(W, W[j] + 1)
	for sig, pe in extra:
		j = idx ^ (sig << r)
		pe = pe[:, None]
		P = (1.0 - pe) * P + pe * P[:, j]
		W = np.minimum(W, W[j] + 1)
	return P, W, r


def dp_coste01(model, en_U, k):
	"""Mínimo de |X fuera de U| por estado global (mecanismos de U cuestan 0)."""
	nd = model.num_detectors
	n = 1 << (nd + k)
	idx = np.arange(n, dtype=np.int64)
	pos = {d: d for d in range(nd)}
	W = np.full(n, BIG, dtype=np.int64)
	W[0] = 0
	for e in range(model.num_mechanisms):
		j = idx ^ firma(model, e, pos, nd)
		W = np.minimum(W, W[j] + (0 if e in en_U else 1))
	return W


def enumeracion_local(model, PR, isla, cap=16):
	"""Segundo cálculo independiente de la distribución local por enumeración del espacio nulo."""
	H, s, _, _ = idc._build_local_problem(model, isla)
	x0, N = idc._solve_gf2_particular_and_nullspace(H, s)
	exigir(x0 is not None, "isla final sin solución local")
	d = N.shape[0]
	if d > cap:
		return None
	coef = ((np.arange(1 << d, dtype=np.int64)[:, None] >> np.arange(d)) & 1).astype(np.uint8)
	sols = ((coef @ N) & 1) ^ x0[None, :] if d else x0[None, :]
	mech = np.array(isla.mechs, dtype=np.int64)
	om = model.mech_obs[mech].astype(np.int64)
	clase = np.zeros(len(sols), dtype=np.int64)
	for j in range(len(mech)):
		clase ^= np.where(sols[:, j] != 0, om[j], 0)
	p = PR[:, mech]
	logw = sols.astype(float) @ np.log(p / (1 - p)).T + np.log1p(-p).sum(axis=1)[None, :]
	peso = sols.sum(axis=1)
	k = model.num_observables
	Z = np.zeros((PR.shape[0], 1 << k))
	wmin = np.full(1 << k, BIG, dtype=np.int64)
	for c in np.unique(clase):
		sel = clase == c
		Z[:, c] = np.exp(logw[sel]).sum(axis=0)
		wmin[c] = peso[sel].min()
	return Z, wmin, d


def xor_conv(A, B):
	"""Convolución sobre F_2^k de distribuciones (tasas x 2^k)."""
	n = A.shape[1]
	t = np.arange(n)
	return np.einsum("ra,rac->rc", A, B[:, t[:, None] ^ t[None, :]])


def hadamard(k):
	t = np.arange(1 << k)
	return np.array([[(-1) ** bin(a & b).count("1") for b in t] for a in t], dtype=float)


# ---------------------------------------------------------------------------
# Etapa v1
# ---------------------------------------------------------------------------

def frontera_bfs(model, en_U):
	"""L_ext por 0-1 BFS en el grafo levantado (vértice, paridad del observable 0) desde el nodo
    virtual de frontera. Solo para modelos con |∂e| <= 2 y un observable."""
	nd = model.num_detectors
	b = nd
	ady = defaultdict(list)
	for e in range(model.num_mechanisms):
		ds = model.mech_dets[e]
		u, v = (ds[0], b) if len(ds) == 1 else ds
		w = 0 if e in en_U else 1
		par = int(model.mech_obs[e]) & 1
		ady[u].append((v, par, w))
		ady[v].append((u, par, w))
	from collections import deque
	dist = {(b, 0): 0}
	dq = deque([(b, 0)])
	while dq:
		u, pi = dq.popleft()
		du = dist[(u, pi)]
		for v, par, w in ady[u]:
			nodo = (v, pi ^ par)
			nd2 = du + w
			if nd2 < dist.get(nodo, BIG):
				dist[nodo] = nd2
				(dq.appendleft if w == 0 else dq.append)(nodo)
	return dist.get((b, 1), BIG)


def referencias_v1(nombre):
	if nombre == "d3t3":
		path = ROOT / "results" / "g4_surface_d3_t2_t3.json"
		d = json.loads(path.read_text(encoding="utf-8"))
		v = [x for x in d["verification"] if x["rounds"] == 3][0]
		ref = {"sindromes": v["syndromes"], "islas_distintas": v["distinct_local_problems"], "tasas": {}}
		for r, x in v["rates"].items():
			ref["tasas"][float(r)] = {k: [float(a) for a in x["bounds"][k]]
									  for k in ("P_log", "P_fail_and_accept", "P_accept")}
		return ref, {path.name: huella(path)}
	if nombre == "hgp10":
		path = ROOT / "results" / "g4_hgp10_t3.json"
		d = json.loads(path.read_text(encoding="utf-8"))
		pt = d["policy_table"]
		ref = {"sindromes": pt["syndromes"], "aceptados": pt["accepted_syndromes"],
			   "con_fallback": pt["fallback_syndromes"],
			   "islas_por_sindrome": {int(a): b for a, b in pt["islands_per_syndrome"].items()}, "tasas": {}}
		for r, x in d["rates"].items():
			b = x["global_dem"]["bounds"]
			ref["tasas"][float(r)] = {k: [float(a) for a in b[k]] for k in ("P_log", "P_fail_and_accept", "P_accept")}
		return ref, {path.name: huella(path)}
	raise ValueError(nombre)


def cerca(a, ref_intervalo, rel=REL):
	lo, hi = ref_intervalo
	return lo * (1 - rel) - 1e-300 <= a <= hi * (1 + rel) + 1e-300


def v1_instancia(nombre, paso, args):
	t0 = perf_counter()
	model, PR, silent = modelos_por_tasa(nombre)
	nd, k, M = model.num_detectors, model.num_observables, model.num_mechanisms
	R = len(RATES)
	nclases = 1 << k
	growth = idc.IslandGrowth(model)
	decoder = idc.IslandDecoder(model, inner="mlc")
	vacio = np.zeros(nd, dtype=np.uint8)
	shifts = np.arange(nd)
	grafo = k == 1 and max(len(d) for d in model.mech_dets) <= 2
	Hk = hadamard(k)

	# Ley global exacta (en binary64, sumas de términos positivos) y pesos mínimos globales.
	extra = [(sum(1 << o for o in obs), pv) for obs, pv in silent.items()]
	G, Wg, _ = dp_sobre(model, PR, range(M), tuple(range(nd)), extra)
	G = G.reshape(R, nclases, 1 << nd)
	Wg = Wg.reshape(nclases, 1 << nd)
	total = G.sum(axis=(1, 2))
	exigir(np.all(np.abs(total - 1) < 1e-12), f"{nombre}: la ley global no suma 1: {total}")
	log1m = np.log1p(-PR)                       # tasas x M
	log_base_total = log1m.sum(axis=1) + sum(np.log1p(-pv) for pv in silent.values())

	det_mechs_cierre = model.det_mechs

	@lru_cache(maxsize=128)
	def dp_isla(dets, mechs):
		# Hipótesis I2 y cierre: E_i = {e : ∂e ⊆ R_i}.
		dset = set(dets)
		cierre = {e for d in dets for e in det_mechs_cierre[d] if set(model.mech_dets[e]) <= dset}
		exigir(set(mechs) == cierre, f"{nombre}: E_i no es el cierre de R_i")
		return dp_sobre(model, PR, mechs, dets)

	@lru_cache(None)
	def local(dets, mechs, syn):
		isla = idc.Island(dets, mechs, syn, 0)
		out = decoder.decode_shot(vacio, ([isla], 0))
		chat = sum(1 << o for o in np.flatnonzero(out.obs_pred))
		P, W, r = dp_isla(dets, mechs)
		t = sum(1 << j for j, d in enumerate(dets) if (syn >> d) & 1)
		cls = t | (np.arange(nclases) << r)
		Z = P[:, cls]
		w = W[cls]
		alcanzables = tuple(int(c) for c in np.flatnonzero(w < BIG))
		exigir(len(alcanzables) > 0, f"{nombre}: isla sin solución")
		exigir(chat in alcanzables, f"{nombre}: la predicción local no es una solución local")
		ceros_dp = [int(c) for c in range(nclases) if (w[c] >= BIG) != (Z[0, c] == 0.0)]
		exigir(not ceros_dp, f"{nombre}: alcanzabilidad y masa nula no coinciden")
		enum = enumeracion_local(model, PR, isla)
		if enum is not None:
			Ze, we, _ = enum
			exigir(np.array_equal(we, w), f"{nombre}: pesos mínimos locales distintos entre DP y enumeración")
			rel = np.abs(Ze - Z) / np.maximum(Z, 1e-300)
			exigir(np.all(rel[Z > 0] < 1e-9) and np.all(Ze[Z == 0] == 0), f"{nombre}: masas locales distintas")
		estructural = len(alcanzables) == 1
		return {"chat": chat, "pf": out.max_post_fail, "fb": out.mle_fallbacks, "Z": Z, "w": w,
				"alcanzables": alcanzables, "estructural": estructural, "enumerada": enum is not None}

	acum = {key: np.zeros(R) for key in ("PG", "PGB", "PS", "PSB", "A", "AF", "AF_S", "AF_ciego",
										 "AF_score0", "A_ciego")}
	delta_masa = defaultdict(lambda: np.zeros(R))
	pend = defaultdict(list)            # Delta -> [log10 P(B|s) a 1e-4 menos a 1e-5]
	cuentas = Counter()
	islas_por_sindrome = Counter()
	lext = Counter()
	lext_comprobados = 0
	union_comprobadas = 0
	decode_comprobados = 0
	max_rel_S = 0.0
	max_rel_qxor = 0.0
	max_rel_identidad = 0.0
	regimen0_min_PB = np.full(R, np.inf)
	sindromes = range(0, 1 << nd, paso)
	for s in sindromes:
		bits = ((s >> shifts) & 1).astype(np.uint8)
		islas, _ = growth.grow(bits)
		islas_por_sindrome[len(islas)] += 1
		# I1 (disjuntas) e I3 (cobertura).
		vistos = set()
		for isl in islas:
			exigir(not (vistos & set(isl.dets)), f"{nombre}: islas no disjuntas en s = {s}")
			vistos |= set(isl.dets)
		exigir({int(d) for d in np.flatnonzero(bits)} <= vistos, f"{nombre}: cobertura fallida en s = {s}")
		infos = [local(isl.dets, isl.mechs, isl.syn_mask) for isl in islas]
		U = set()
		for isl in islas:
			exigir(not (U & set(isl.mechs)), f"{nombre}: E_i no disjuntos en s = {s}")
			U |= set(isl.mechs)
		chat = 0
		size, pf, fb = 0, 0.0, 0
		for isl, inf in zip(islas, infos):
			chat ^= inf["chat"]
			size = max(size, len(isl.dets))
			fb += inf["fb"]
			if math.isnan(inf["pf"]):
				pf = float("nan")
			elif not math.isnan(pf) and inf["pf"] > pf:
				pf = inf["pf"]
		acepta = bool(ACEPTA(size, pf, fb))
		if s % 61 == 0:
			res = decoder.decode_shot(bits)
			exigir(sum(1 << o for o in np.flatnonzero(res.obs_pred)) == chat, f"{nombre}: XOR local distinto del bloque")
			exigir(bool(ACEPTA(res.max_island_dets, res.max_post_fail, res.mle_fallbacks)) == acepta,
				   f"{nombre}: aceptación distinta en s = {s}")
			decode_comprobados += 1
		# Invariancia del cero frente a los priors (por isla).
		for inf in infos:
			if inf["fb"]:
				cuentas["islas_fallback_estructural" if inf["estructural"] else "islas_fallback_mezcladas"] += 1
				continue
			cero = inf["pf"] == 0.0
			if inf["estructural"] and cero:
				cuentas["islas_cero_estructural"] += 1
			elif inf["estructural"]:
				raise Discrepancia(f"{nombre}: cero estructural con pfail {inf['pf']} en s = {s}")
			elif cero:
				cuentas["islas_cero_binary64_no_estructural"] += 1
			else:
				cuentas["islas_mezcladas"] += 1
		ciego = all(inf["estructural"] for inf in infos)
		score0 = all((not inf["fb"]) and inf["pf"] == 0.0 for inf in infos)
		# Factorización: masa en el soporte local por clase lógica.
		conv = np.zeros((R, nclases))
		conv[:, 0] = 1.0
		eps_hat = np.ones((R, nclases))
		q = []
		for inf in infos:
			conv = xor_conv(conv, inf["Z"])
			tot = inf["Z"].sum(axis=1)
			q.append(1.0 - inf["Z"][:, inf["chat"]] / tot)
			eps = inf["Z"][:, np.arange(nclases) ^ inf["chat"]] / tot[:, None]
			eps_hat *= eps @ Hk.T
		log_base = log_base_total - (log1m[:, sorted(U)].sum(axis=1) if U else 0.0)
		S = np.exp(log_base)[:, None] * conv
		Gs = G[:, :, s]
		exigir(np.all(S <= Gs * (1 + 1e-11) + 1e-300), f"{nombre}: masa del soporte mayor que la global en s = {s}")
		falla = np.arange(nclases) != chat
		PS_, PG_ = S.sum(axis=1), Gs.sum(axis=1)
		PSB, PGB = S[:, falla].sum(axis=1), Gs[:, falla].sum(axis=1)
		exigir(np.all(PGB - PSB <= (PG_ - PS_) + 1e-13 * PG_), f"{nombre}: masa exterior fallida > exterior")
		# q_XOR: convolución frente a la fórmula (Walsh-Hadamard y, con k = 1, el producto).
		qx_conv = PSB / PS_
		qx_wh = 1.0 - eps_hat.sum(axis=1) / nclases
		dif = np.abs(qx_conv - qx_wh)
		exigir(np.all(dif <= 1e-13 + 1e-9 * qx_conv), f"{nombre}: q_XOR distinto de la fórmula en s = {s}")
		if k == 1 and q:
			qx_prod = 0.5 * (1.0 - np.prod([1.0 - 2.0 * qi for qi in q], axis=0))
			exigir(np.all(np.abs(qx_prod - qx_conv) <= 1e-13 + 1e-9 * qx_conv), f"{nombre}: q_XOR (k = 1)")
			exigir(np.all(qx_conv <= np.sum(q, axis=0) * (1 + 1e-9) + 1e-300), f"{nombre}: cota de unión")
		max_rel_qxor = max(max_rel_qxor, float(np.max(dif / np.maximum(qx_conv, 1e-300))) if np.any(qx_conv > 1e-14) else 0.0)
		# Identidad del teorema 2.
		ext = PG_ - PS_
		delta = ext / PG_
		cond_ext = np.where(ext > 0, (PGB - PSB) / np.where(ext > 0, ext, 1.0), 0.0)
		lhs = PGB / PG_
		rhs = (PS_ / PG_) * qx_conv + delta * cond_ext
		rel_id = np.abs(lhs - rhs) / np.maximum(lhs, 1e-300)
		exigir(np.all(np.abs(lhs - rhs) <= 1e-15 + 1e-9 * lhs), f"{nombre}: identidad violada en s = {s}")
		max_rel_identidad = max(max_rel_identidad, float(np.max(np.where(lhs > 1e-14, rel_id, 0.0))))
		# Corolario 2: en el punto ciego la masa fallida en el soporte es exactamente 0.
		if ciego:
			exigir(np.all(S[:, falla] == 0.0), f"{nombre}: masa fallida en el soporte con q_i = 0 en s = {s}")
		# Unión independiente: DP sobre U en los detectores de las islas (muestra).
		if len(islas) >= 2 and (s % 97 == 0 or (ciego and acepta and s % 13 == 0)):
			dets_u = tuple(sorted(vistos))
			Pu, _, ru = dp_sobre(model, PR, sorted(U), dets_u)
			tu = sum(1 << j for j, d in enumerate(dets_u) if bits[d])
			Su = np.exp(log_base)[:, None] * Pu[:, tu | (np.arange(nclases) << ru)]
			rel = np.abs(Su - S) / np.maximum(S, 1e-300)
			exigir(np.all(rel[S > 0] < 1e-9) and np.all(Su[S == 0] == 0), f"{nombre}: unión distinta de la convolución")
			max_rel_S = max(max_rel_S, float(rel[S > 0].max()) if np.any(S > 0) else 0.0)
			union_comprobadas += 1
		# Hueco exterior (en el punto ciego w_ext,fail = mínimo fallido global) y L_ext.
		if ciego:
			wg = int(Wg[:, s].min())
			wf = int(Wg[falla, s].min()) if np.any(Wg[falla, s] < BIG) else None
			if wf is not None and acepta:
				D = wf - wg
				exigir(D >= 0, "Delta negativo")
				delta_masa[D] += PGB
				PB = PGB / PG_
				if PB[2] > 0 and PB[3] > 0:
					pend[D].append(float(np.log10(PB[2] / PB[3])))
				if D == 0:
					regimen0_min_PB = np.minimum(regimen0_min_PB, PB)
			if grafo and acepta and wf is not None:
				L = frontera_bfs(model, U)
				exigir(L <= wf, f"{nombre}: L_ext > w_ext,fail en s = {s}")
				lext[(L, wf - wg if wf is not None else None)] += 1
				if nd <= 20:
					Wc = dp_coste01(model, U, k).reshape(nclases, 1 << nd)
					L_fallo = int(Wc[falla, s].min())
					L_ciclo = int(Wc[1:, 0].min())
					exigir(L == L_fallo == L_ciclo, f"{nombre}: L_ext distinto (BFS {L}, fallo {L_fallo}, ciclo {L_ciclo})")
					lext_comprobados += 1
		acum["PG"] += PG_
		acum["PGB"] += PGB
		acum["PS"] += PS_
		acum["PSB"] += PSB
		if acepta:
			acum["A"] += PG_
			acum["AF"] += PGB
			acum["AF_S"] += PSB
			if ciego:
				acum["AF_ciego"] += PGB
				acum["A_ciego"] += PG_
			if score0:
				acum["AF_score0"] += PGB
		cuentas["sindromes"] += 1
		cuentas["aceptados"] += acepta
		cuentas["aceptados_ciegos"] += acepta and ciego
		cuentas["aceptados_score0"] += acepta and score0
		cuentas["con_fallback"] += fb > 0
	info_cache = local.cache_info()
	resultado = {
		"detectores": nd, "observables": k, "mecanismos": M, "atomos_silenciosos": len(silent),
		"paso": paso, "cuentas": dict(cuentas), "islas_por_sindrome": dict(islas_por_sindrome),
		"islas_distintas": info_cache.currsize,
		"comprobaciones": {"union_dp": union_comprobadas, "decode_shot_completo": decode_comprobados,
						   "L_ext_dp_generica": lext_comprobados,
						   "max_rel_convolucion_vs_union": max_rel_S, "max_rel_qxor": max_rel_qxor,
						   "max_rel_identidad": max_rel_identidad},
		"tasas": {},
		"L_ext_y_Delta_aceptados_ciegos": {f"L={a},Delta={b}": c for (a, b), c in sorted(lext.items(), key=str)},
		"pendiente_log10_PB_1e-4_sobre_1e-5": {int(D): {"n": len(v), "min": min(v), "max": max(v)}
											  for D, v in sorted(pend.items())},
		"segundos": perf_counter() - t0,
	}
	for i, p in enumerate(RATES):
		fila = {key: float(val[i]) for key, val in acum.items()}
		fila["riesgo"] = fila["AF"] / fila["A"]
		fila["fraccion_AF_en_punto_ciego"] = fila["AF_ciego"] / fila["AF"] if fila["AF"] else None
		fila["fraccion_AF_exterior"] = (fila["AF"] - fila["AF_S"]) / fila["AF"] if fila["AF"] else None
		fila["AF_por_Delta"] = {int(D): float(v[i]) for D, v in sorted(delta_masa.items())}
		fila["min_P_B_dado_s_regimen_Delta0"] = float(regimen0_min_PB[i]) if np.isfinite(regimen0_min_PB[i]) else None
		resultado["tasas"][repr(p)] = fila
	return resultado


def etapa_v1(args):
	out = {"etapa": "v1", "regla": RULE, "tasas": RATES, "entorno": entorno(),
		   "fuentes": fuentes("m2_punto_ciego.py", "island_decoder.py", "codes.py", "certified_postsel_demo.py",
							  "g4_surface_temporal.py", "g4_hgp_pequeno.py"),
		   "referencias": {}, "instancias": {}}
	nombres = args.instancias or ["d3t3", "hgp10"]
	for nombre in nombres:
		paso = args.paso if args.prueba else 1
		res = v1_instancia(nombre, paso, args)
		if paso == 1:
			ref, hs = referencias_v1(nombre)
			out["referencias"].update(hs)
			reg = {}
			exigir(res["cuentas"]["sindromes"] == ref["sindromes"], f"{nombre}: número de síndromes")
			if "islas_distintas" in ref:
				reg["islas_distintas"] = [res["islas_distintas"], ref["islas_distintas"]]
				exigir(res["islas_distintas"] == ref["islas_distintas"], f"{nombre}: islas distintas {reg}")
			if "aceptados" in ref:
				reg["aceptados"] = [res["cuentas"]["aceptados"], ref["aceptados"]]
				reg["con_fallback"] = [res["cuentas"]["con_fallback"], ref["con_fallback"]]
				reg["islas_por_sindrome"] = [res["islas_por_sindrome"], ref["islas_por_sindrome"]]
				exigir(reg["aceptados"][0] == reg["aceptados"][1] and reg["con_fallback"][0] == reg["con_fallback"][1]
					   and res["islas_por_sindrome"] == ref["islas_por_sindrome"], f"{nombre}: tabla de política {reg}")
			for p in RATES:
				fila = res["tasas"][repr(p)]
				r = ref["tasas"][p]
				for mio, suyo in (("PGB", "P_log"), ("AF", "P_fail_and_accept"), ("A", "P_accept")):
					ok = cerca(fila[mio], r[suyo])
					reg[f"{suyo}@{p}"] = [fila[mio], r[suyo], ok]
					exigir(ok, f"{nombre}: regresión {suyo} a p = {p}: {fila[mio]} frente a {r[suyo]}")
			res["regresion"] = reg
		out["instancias"][nombre] = res
		print(nombre, json.dumps({k: v for k, v in res.items() if k in ("cuentas", "comprobaciones", "segundos")},
								 default=_json), flush=True)
	guardar("v1", out, args.salida, args.prueba)


# ---------------------------------------------------------------------------
# Análisis por historia (d5, d7, BB72): islas, punto ciego, segmentos exteriores, Delta, L_ext
# ---------------------------------------------------------------------------

def ciclos_cortos(model, B):
	"""Cuenta los ciclos no triviales (∂Z = 0, l(Z) != 0) de peso <= B (B <= 4). Si no hay, la búsqueda
    de explicaciones por detectores encendidos encuentra el mínimo de cada clase hasta peso B."""
	mm = [sum(1 << d for d in ds) for ds in model.mech_dets]
	mo = [int(x) for x in model.mech_obs]
	m = len(mm)
	malos = 0
	simples = defaultdict(list)
	for e in range(m):
		simples[mm[e]].append(e)
	for lst in simples.values():                         # peso 2: misma columna, distinta marca
		malos += sum(1 for a, b in itertools.combinations(lst, 2) if mo[a] != mo[b])
	pares = defaultdict(list)
	for a in range(m):
		for b in range(a + 1, m):
			x = mm[a] ^ mm[b]
			if B >= 3:
				for c in simples.get(x, ()):
					if c != a and c != b and (mo[a] ^ mo[b] ^ mo[c]):
						malos += 1
			if B >= 4:
				pares[x].append((a, b, mo[a] ^ mo[b]))
	if B >= 4:
		for lst in pares.values():
			for (a, b, o1), (c, d, o2) in itertools.combinations(lst, 2):
				if o1 != o2 and len({a, b, c, d}) == 4:
					malos += 1
	return malos


class Analizador:
	"""Estructura de un síndrome y de una historia frente a la política congelada (sin modificarla)."""

	def __init__(self, model, decoder, growth):
		self.model = model
		self.decoder = decoder
		self.growth = growth
		self.nd = model.num_detectors
		self.k = model.num_observables
		self.mm = [sum(1 << d for d in ds) for ds in model.mech_dets]
		self.mo = [int(x) for x in model.mech_obs]
		self.dm = [tuple(x) for x in model.det_mechs]
		self.sup = [len(ds) for ds in model.mech_dets]
		self.maxsup = max(self.sup)
		self.grafo = self.k == 1 and self.maxsup <= 2
		self.vacio = np.zeros(self.nd, dtype=np.uint8)
		self.vecinos = [set() for _ in range(self.nd)]
		self.borde_marcado = 0
		self.borde_sin_marca = 0
		for e, ds in enumerate(model.mech_dets):
			if len(ds) == 2:
				a, b = ds
				self.vecinos[a].add(b)
				self.vecinos[b].add(a)
			elif len(ds) == 1:
				if self.mo[e]:
					self.borde_marcado |= 1 << ds[0]
				else:
					self.borde_sin_marca |= 1 << ds[0]
		if self.grafo:
			b = self.nd
			self.ady = [[] for _ in range(self.nd + 1)]
			for e, ds in enumerate(model.mech_dets):
				u, v = (ds[0], b) if len(ds) == 1 else ds
				self.ady[u].append((v, self.mo[e] & 1, e))
				self.ady[v].append((u, self.mo[e] & 1, e))
		self.c_isla = {}
		self.c_sind = {}

	# -- islas --------------------------------------------------------------
	def isla(self, isl):
		clave = (isl.dets, isl.mechs, isl.syn_mask)
		v = self.c_isla.get(clave)
		if v is not None:
			return v
		out = self.decoder.decode_shot(self.vacio, ([isl], 0))
		chat = sum(1 << int(o) for o in np.flatnonzero(out.obs_pred))
		H, s, _, _ = idc._build_local_problem(self.model, isl)
		x0, N = idc._solve_gf2_particular_and_nullspace(H, s)
		exigir(x0 is not None, "isla final sin solución local")
		d = N.shape[0]
		if d <= 16:
			coef = ((np.arange(1 << d, dtype=np.int64)[:, None] >> np.arange(d)) & 1).astype(np.uint8)
			sols = (((coef @ N) & 1) ^ x0[None, :]) if d else x0[None, :]
			om = np.array([self.mo[e] for e in isl.mechs], dtype=np.int64)
			clase = np.zeros(len(sols), dtype=np.int64)
			for j in range(len(isl.mechs)):
				clase ^= np.where(sols[:, j] != 0, om[j], 0)
			peso = sols.sum(axis=1).astype(np.int64)
			wmin = {int(c): int(peso[clase == c].min()) for c in np.unique(clase)}
		else:
			wmin = None
		v = {"chat": chat, "pf": float(out.max_post_fail), "fb": int(out.mle_fallbacks), "nulidad": d, "wmin": wmin}
		if wmin is not None:
			exigir(chat in wmin, "la predicción local no es una clase de solución local")
			v["estructural"] = len(wmin) == 1
		else:
			v["estructural"] = None
		if len(self.c_isla) > 300000:
			self.c_isla.clear()
		self.c_isla[clave] = v
		return v

	# -- búsqueda de explicaciones de peso <= B -------------------------------
	def minimos(self, s, B, U):
		best = {}
		mm, mo, dm, maxsup = self.mm, self.mo, self.dm, self.maxsup

		def rec(s, B, usados, clase, dentro):
			if s == 0:
				key = (clase, dentro)
				w = len(usados)
				if w < best.get(key, BIG):
					best[key] = w
				return
			if B == 0 or (s.bit_count() + maxsup - 1) // maxsup > B:
				return
			x = (s & -s).bit_length() - 1
			for e in dm[x]:
				if e in usados:
					continue
				rec(s ^ mm[e], B - 1, usados | {e}, clase ^ mo[e], dentro and (e in U))

		rec(s, B, frozenset(), 0, True)
		return best

	def L_ext(self, U):
		"""0-1 BFS en el grafo levantado (vértice, paridad) desde el nodo virtual de frontera."""
		from collections import deque
		b = self.nd
		dist = {(b, 0): 0}
		dq = deque([(b, 0)])
		ady = self.ady
		while dq:
			u, pi = dq.popleft()
			du = dist[(u, pi)]
			if (u, pi) == (b, 1):
				return du
			for v, par, e in ady[u]:
				w = 0 if e in U else 1
				nodo = (v, pi ^ par)
				if du + w < dist.get(nodo, BIG):
					dist[nodo] = du + w
					(dq.appendleft if w == 0 else dq.append)(nodo)
		return dist.get((b, 1), BIG)

	# -- síndrome --------------------------------------------------------------
	def sindrome(self, s, B, con_busqueda=True):
		clave = (s, B, con_busqueda)
		v = self.c_sind.get(clave)
		if v is not None:
			return v
		bits = np.fromiter(((s >> d) & 1 for d in range(self.nd)), dtype=np.uint8, count=self.nd)
		islas, _ = self.growth.grow(bits)
		infos = [self.isla(i) for i in islas]
		U = set()
		R = 0
		isla_de = {}
		for j, isl in enumerate(islas):
			exigir(not (R & sum(1 << d for d in isl.dets)), "islas no disjuntas")
			exigir(not (U & set(isl.mechs)), "E_i no disjuntos")
			U |= set(isl.mechs)
			for d in isl.dets:
				R |= 1 << d
				isla_de[d] = j
		exigir(s & ~R == 0, "cobertura fallida")
		chat = 0
		size, pf, fb = 0, 0.0, 0
		for isl, inf in zip(islas, infos):
			chat ^= inf["chat"]
			size = max(size, len(isl.dets))
			fb += inf["fb"]
			if math.isnan(inf["pf"]):
				pf = float("nan")
			elif not math.isnan(pf) and inf["pf"] > pf:
				pf = inf["pf"]
		acepta = bool(ACEPTA(size, pf, fb))
		ciego = all(inf["estructural"] for inf in infos) if acepta else None
		w_loc = sum(min(inf["wmin"].values()) for inf in infos) if acepta else None
		v = {"islas": islas, "infos": infos, "U": U, "R": R, "isla_de": isla_de, "chat": chat, "acepta": acepta,
			 "ciego": ciego, "w_loc": w_loc, "z": size, "score0": acepta and all(inf["pf"] == 0.0 for inf in infos)}
		if acepta and self.grafo:
			v["L_ext"] = self.L_ext(U)
		if acepta and con_busqueda:
			best = self.minimos(s, B, U)
			if s == 0:
				# La búsqueda se para con el síndrome vacío y no ve ciclos lógicos. Para s != 0 eso solo omite
				# ciclos de peso <= B - 1, que no existen (ciclos_cortos); para s = 0 se añade el mínimo exacto.
				exigir(self.grafo, "s = 0 con búsqueda fuera de un DEM gráfico")
				Lmin = self.L_ext(set())
				if Lmin <= B:
					best[(1, False)] = Lmin
			exigir(best, "ninguna explicación de peso <= B")
			v["w_global"] = min(best.values())
			dentro = [w for (c, d), w in best.items() if d]
			if w_loc <= B:
				exigir(dentro and min(dentro) == w_loc, f"w_loc de la búsqueda ({dentro}) distinto del local ({w_loc})")
			else:
				exigir(not dentro, "explicación local más ligera que la suma de mínimos locales")
			fuera_falla = [w for (c, d), w in best.items() if not d and c != chat]
			v["w_ext_fail"] = min(fuera_falla) if fuera_falla else None
			v["Delta"] = (v["w_ext_fail"] - v["w_global"]) if fuera_falla else None
		if len(self.c_sind) > 200000:
			self.c_sind.clear()
		self.c_sind[clave] = v
		return v

	# -- historia --------------------------------------------------------------
	def historia(self, X, s, verdadero, pred):
		B = len(X)
		S = self.sindrome(s, B)
		exigir(S["acepta"], "historia aceptada por el motor y rechazada por el decodificador")
		exigir(S["chat"] == pred, "predicción del motor distinta de la del decodificador")
		falla = verdadero != pred
		U, R, isla_de, islas = S["U"], S["R"], S["isla_de"], S["islas"]
		Xext = [e for e in X if e not in U]
		omitidos, resto = [], []
		for e in Xext:
			ds = self.model.mech_dets[e]
			if all(d in isla_de for d in ds) and len({isla_de[d] for d in ds}) == 1:
				omitidos.append(e)
			else:
				resto.append(e)
		# Segmentos: unión por detectores exteriores compartidos.
		padre = {e: e for e in resto}

		def raiz(e):
			while padre[e] != e:
				padre[e] = padre[padre[e]]
				e = padre[e]
			return e
		por_det = defaultdict(list)
		for e in resto:
			for d in self.model.mech_dets[e]:
				if d not in isla_de:
					por_det[d].append(e)
		for lst in por_det.values():
			for e in lst[1:]:
				padre[raiz(e)] = raiz(lst[0])
		segs = defaultdict(list)
		for e in resto:
			segs[raiz(e)].append(e)
		cats, directos, tamanos_tocados = [], 0, []
		for C in segs.values():
			borde = 0
			for e in C:
				borde ^= self.mm[e]
			exigir(borde & ~R == 0, "un segmento exterior tiene borde fuera de las islas")
			J = {isla_de[d] for e in C for d in self.model.mech_dets[e] if d in isla_de}
			frontera = any(self.sup[e] == 1 for e in C)
			cat = "b" if len(J) >= 2 else ("a" if frontera else "c")
			cats.append(cat)
			if len(C) == 1 and all(d in isla_de for d in self.model.mech_dets[C[0]]):
				exigir(cat == "b", "puente directo fuera de (b)")
				directos += 1
			tamanos_tocados.extend(len(islas[j].dets) for j in J)
		if S["ciego"] and falla and self.grafo:
			exigir(len(Xext) >= S["L_ext"], "|X fuera de U| < L_ext en el punto ciego")
		# Forma de la región mayor (s = 0, desde el peso d: no hay islas; X es un ciclo lógico exterior).
		if islas:
			mayor = max(islas, key=lambda i: (len(i.dets), i.dets))
			dset = set(mayor.dets)
			bola = any(dset == ({y} | self.vecinos[y]) for y in dset)
			rmask = sum(1 << d for d in mayor.dets)
		else:
			exigir(s == 0 and not U, "historia sin islas con síndrome no vacío")
			mayor, bola, rmask = None, False, 0
		return {
			"falla": falla, "ciego": S["ciego"], "score0": S["score0"], "z": S["z"], "n_islas": len(islas),
			"w_loc": S["w_loc"], "w_global": S.get("w_global"), "w_ext_fail": S.get("w_ext_fail"),
			"Delta": S.get("Delta"), "L_ext": S.get("L_ext"), "x_ext": len(Xext), "omitidos": len(omitidos),
			"categorias": "".join(sorted(cats)), "puentes_directos": directos,
			"z_tocada": max(tamanos_tocados, default=0), "mayor_tocada": any(len(islas[j].dets) == S["z"] for j in
																			 {isla_de[d] for e in resto for d in self.model.mech_dets[e] if d in isla_de}),
			"bola": bola, "encendidos_mayor": (s & rmask).bit_count(), "ticks_mayor": mayor.ticks if mayor is not None else None,
			"borde_marcado": bool(rmask & self.borde_marcado), "borde_sin_marca": bool(rmask & self.borde_sin_marca)}


# ---------------------------------------------------------------------------
# Etapas d5 y d7 (motores de G4 importados sin modificar)
# ---------------------------------------------------------------------------

AN = None


def _iniciar_sup(nombre_motor, dll, k, cls, of, e_llr, C, semilla, diag):
	import importlib
	global AN
	E = importlib.import_module(nombre_motor)
	E._iniciar(dll, k, cls, of, e_llr, C, semilla)
	AN = Analizador(E.W["model"], E.W["decoder"], E.W["growth"])
	AN.E = E
	AN.diag = diag
	if diag == "cota":
		AN.aristas = grafo_aristas(E.W["model"])


def _masas(of, bases, X):
	return [bases[i] * math.prod(float(of[p][e]) for e in X) for i, p in enumerate(RATES)]


def _diag_fila(s):
	S = AN.sindrome(s, 0, con_busqueda=False)
	exigir(S["acepta"], "bloque aceptado por el motor y rechazado por el decodificador")
	return S["L_ext"], S["w_loc"], S["ciego"]


# ---------------------------------------------------------------------------
# Regla diagnóstica L_ext <= 1: prueba vectorizada y conteos exactos por composición
# ---------------------------------------------------------------------------

def grafo_aristas(model):
	"""Extremos y marca de cada mecanismo de un DEM gráfico; el extremo nd es el nodo virtual de frontera."""
	nd = model.num_detectors
	exigir(all(1 <= len(ds) <= 2 for ds in model.mech_dets), "DEM no gráfico")
	exigir(all(len(ds) == 1 for ds, o in zip(model.mech_dets, model.mech_obs) if o), "marca lógica fuera del borde")
	eu = np.array([ds[0] for ds in model.mech_dets], dtype=np.intp)
	ev = np.array([ds[1] if len(ds) == 2 else nd for ds in model.mech_dets], dtype=np.intp)
	el = np.array([int(o) & 1 for o in model.mech_obs], dtype=np.int8)
	return eu, ev, el


def islas_por_detector(regiones, nd):
	"""Índice de isla de cada detector a partir de las regiones del motor (-1 fuera; columna nd: frontera, -2)."""
	n, R = regiones.shape[:2]
	isl = np.full((n, nd + 1), -1, dtype=np.int16)
	isl[:, nd] = -2
	if R == 0 or n == 0:
		return isl
	bits = np.unpackbits(np.ascontiguousarray(regiones).view(np.uint8).reshape(n, R, -1), axis=2,
						 bitorder="little")[:, :, :nd]
	cuantas = bits.sum(axis=1)
	exigir(int(cuantas.max(initial=0)) <= 1, "regiones del motor no disjuntas")
	isl[:, :nd] = np.where(cuantas > 0, bits.argmax(axis=1), -1)
	return isl


def lext_le1(isl, eu, ev, el, nd):
	"""(L_ext = 0, L_ext <= 1) por fila. U = cierre de las islas. Se propaga la paridad φ desde la frontera por
    aristas de U; L_ext = 0 si una arista de U cierra un ciclo impar, y L_ext <= 1 si además una arista exterior
    con los dos extremos alcanzados cierra un ciclo impar (el ciclo lógico pasa por la frontera)."""
	n = isl.shape[0]
	iu, iv = isl[:, eu], isl[:, ev]
	inU = (iu >= 0) & ((ev == nd)[None, :] | (iu == iv))
	phi = np.full((n, nd + 1), -1, dtype=np.int8)
	phi[:, nd] = 0
	activas = np.flatnonzero(inU.any(axis=0)).tolist()
	cambio = True
	while cambio:
		cambio = False
		for j in activas:
			m = inU[:, j]
			a, b, lj = int(eu[j]), int(ev[j]), el[j]
			pa, pb = phi[:, a], phi[:, b]
			t = m & (pa >= 0) & (pb < 0)
			if t.any():
				phi[t, b] = pa[t] ^ lj
				cambio = True
			t = m & (pb >= 0) & (pa < 0)
			if t.any():
				phi[t, a] = pb[t] ^ lj
				cambio = True
	pu, pv = phi[:, eu], phi[:, ev]
	impar = (pu >= 0) & (pv >= 0) & ((pu ^ pv ^ el[None, :]) == 1)
	return (inU & impar).any(axis=1), ((~inU) & impar).any(axis=1)


def _cota_lote(k, s, u, true, rank, valores, cuenta):
	"""Bloques aceptados de punto ciego estructural (native < 2) y, entre ellos, los de L_ext <= 1: conteos
    enteros por (fallo, composición), con una muestra contrastada con la BFS 0-1 sobre el decodificador."""
	E, W = AN.E, AN.E.W
	res = E.procesar(s, u, true, rank, valores)
	native, cat = res[0], res[3]
	if len(res) > 6:
		acept = cat < 2
		exigir(np.array_equal(res[6][acept] == E.CERO, native[acept] < 2),
			   "score 0 exacto distinto de punto ciego estructural")
	NC = W["NC"]
	if "D" not in cuenta:
		cuenta["D"] = np.zeros((2, NC), dtype=np.int64)
		cuenta["ciegos"] = np.zeros((2, NC), dtype=np.int64)
		cuenta["muestra"] = np.zeros(2, dtype=np.int64)
	sel = np.flatnonzero(native < 2)
	if len(sel) == 0:
		return len(s)
	f = cat[sel].astype(np.int64)
	exigir(bool(np.all(f < 2)), "punto ciego estructural no aceptado")
	_, _, _, regiones = ge_classify(W["lib"], s[sel], u[sel])
	cero, uno = lext_le1(islas_por_detector(regiones, AN.nd), *AN.aristas, AN.nd)
	exigir(not cero.any(), "punto ciego estructural con L_ext = 0")
	r = rank[sel]
	for ff in (0, 1):
		cuenta["ciegos"][ff] += np.bincount(r[f == ff], minlength=NC)
		cuenta["D"][ff] += np.bincount(r[(f == ff) & uno], minlength=NC)
	for g, mask in ((0, uno), (1, ~uno)):
		idx = np.flatnonzero(mask)
		if len(idx):
			for j in np.unique(idx[np.linspace(0, len(idx) - 1, min(3, len(idx))).astype(np.intp)]).tolist():
				S = AN.sindrome(ge_number(s[sel[j]]), 0, con_busqueda=False)
				exigir(S["acepta"] and S["ciego"], "muestra: no es un punto ciego aceptado")
				exigir((S["L_ext"] <= 1) == bool(uno[j]), "L_ext vectorizada distinta de la BFS 0-1")
				cuenta["muestra"][g] += 1
	return len(s)


def ge_classify(lib, s, u):
	import g4_espacial as ge
	return ge.classify(lib, s, u, True)


def _procesar_lote(k, X_cols, s, u, true, rank, valores, of, bases, salida, diag):
	E, W = AN.E, AN.E.W
	if AN.diag == "cota":
		return _cota_lote(k, s, u, true, rank, valores, diag)
	res = E.procesar(s, u, true, rank, valores)
	native, tick, conn, cat, pred, keep = res[:6]
	nivel = res[6] if len(res) > 6 else None
	zmot = res[7] if len(res) > 7 else None
	af = np.flatnonzero(cat == 1)
	if len(af):
		if nivel is not None:
			E.contrastar(s, u, native, tick, conn, pred, keep, nivel, zmot, af)
		else:
			E.contrastar(s, u, native, tick, conn, pred, keep, af)
	for j in af.tolist():
		X = tuple(int(c[j]) for c in X_cols)
		sj = ge_number(s[j])
		h = AN.historia(X, sj, int(true[j]), int(pred[j]))
		exigir(h["falla"], "fila AF que no falla")
		if nivel is not None:
			exigir((int(nivel[j]) == AN.E.CERO) == bool(h["ciego"]),
				   "punto ciego estructural distinto de score 0 exacto")
			exigir(int(zmot[j]) == h["z"], "z del motor distinto del de las islas")
		h["X"] = X
		h["s"] = sj
		h["masas"] = [float(valores[p][j]) * bases[i] for i, p in enumerate(RATES)]
		h["peso"] = k
		salida.append(h)
	if diag is not None and nivel is not None:
		sel = np.flatnonzero((cat < 2) & (nivel == AN.E.CERO))
		for j in sel.tolist():
			L, wl, ciego = _diag_fila(ge_number(s[j]))
			exigir(ciego, "score 0 exacto sin punto ciego estructural")
			clave = (k, int(cat[j]), int(L), int(wl))
			v = diag.get(clave)
			if v is None:
				v = diag[clave] = [0, 0.0, 0.0, 0.0, 0.0]
			v[0] += 1
			for i, p in enumerate(RATES):
				v[1 + i] += float(valores[p][j]) * bases[i]
	return len(s)


def ge_number(x):
	import g4_espacial as ge
	return ge.number(x)


def tarea_sup(args):
	k, tareas, of, bases, diag_on = args
	E, W = AN.E, AN.E.W
	t0 = perf_counter()
	E._reiniciar()
	T, masks, obs, cls, BIN = (W[x] for x in ("T", "masks", "obs", "cls", "BIN"))
	salida, diag = [], ({} if diag_on else None)
	historias = 0
	for b, r0, r1 in tareas:
		filas_t = T[r0:r1].astype(np.intp)
		c0, c1, c2 = filas_t[:, 0], filas_t[:, 1], filas_t[:, 2]
		n = len(filas_t)
		sb = masks[c0] ^ masks[c1] ^ masks[c2]
		ub = masks[c0] | masks[c1] | masks[c2]
		lb = obs[c0] ^ obs[c1] ^ obs[c2]
		ob = {p: of[p][c0] * of[p][c1] * of[p][c2] for p in RATES}
		if k == 3:
			rank = E.rango(np.sort(np.column_stack([cls[c0], cls[c1], cls[c2]]), axis=1), BIN)
			historias += _procesar_lote(k, (c0, c1, c2), sb, ub, lb, rank, ob, of, bases, salida, diag)
			continue
		sb, ub, lb = sb ^ masks[b], ub | masks[b], lb ^ obs[b]
		ob = {p: ob[p] * of[p][b] for p in RATES}
		s4 = np.sort(np.column_stack([np.full(n, cls[b]), cls[c0], cls[c1], cls[c2]]), axis=1)
		if k == 4:
			historias += _procesar_lote(k, (np.full(n, b), c0, c1, c2), sb, ub, lb, E.rango(s4, BIN), ob, of, bases,
										salida, diag)
			continue
		# Peso 5: {a < b < c < d < e}, con el mismo rango por inserción que tarea_bloque del motor de G4.
		INS = W["INS"]
		A = BIN[s4 + np.arange(4), np.arange(1, 5)]
		B = BIN[s4 + np.arange(4) + 1, np.arange(2, 6)]
		R = np.concatenate([np.zeros((n, 1), np.int64), np.cumsum(A, axis=1)], axis=1) + \
			np.concatenate([np.cumsum(B[:, ::-1], axis=1)[:, ::-1], np.zeros((n, 1), np.int64)], axis=1)
		filas_n = np.arange(n)
		for a in range(b):
			ca = int(cls[a])
			pos = (s4 <= ca).sum(axis=1)
			historias += _procesar_lote(k, (np.full(n, a), np.full(n, b), c0, c1, c2), sb ^ masks[a], ub | masks[a],
										lb ^ obs[a], R[filas_n, pos] + INS[ca, pos],
										{p: ob[p] * of[p][a] for p in RATES}, of, bases, salida, diag)
	r = E._resultado(t0, historias, [], {"k": k})
	r["af"] = salida
	r["diag"] = diag
	return r


def tarea_bajos(args):
	"""Pesos 1 y 2 (y el 0 para el diagnóstico) en un único proceso."""
	k, of, bases, diag_on = args
	E, W = AN.E, AN.E.W
	t0 = perf_counter()
	E._reiniciar()
	masks, obs, cls, BIN = (W[x] for x in ("masks", "obs", "cls", "BIN"))
	combos = np.array(list(itertools.combinations(range(W["m"]), k)), dtype=np.intp).reshape(-1, k)
	salida, diag = [], ({} if diag_on else None)
	historias = 0
	for i in range(0, len(combos), 32768):
		cb = combos[i:i + 32768]
		s, u, true = masks[cb[:, 0]].copy(), masks[cb[:, 0]].copy(), obs[cb[:, 0]].copy()
		valores = {p: of[p][cb[:, 0]].copy() for p in RATES}
		for col in range(1, k):
			s ^= masks[cb[:, col]]
			u |= masks[cb[:, col]]
			true ^= obs[cb[:, col]]
			for p in RATES:
				valores[p] = valores[p] * of[p][cb[:, col]]
		rank = E.rango(np.sort(cls[cb], axis=1), BIN)
		historias += _procesar_lote(k, tuple(cb[:, c] for c in range(k)), s, u, true, rank, valores, of, bases,
									salida, diag)
	r = E._resultado(t0, historias, [], {"k": k})
	r["af"] = salida
	r["diag"] = diag
	return r


def resumen_af(filas):
	"""Tablas de masa de los fallos aceptados por categoría, Delta, L_ext, z y forma."""
	def tabla(clave):
		t = defaultdict(lambda: [0, 0.0, 0.0, 0.0, 0.0])
		for h in filas:
			v = t[str(clave(h))]
			v[0] += 1
			for i in range(4):
				v[1 + i] += h["masas"][i]
		return {c: {"historias": v[0], **{repr(p): v[1 + i] for i, p in enumerate(RATES)}}
				for c, v in sorted(t.items())}
	total = [sum(h["masas"][i] for h in filas) for i in range(4)]
	return {
		"historias": len(filas), "masa": {repr(p): total[i] for i, p in enumerate(RATES)},
		"interior_omitido_de_E_i": sum(h["omitidos"] for h in filas),
		"historias_con_puente_directo": sum(1 for h in filas if h["puentes_directos"]),
		"por_punto_ciego": tabla(lambda h: h["ciego"]),
		"por_categorias": tabla(lambda h: h["categorias"]),
		"por_categoria_principal": tabla(lambda h: "b" if "b" in h["categorias"] else ("a" if "a" in h["categorias"] else
																					   ("c" if h["categorias"] else "-"))),
		"por_Delta": tabla(lambda h: h["Delta"] if h["ciego"] else f"no_ciego:{h['Delta']}"),
		"por_L_ext": tabla(lambda h: h["L_ext"]),
		"por_L_ext_menos_w_loc": tabla(lambda h: None if h["L_ext"] is None else h["L_ext"] - h["w_loc"]),
		"por_x_ext": tabla(lambda h: h["x_ext"]),
		"por_z": tabla(lambda h: h["z"]),
		"por_z_y_Delta": tabla(lambda h: (h["z"], h["Delta"])),
		"por_z_y_categoria": tabla(lambda h: (h["z"], h["categorias"])),
		"por_z_y_L_ext": tabla(lambda h: (h["z"], h["L_ext"])),
		"por_z_y_w": tabla(lambda h: (h["z"], h["w_loc"], h["w_global"])),
		"forma_region_mayor": tabla(lambda h: (h["z"], "bola" if h["bola"] else "no_bola", h["encendidos_mayor"],
												"marcado" if h["borde_marcado"] else "-",
												"sin_marca" if h["borde_sin_marca"] else "-",
												"tocada" if h["mayor_tocada"] else "no_tocada")),
		"por_n_islas": tabla(lambda h: h["n_islas"]),
	}


def guardar_historias(etapa, filas, prueba):
	if prueba or not filas:
		return None
	path = ROOT / "results" / f"m2_punto_ciego_{etapa}_historias.npz"
	if path.exists():
		raise FileExistsError(path)
	kmax = max(len(h["X"]) for h in filas)
	X = np.full((len(filas), kmax), -1, dtype=np.int32)
	for i, h in enumerate(filas):
		X[i, :len(h["X"])] = h["X"]
	num = lambda c: np.array([-1 if h[c] is None else int(h[c]) for h in filas], dtype=np.int32)
	np.savez_compressed(path, mecanismos=X, sindrome=np.array([str(h["s"]) for h in filas]),
						masas=np.array([h["masas"] for h in filas]), tasas=np.array(RATES),
						categorias=np.array([h["categorias"] for h in filas]),
						**{c: num(c) for c in ("peso", "z", "n_islas", "w_loc", "w_global", "w_ext_fail", "Delta",
											   "L_ext", "x_ext", "omitidos", "puentes_directos", "encendidos_mayor")},
						ciego=np.array([bool(h["ciego"]) for h in filas]), bola=np.array([h["bola"] for h in filas]))
	print(f"Escrito {path}")
	return path


def etapa_superficie(args, etapa_nombre):
	import tempfile
	import g4_espacial as ge
	if etapa_nombre == "d5":
		import g4_d5_igual_aceptacion as E
		motor, distancia, pesos, npz = "g4_d5_igual_aceptacion", 5, (1, 2, 3, 4), "g4_d5_igual_aceptacion_conteos.npz"
	else:
		import g4_superficie_d7_peso5 as E
		motor, distancia, pesos, npz = "g4_superficie_d7_peso5", 7, (4,), "g4_superficie_d7_peso5_conteos.npz"
	if args.pesos:
		pesos = tuple(sorted(set(args.pesos)))
		exigir(set(pesos) <= {1, 2, 3, 4, 5}, "pesos fuera de 1..5")
	t_ini = perf_counter()
	print(E.alta_calidad(), flush=True)
	model, exacta, cls, C, soportes, marcas = E.ley()
	m = model.num_mechanisms
	auto, e_llr = E.autocomprobaciones(model, cls, C)
	of = {p: np.array([float(x) for x in exacta[p]["odds"]]) for p in RATES}
	bases = [float(exacta[p]["base"]) for p in RATES]
	cortos = ciclos_cortos(model, 4)
	exigir(cortos == 0, f"{etapa_nombre}: hay ciclos lógicos de peso <= 4")
	T = np.fromiter(itertools.combinations(range(m), 3), dtype=np.dtype((np.int16, (3,))), count=math.comb(m, 3))
	primero = T[:, 0].astype(np.int64)
	NT = len(T)
	del T
	ref = np.load(ROOT / "results" / npz)
	out = {"etapa": etapa_nombre, "regla": RULE, "tasas": RATES, "entorno": entorno(), "prueba": args.prueba,
		   "fuentes": fuentes("m2_punto_ciego.py", motor + ".py", "g4_espacial.py", "island_decoder.py",
							  "certified_postsel_demo.py", "g4_crecimiento_grafo.cpp", "codes.py",
							  "g4_surface_temporal.py"),
		   "referencias": {npz: huella(ROOT / "results" / npz)}, "ciclos_logicos_de_peso_hasta_4": cortos,
		   "pesos": {}, "diagnostico": None}
	todas, diag_total = [], defaultdict(lambda: [0, 0.0, 0.0, 0.0, 0.0])
	if etapa_nombre == "d5":       # peso 0 del diagnóstico: s = 0, aceptado, sin fallo posible a peso 0
		an0 = Analizador(model, idc.IslandDecoder(model, inner="mlc"), idc.IslandGrowth(model))
		L0 = an0.L_ext(set())
		exigir(L0 == distancia, f"L_ext(0) = {L0} distinto de la distancia")
		diag_total[(0, 0, L0, 0)] = [1] + bases
	lib = None
	with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
		lib = ge.library(Path(tmp), True)
		dll = Path(tmp) / "geometry_wide.dll"
		try:
			for k in pesos:
				t0 = perf_counter()
				diag_on = etapa_nombre == "d5" and k <= 3
				estado = E.nuevo_estado(k, C)
				procs = 1 if k <= 2 else args.trabajadores
				from concurrent.futures import ProcessPoolExecutor
				with ProcessPoolExecutor(procs, initializer=_iniciar_sup,
										 initargs=(motor, dll, k, cls, of, e_llr, C, E.SEMILLA, diag_on)) as ex:
					if k <= 2:
						resultados = [ex.submit(tarea_bajos, (k, of, bases, diag_on)).result()]
						completo = True
					else:
						arr, trabajo, inicios = E.plan_tareas(k, m, primero, NT)
						E.verificar_particion(k, m, arr, trabajo, inicios, NT)
						nb = {3: 32, 4: 64}.get(k, 96 if etapa_nombre == "d5" else 200)   # peso 5: bloques de G4
						bloques = E.repartir(trabajo, nb)
						if args.prueba:
							bloques = bloques[::max(1, len(bloques) // args.bloques)][:args.bloques]
						futuros = [ex.submit(tarea_sup, (k, arr[a:b].tolist(), of, bases, diag_on)) for a, b in bloques]
						resultados = []
						for i, f in enumerate(futuros):
							resultados.append(f.result())
							print(f"{etapa_nombre} peso {k}: bloque {i + 1}/{len(futuros)}, "
								  f"{perf_counter() - t0:.0f} s", flush=True)
						completo = not args.prueba
				for r in resultados:
					af, dg = r.pop("af"), r.pop("diag")
					E.fusionar(estado, r)
					todas.extend(af)
					for c, v in (dg or {}).items():
						acc = diag_total[c]
						for i in range(5):
							acc[i] += v[i]
				fila = {"historias": estado["meta"]["historias"], "segundos": perf_counter() - t0,
						"fallos_aceptados": sum(1 for h in todas if h["peso"] == k), "completo": completo}
				if completo:
					exigir(estado["meta"]["historias"] == math.comb(m, k), f"{etapa_nombre} peso {k}: historias")
					exigir(np.array_equal(estado["conteos"], ref[f"peso_{k}"]),
						   f"{etapa_nombre} peso {k}: los conteos por (grupo, composición) no coinciden")
					if "extra" in estado and f"peso_{k}_extra_ids" in ref.files:
						ids = sorted(estado["extra"])
						exigir(ids == ref[f"peso_{k}_extra_ids"].tolist(), f"{etapa_nombre} peso {k}: ids extra")
						exigir(all(np.array_equal(estado["extra"][c], ref[f"peso_{k}_extra"][i]) for i, c in enumerate(ids)),
							   f"{etapa_nombre} peso {k}: conteos de R1/R2 distintos")
					fila["regresion_conteos"] = "idénticos a " + npz
				out["pesos"][k] = fila
				print(etapa_nombre, k, fila, flush=True)
		finally:
			if os.name == "nt" and lib is not None:
				import _ctypes
				_ctypes.FreeLibrary(lib._handle)
	out["fallos_aceptados"] = {str(k): resumen_af([h for h in todas if h["peso"] == k]) for k in pesos
							   if any(h["peso"] == k for h in todas)}
	out["fallos_aceptados"]["todos"] = resumen_af(todas)
	if etapa_nombre == "d5":
		out["diagnostico"] = {"clave": "(peso, fallo, L_ext, w_loc) de los bloques aceptados con score 0 exacto",
							  "filas": [{"peso": a, "fallo": b, "L_ext": c, "w_loc": d, "historias": v[0],
										 **{repr(p): v[1 + i] for i, p in enumerate(RATES)}}
										for (a, b, c, d), v in sorted(diag_total.items())]}
	out["segundos"] = perf_counter() - t_ini
	guardar(etapa_nombre, out, args.salida, args.prueba)
	guardar_historias(etapa_nombre, todas, args.prueba)


# ---------------------------------------------------------------------------
# Etapa cota: cota conservadora certificada de la regla diagnóstica L_ext <= 1 (no se aplica a la política)
# ---------------------------------------------------------------------------

def _rangos_de(E, X, cls, C):
	"""Rango de composición (el del motor de G4) de cada historia de X (filas con relleno -1)."""
	k = int((X[0] >= 0).sum())
	exigir(bool(np.all((X >= 0).sum(axis=1) == k)), "historias de pesos distintos")
	return E.rango(np.sort(cls[X[:, :k]], axis=1), E.binomios(C)), k


def _masa_exacta(E, exacta, C, k, cuenta_por_rango):
	"""Masa exacta (Fraction) a cada tasa: sum_comp conteo · base · prod(A_c) / den^k."""
	comps = np.array(list(itertools.combinations_with_replacement(range(C), k)), dtype=np.int64).reshape(-1, k)
	rangos = E.rango(comps, E.binomios(C))
	exigir(len(set(rangos.tolist())) == len(rangos), "rangos repetidos")
	fila = np.asarray(cuenta_por_rango)[rangos]
	nz = np.flatnonzero(fila)
	out = {}
	for p in RATES:
		e = exacta[p]
		N = sum(int(fila[i]) * math.prod(e["A"][c] for c in comps[i].tolist()) for i in nz.tolist())
		out[p] = e["base"] * F(N) / F(e["den"]) ** k
	return out


def _dec(x, techo):
	"""Decimal de 16 cifras redondeado hacia fuera (techo o suelo), con división dirigida."""
	q = F(x)
	if q == 0:
		return "0"
	with localcontext() as ctx:
		ctx.prec = 60
		ctx.rounding = ROUND_CEILING if techo else ROUND_FLOOR
		d = Decimal(q.numerator) / Decimal(q.denominator)
		return str(d.quantize(Decimal(1).scaleb(d.adjusted() - 15)))


def etapa_cota(args):
	import tempfile
	import g4_espacial as ge
	from concurrent.futures import ProcessPoolExecutor
	t_ini = perf_counter()
	instancias = args.instancias or ["d5", "d7"]
	out = {"etapa": "cota", "regla": RULE,
		   "regla_diagnostica": "rechazar los bloques aceptados de punto ciego estructural (score 0 exacto) con "
								"L_ext <= 1; solo diagnóstico, la política no cambia",
		   "cota": "P(B | A_nuevo) <= (N_+ - F_-) / (A_- - D_+)", "ley": "ley del DEM exacta (la de los certificados "
		   "de G4)", "tasas": RATES, "entorno": entorno(), "prueba": args.prueba,
		   "fuentes": fuentes("m2_punto_ciego.py", "g4_d5_igual_aceptacion.py", "g4_superficie_d7_peso5.py",
							  "g4_espacial.py", "island_decoder.py"), "instancias": {}}
	for nombre in instancias:
		if nombre == "d5":
			import g4_d5_igual_aceptacion as E
			motor, pesos, npz, g4 = ("g4_d5_igual_aceptacion", (1, 2, 3, 4), "g4_d5_igual_aceptacion_conteos.npz",
									 "g4_d5_igual_aceptacion.json")
		else:
			import g4_superficie_d7_peso5 as E
			motor, pesos, npz, g4 = ("g4_superficie_d7_peso5", (1, 2, 3), "g4_superficie_d7_peso5_conteos.npz",
									 "g4_superficie_d7_peso5.json")
		print(E.alta_calidad(), flush=True)
		model, exacta, cls, C, _, _ = E.ley()
		m = model.num_mechanisms
		_, e_llr = E.autocomprobaciones(model, cls, C)
		of = {p: np.array([float(x) for x in exacta[p]["odds"]]) for p in RATES}
		bases = [float(exacta[p]["base"]) for p in RATES]
		exigir(ciclos_cortos(model, 4) == 0, f"{nombre}: hay ciclos lógicos de peso <= 4")
		an0 = Analizador(model, idc.IslandDecoder(model, inner="mlc"), idc.IslandGrowth(model))
		exigir(an0.L_ext(set()) >= 2, "s = 0 tendría L_ext <= 1")
		T = np.fromiter(itertools.combinations(range(m), 3), dtype=np.dtype((np.int16, (3,))), count=math.comb(m, 3))
		primero = T[:, 0].astype(np.int64)
		NT = len(T)
		del T
		ref = np.load(ROOT / "results" / npz)
		ins = {"referencias": {npz: huella(ROOT / "results" / npz), g4: huella(ROOT / "results" / g4)},
			   "pesos": {}}
		D, ciegos = {}, {}
		with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
			lib = ge.library(Path(tmp), True)
			dll = Path(tmp) / "geometry_wide.dll"
			try:
				for k in pesos:
					t0 = perf_counter()
					estado = E.nuevo_estado(k, C)
					acum = {}
					procs = 1 if k <= 2 else args.trabajadores
					with ProcessPoolExecutor(procs, initializer=_iniciar_sup,
											 initargs=(motor, dll, k, cls, of, e_llr, C, E.SEMILLA, "cota")) as ex:
						if k <= 2:
							resultados = [ex.submit(tarea_bajos, (k, of, bases, True)).result()]
							completo = True
						else:
							arr, trabajo, inicios = E.plan_tareas(k, m, primero, NT)
							E.verificar_particion(k, m, arr, trabajo, inicios, NT)
							bloques = E.repartir(trabajo, 64 if k == 4 else 32)
							if args.prueba:
								bloques = bloques[::max(1, len(bloques) // args.bloques)][:args.bloques]
							futuros = [ex.submit(tarea_sup, (k, arr[a:b].tolist(), of, bases, True)) for a, b in bloques]
							resultados = []
							for i, f in enumerate(futuros):
								resultados.append(f.result())
								print(f"cota {nombre} peso {k}: bloque {i + 1}/{len(futuros)}, "
									  f"{perf_counter() - t0:.0f} s", flush=True)
							completo = not args.prueba
					for r in resultados:
						r.pop("af")
						dg = r.pop("diag") or {}
						E.fusionar(estado, r)
						for c, v in dg.items():
							acum[c] = acum[c] + v if c in acum else v.copy()
					fila = {"historias": estado["meta"]["historias"], "segundos": perf_counter() - t0,
							"completo": completo, "muestra_contrastada_con_bfs": acum["muestra"].tolist()}
					if completo:
						exigir(estado["meta"]["historias"] == math.comb(m, k), f"{nombre} peso {k}: historias")
						exigir(np.array_equal(estado["conteos"], ref[f"peso_{k}"]),
							   f"{nombre} peso {k}: los conteos por (grupo, composición) no coinciden")
						fila["regresion_conteos"] = "idénticos a " + npz
					D[k], ciegos[k] = acum["D"], acum["ciegos"]
					fila["historias_regla"] = {"correctas": int(D[k][0].sum()), "fallidas": int(D[k][1].sum())}
					fila["historias_ciegas_aceptadas"] = {"correctas": int(ciegos[k][0].sum()),
														  "fallidas": int(ciegos[k][1].sum())}
					ins["pesos"][k] = fila
					print(nombre, k, fila, flush=True)
			finally:
				if os.name == "nt":
					import _ctypes
					_ctypes.FreeLibrary(lib._handle)
		# Regresiones con lo ya publicado en m2_punto_ciego_d5.json (diagnóstico binary64, pesos 1 a 3).
		hist = np.load(ROOT / "results" / f"m2_punto_ciego_{nombre}_historias.npz")
		reg = {}
		if nombre == "d5" and not args.prueba:
			filas = json.loads((ROOT / "results" / "m2_punto_ciego_d5.json").read_text(encoding="utf-8"))
			filas = filas["diagnostico"]["filas"]
			for k in (1, 2, 3):
				mio = (int(ciegos[k].sum()), int(D[k].sum()), int(D[k][1].sum()))
				suyo = (sum(f["historias"] for f in filas if f["peso"] == k),
						sum(f["historias"] for f in filas if f["peso"] == k and f["L_ext"] <= 1),
						sum(f["historias"] for f in filas if f["peso"] == k and f["L_ext"] <= 1 and f["fallo"]))
				exigir(mio == suyo, f"d5 peso {k}: regla {mio} frente al diagnóstico {suyo}")
				reg[f"peso_{k}"] = {"ciegas, regla, regla fallidas": list(mio), "diagnostico": list(suyo),
									"identicos": True}
		# F_-: fallos aceptados quitados por la regla (ciegos con L_ext = 1), exactos por composición.
		sel = hist["ciego"] & (hist["L_ext"] == 1)
		Fm = {p: F(0) for p in RATES}
		for k in sorted(set(hist["peso"][sel].tolist())):
			filas_k = sel & (hist["peso"] == k)
			r, kk = _rangos_de(E, hist["mecanismos"][filas_k], cls, C)
			cnt = np.bincount(r, minlength=math.comb(C + k - 1, k))
			if k in D and not args.prueba:
				exigir(np.array_equal(cnt, D[k][1]), f"{nombre} peso {k}: fallos quitados distintos entre etapas")
				reg[f"fallos_quitados_peso_{k}"] = "idénticos por composición a los de la regla"
			for p, v in _masa_exacta(E, exacta, C, k, cnt).items():
				Fm[p] += v
		# D_+: masa exacta de la regla en los pesos enumerados más la cola de pesos mayores.
		kmax = max(pesos)
		g = json.loads((ROOT / "results" / g4).read_text(encoding="utf-8"))
		res = {}
		for p in RATES:
			law = exacta[p]["law"]
			Dex = sum((_masa_exacta(E, exacta, C, k, D[k][0] + D[k][1])[p] for k in pesos), F(0))
			Dfail = sum((_masa_exacta(E, exacta, C, k, D[k][1])[p] for k in pesos), F(0))
			cola = 1 - sum(law[:kmax + 1])
			if nombre == "d5":
				c = g["evaluacion"][repr(p)]["certificado_base_d5"]
			else:
				c = g["cotas"][repr(p)]["deterministas_ley_dem"]
			A_lo, N_hi, R_hi = F(c["P_accept"][0]), F(c["P_fail_and_accept"][1]), F(c["risk"][1])
			Dp = Dex + cola
			num, den = N_hi - Fm[p], A_lo - Dp
			exigir(den > 0 and num >= 0, "cota sin sentido")
			res[repr(p)] = {
				"A_-": c["P_accept"][0], "N_+": c["P_fail_and_accept"][1],
				"F_- (fallos quitados, pesos enumerados)": [_dec(Fm[p], False), _dec(Fm[p], True)],
				"regla, masa exacta pesos <= " + str(kmax): [_dec(Dex, False), _dec(Dex, True)],
				"regla, fallida exacta pesos <= " + str(kmax): [_dec(Dfail, False), _dec(Dfail, True)],
				"cola pesos >= " + str(kmax + 1): [_dec(cola, False), _dec(cola, True)],
				"D_+": _dec(Dp, True),
				"cota P(B | A_nuevo)": _dec(num / den, True),
				"cota base de G4 P(B | A)": c["risk"][1],
				"cota base / cota nueva": float(R_hi / (num / den)),
				"aceptacion nueva >=": _dec(den, False),
			}
		ins["masas"] = res
		ins["regresiones"] = reg
		out["instancias"][nombre] = ins
	out["segundos"] = perf_counter() - t_ini
	guardar("cota", out, args.salida, args.prueba)


# ---------------------------------------------------------------------------
# Etapa bb72 (flujo de g4_bb72_trios_cotas.py, sin modificarlo)
# ---------------------------------------------------------------------------

def _iniciar_bb():
	import g4_bb72_trios as tr
	global AN
	tr._iniciar()
	AN = Analizador(tr._red.model, tr._red.decoder, tr._red.decoder.growth)


def tarea_bb_analisis(filas):
	out = []
	import g4_bb72 as bb
	red = None
	for f in filas:
		X = tuple(f["trio"])
		s = 0
		lab = 0
		for e in X:
			s ^= AN.mm[e]
			lab ^= AN.mo[e]
		S = AN.sindrome(s, len(X))
		h = AN.historia(X, s, lab, S["chat"])
		exigir(h["falla"], "trío aceptado fallido que no falla")
		h["X"] = X
		h["s"] = s
		out.append(h)
	return out


def etapa_bb72(args):
	import tempfile
	from concurrent.futures import ProcessPoolExecutor
	import g4_bb72 as bb
	import g4_bb72_trios as tr
	import g4_bb72_trios_cotas as CT
	t_ini = perf_counter()
	print(tr.alta_calidad(), flush=True)
	clasif_path = ROOT / "results" / "g4_bb72_trios.json"
	cotas_path = ROOT / "results" / "g4_bb72_trios_cotas.json"
	clasif = json.loads(clasif_path.read_text(encoding="utf-8"))
	cotas = json.loads(cotas_path.read_text(encoding="utf-8"))
	red = tr.Red()
	cortos = ciclos_cortos(red.model, 3)
	exigir(cortos == 0, "bb72: hay ciclos lógicos de peso <= 3")
	with tempfile.TemporaryDirectory() as tmp, ProcessPoolExecutor(args.trabajadores, initializer=_iniciar_bb) as pool:
		t = perf_counter()
		_, residuales = tr.etapa_pares(red, pool)
		reps = sorted(residuales)
		ruta = Path(tmp) / "reps.npy"
		np.save(ruta, np.asarray(reps, dtype=np.uint16).reshape(-1, 3), allow_pickle=False)
		exigir(tr.sha(ruta) == clasif["huella_representantes"], "bb72: representantes distintos")
		tareas = [(ruta, lo, min(lo + tr.TROZO_TRIOS, len(reps))) for lo in range(0, len(reps), tr.TROZO_TRIOS)]
		if args.prueba:
			tareas = tareas[:: max(1, len(tareas) // args.bloques)][:args.bloques]
		elegidas = [x for sel in pool.map(CT.tarea_representantes, tareas) for x in sel]
		trozos = [elegidas[i:i + 16] for i in range(0, len(elegidas), 16)]
		filas = [f for parte in pool.map(CT.tarea_orbitas, trozos) for f in parte]
		aceptados = [f for f in filas if f["estado"] == 3]
		t_regen = perf_counter() - t
		print(f"bb72: {len(aceptados)} tríos aceptados fallidos regenerados en {t_regen:.0f} s", flush=True)
		trozos = [aceptados[i:i + 64] for i in range(0, len(aceptados), 64)]
		hs = [h for parte in pool.map(tarea_bb_analisis, trozos) for h in parte]
	# Masas exactas en binary64 a cada tasa (ley del DEM de cada tasa).
	leyes = []
	for p in RATES:
		_, mp = bb.design(p)
		exigir(list(mp.mech_dets) == list(red.model.mech_dets), "bb72: mecanismos distintos entre tasas")
		leyes.append((float(np.exp(np.log1p(-mp.probs).sum())), mp.probs / (1 - mp.probs)))
	for h in hs:
		h["masas"] = [base * math.prod(float(odds[e]) for e in h["X"]) for base, odds in leyes]
		h["peso"] = 3
	reg = {}
	if not args.prueba:
		fa = cotas["fallos_aceptados"]
		mio = {"trios": len(aceptados),
			   "sindromes_distintos": len({xor_int(red.cols[red.internal[e]] for e in f["trio"]) for f in aceptados}),
			   "por_via": dict(Counter(f["via"] for f in aceptados)),
			   "por_tipos": {str(k): v for k, v in Counter(tuple(f["tipos"]) for f in aceptados).items()},
			   "max_detectores_isla": {str(k): v for k, v in Counter(f["max_detectores_isla"] for f in aceptados).items()},
			   "pfail_maximo": max((f["pfail"] for f in aceptados), default=None)}
		suyo = {k: fa[k] for k in mio}
		suyo["max_detectores_isla"] = {str(k): v for k, v in suyo["max_detectores_isla"].items()}
		for k in mio:
			reg[k] = [mio[k], suyo[k], mio[k] == suyo[k]]
			exigir(mio[k] == suyo[k], f"bb72: regresión {k}: {mio[k]} frente a {suyo[k]}")
		exigir(all(f["estado"] == f["real"] or (f["estado"] == 4 and f["real"] < 2) for f in filas),
			   "bb72: estado distinto del decodificador completo")
		exigir(all(h["z"] == f["max_detectores_isla"] for h, f in zip(hs, aceptados)), "bb72: z distinto")
	out = {"etapa": "bb72", "regla": RULE, "tasas": RATES, "entorno": entorno(), "prueba": args.prueba,
		   "fuentes": fuentes("m2_punto_ciego.py", "g4_bb72.py", "g4_bb72_trios.py", "g4_bb72_trios_cotas.py",
							  "g4_bb144.py", "island_decoder.py", "codes.py"),
		   "referencias": {"g4_bb72_trios.json": huella(clasif_path), "g4_bb72_trios_cotas.json": huella(cotas_path)},
		   "ciclos_logicos_de_peso_hasta_3": cortos, "regresion": reg, "segundos_regeneracion": t_regen,
		   "fallos_aceptados": resumen_af(hs), "segundos": perf_counter() - t_ini}
	guardar("bb72", out, args.salida, args.prueba)
	guardar_historias("bb72", hs, args.prueba)


def xor_int(vals):
	r = 0
	for v in vals:
		r ^= v
	return r


# ---------------------------------------------------------------------------

def main():
	ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
	ap.add_argument("etapa", choices=["escala", "v1", "d5", "bb72", "d7", "cota"])
	ap.add_argument("--pesos", type=int, nargs="*", help="en d5 y d7, pesos que se enumeran (por defecto 1-4 y 4)")
	ap.add_argument("--prueba", action="store_true", help="submuestra corta; no escribe en results")
	ap.add_argument("--paso", type=int, default=16, help="en v1 --prueba, se procesa un síndrome de cada paso")
	ap.add_argument("--instancias", nargs="*")
	ap.add_argument("--salida")
	ap.add_argument("--trabajadores", type=int, default=8)
	ap.add_argument("--bloques", type=int, default=4, help="en --prueba, bloques (o trozos) que se procesan")
	args = ap.parse_args()
	{"escala": etapa_escala, "v1": etapa_v1, "d5": lambda a: etapa_superficie(a, "d5"),
	 "d7": lambda a: etapa_superficie(a, "d7"), "bb72": etapa_bb72, "cota": etapa_cota}[args.etapa](args)


if __name__ == "__main__":
	main()
