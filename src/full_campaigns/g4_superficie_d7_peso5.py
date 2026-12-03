"""G4 · Seguimiento 3 · Superficie d = 7, T = 3: clasificación exhaustiva de las historias hasta peso cinco.

La política es la congelada del estudio publicado (results/g4_surface_d7_t3.json, que sólo se lee):
sector Z, un observable, crecimiento por grado sin ticks extra, MLC local con pfail <= 1e-3, sin fallback.

Etapas, cada una condición de la siguiente:
1. Ley. Probabilidades exactas (racionales) de los 403 mecanismos en las cuatro tasas y sus clases
   (mecanismos con las mismas probabilidades exactas en las cuatro tasas). La ley del DEM de Stim
   (binary64) se compara con la ley ideal del circuito, recalculada con 60 cifras a partir de los canales.
2. Autocomprobaciones. Generador de historias frente a itertools en un caso chico, partición de las
   tareas, rango de composiciones, error de cada LLR del decodificador y exactitud de exp.
3. Pesos 1 a 4 con el mismo motor que el peso 5. Los conteos deben ser idénticos a los publicados y
   las masas exactas deben caer dentro de los intervalos publicados (condición previa obligatoria).
4. Peso 5 en varios procesos, por bloques, con puntos de recuperación.
5. Masas exactas: se cuentan historias enteras por (grupo, composición de clases) y la masa se evalúa
   al final con enteros y racionales exactos. Cotas deterministas (ley del DEM y ley del circuito) y
   cotas con el Monte Carlo publicado (cobertura simultánea >= 99 %).

Decisiones MLC cercanas al umbral: el pfail del decodificador se calcula en coma flotante. Para cada
decisión local se usa una cota demostrada de su error numérico (ver `cota`) y toda decisión cuyo
intervalo corte pfail = 0,001 se recalcula con racionales exactos. Los empates (intervalo que contiene
0,5) se rechazan siempre; su paridad se trata como desconocida en la cota de P_log.

Uso:  .venv\\Scripts\\python.exe -B g4_superficie_d7_peso5.py [--trabajadores 8] [--prueba]
                                   [--output RUTA] [--puntos CARPETA] [--bloques-prueba 2]
"""
import argparse
import ctypes
import hashlib
import itertools
import json
import math
import os
import platform
import random
import sys
import tempfile
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from decimal import Decimal as D, ROUND_CEILING, ROUND_FLOOR, localcontext
from fractions import Fraction as F
from pathlib import Path

import numpy as np
import scipy
import stim

import certified_postsel_demo as cert
import codes
import g4_espacial as ge
import island_decoder as idc
from g4_distancia_siete import verified_mc_upper
from g4_surface_temporal import ROOT, RATES, RULE, design, peak_mib

PUBLICADO = ROOT / "results" / "g4_surface_d7_t3.json"
SALIDA = ROOT / "results" / "g4_superficie_d7_peso5.json"
CONTEOS = ROOT / "results" / "g4_superficie_d7_peso5_conteos.npz"
PUNTOS = ROOT / "results" / "g4_superficie_d7_peso5_puntos"
SEMILLA = 2026113003
LOTE = 32768                  # filas por lote: también el límite de términos de cada suma de contraste
U = 2.0 ** -53                # unidad de redondeo de binary64
TAU = 1e-3                    # umbral de la regla
EXP_ULP = 16                  # cota supuesta del error de np.exp (se comprueba empíricamente muy por debajo)
NULIDAD = 12                  # enum_nullity_cap del MLC: a lo sumo 4096 soluciones enumeradas
BLOQUES = {3: 16, 4: 32, 5: 200}
BLOQUES_PRUEBA = {3: 16, 4: 200, 5: 4000}   # bloques chicos para la prueba corta
GUARDAR_CADA = 600            # segundos entre puntos de recuperación
MUESTRA_BLOQUE = 24           # historias al azar por bloque contrastadas con el decodificador completo
ESCALA = 1100                 # las sumas binary64 de contraste se acumulan exactas en unidades de 2^-1100
TOL = F(32768 + 16, 1 << 51)  # relleno del contraste en coma flotante (el mismo del estudio publicado)
UNIDADES = 256                # las masas exactas se publican como suelo y techo en unidades de 2^-256

# Grupos: categoría + 5 · conexo (la disposición publicada), y además
#   10–13: rechazo con empate MLC (categoría 2/3) · conexo;
#   14–21 (pesos <= 3): rechazo forzado con paridad calculada: 14 + paridad + 2 · conexo + 4 · empate.
CLASES_COTA = {
	"aceptado_correcto": (0, 5), "aceptado_fallido": (1, 6),
	"rechazado_correcto": (2, 7), "rechazado_fallido": (3, 8), "rechazado_sin_paridad": (4, 9),
	"empate_correcto": (10, 12), "empate_fallido": (11, 13),
	"forzado_correcto": (14, 16), "forzado_fallido": (15, 17),
	"forzado_empate_correcto": (18, 20), "forzado_empate_fallido": (19, 21),
}


def grupos(k):
	return 22 if k <= 3 else 14


def sha(path):
	return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def alta_calidad():
	"""Desactiva el modo de eficiencia (EcoQoS) del proceso para que no caiga en los E-cores."""
	if os.name != "nt":
		return "no aplica"

	class Estado(ctypes.Structure):
		_fields_ = [("Version", ctypes.c_ulong), ("ControlMask", ctypes.c_ulong), ("StateMask", ctypes.c_ulong)]

	k = ctypes.windll.kernel32
	k.GetCurrentProcess.restype = ctypes.c_void_p
	k.SetProcessInformation.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_ulong]
	estado = Estado(1, 1, 0)
	ok = k.SetProcessInformation(k.GetCurrentProcess(), 4, ctypes.byref(estado), ctypes.sizeof(estado))
	return "HighQoS aplicado al proceso" if ok else f"SetProcessInformation falló ({k.GetLastError()})"


CARGADAS = []


def cargar(dll):
	"""Carga la biblioteca de crecimiento ya compilada por g4_espacial.library (ancho de 128 bits)."""
	lib = ctypes.CDLL(str(dll))
	CARGADAS.append(lib)
	u64 = np.ctypeslib.ndpointer(dtype=np.uint64, flags="C_CONTIGUOUS")
	u8 = np.ctypeslib.ndpointer(dtype=np.uint8, flags="C_CONTIGUOUS")
	lib.classify.argtypes = [ctypes.c_size_t, u64, u64, u8, u8, u8, ctypes.c_void_p, ctypes.c_int]
	lib.set_tick_limit.argtypes = [ctypes.c_int]
	lib.set_tick_limit.restype = None
	lib.wide = True
	lib.initialize_words.argtypes = [ctypes.c_int, u64, *([ctypes.c_uint64] * 4)]
	lib.initialize_words.restype = None
	return lib


def unidades(x, techo):
	v = x * (1 << UNIDADES)
	return str(math.ceil(v) if techo else math.floor(v))


def decimal(x, techo):
	return cert._endpoint(F(x), ROUND_CEILING if techo else ROUND_FLOOR)


# ------------------------------------------------------------------------------------------ ley

def ley():
	"""Probabilidades exactas, clases de mecanismos y leyes de peso exactas hasta cinco."""
	model, laws = ge.exact_laws(7, 3, exact_odds=True)
	m = model.num_mechanisms
	soportes = Counter(len(d) for d in model.mech_dets)
	assert set(soportes) <= {1, 2}
	marcas = [i for i in range(m) if model.mech_obs[i]]
	assert all(len(model.mech_dets[i]) == 1 for i in marcas), "Marca lógica fuera del borde"
	claves = [tuple(laws[p][1][i] for p in RATES) for i in range(m)]
	orden = sorted(set(claves))
	indice = {c: j for j, c in enumerate(orden)}
	cls = np.array([indice[c] for c in claves], dtype=np.int64)
	C = len(orden)
	exacta = {}
	for t, p in enumerate(RATES):
		base, odds, law4 = laws[p]
		poly = [F(1)] + [F(0)] * 5
		for x in odds:
			for k in range(5, 0, -1):
				poly[k] += x * poly[k - 1]
		law = [base * v for v in poly]
		assert law[:5] == list(law4), "La ley exacta no coincide con exact_laws"
		clase = [orden[j][t] for j in range(C)]
		den = math.lcm(*(x.denominator for x in clase))
		A = [x.numerator * (den // x.denominator) for x in clase]
		assert all(F(a, den) == x for a, x in zip(A, clase))
		exacta[p] = {"base": base, "odds": odds, "law": law, "clase": clase, "den": den, "A": A,
					 "cola6": 1 - sum(law)}
	return model, exacta, cls, C, soportes, marcas


def componente(gate, arg):
	"""Probabilidad de cada componente independiente de un canal del circuito (identidad exacta)."""
	a = D(repr(arg))
	if gate == "DEPOLARIZE1":   # tres canales X, Y, Z independientes: (1 - 2q)^2 = 1 - 4p/3
		return (1 - (1 - 4 * a / 3).sqrt()) / 2
	if gate == "DEPOLARIZE2":   # quince canales de Pauli independientes: (1 - 2q)^8 = 1 - 16p/15
		return (1 - (1 - 16 * a / 15).sqrt().sqrt().sqrt()) / 2
	if gate == "X_ERROR":
		return a
	raise ValueError(f"Canal no previsto: {gate}")


def ley_circuito(model):
	"""Compara la ley del DEM de Stim (binary64, la que certifica el certificador) con la ley ideal
    del circuito y devuelve, por tasa, el factor que la transporta: para todo suceso E,
    R_min · P_DEM(E) <= P_circuito(E) <= R_max · P_DEM(E)."""
	salida = {}
	with localcontext() as ctx:
		ctx.prec = 60
		for p in RATES:
			circuit, op, sel = design(3, p, 7)
			dem = circuit.detector_error_model(decompose_errors=False).flattened()
			expl = circuit.explain_detector_error_model_errors(reduce_to_one_representative_error=False)
			ideal, canales = {}, Counter()
			for e in expl:
				clave = tuple(sorted(str(t.dem_target) for t in e.dem_error_terms))
				q = D(0)
				for loc in e.circuit_error_locations:
					gate, args = loc.instruction_targets.gate, loc.instruction_targets.args
					assert len(args) == 1 and args[0] == p
					canales[gate] += 1
					c = componente(gate, args[0])
					q = q * (1 - c) + c * (1 - q)
				assert clave not in ideal
				ideal[clave] = q
			mapa = {d: i for i, d in enumerate(sel)}
			proyectada, silenciosos, errores, desv_dem = {}, 0, 0, D(0)
			for inst in dem:
				if inst.type != "error":
					continue
				q = ideal[tuple(sorted(str(t) for t in inst.targets_copy()))]
				errores += 1
				desv_dem = max(desv_dem, abs(D(inst.args_copy()[0]) - q) / q)
				ds, os_ = set(), set()
				for t in inst.targets_copy():
					if t.is_relative_detector_id():
						if int(t.val) in mapa:
							ds ^= {mapa[int(t.val)]}
					elif t.is_logical_observable_id():
						os_ ^= {int(t.val)}
				if not ds and not os_:
					silenciosos += 1          # no toca ni el síndrome Z ni el lógico: se factoriza exacto
					continue
				clave = (tuple(sorted(ds)), tuple(sorted(os_)))
				q0 = proyectada.get(clave)
				proyectada[clave] = q if q0 is None else q0 * (1 - q) + q * (1 - q0)
			assert errores == len(ideal), "Hay errores del DEM sin explicación"
			assert ((), (0,)) not in proyectada, "Existe un error lógico indetectable"
			raw = codes.projected_probabilities(op.dem, sel, exact=True)
			assert set(raw) == set(proyectada) and len(raw) == model.num_mechanisms
			rmax = rmin = D(1)
			desv = D(0)
			for ds, bit in zip(model.mech_dets, model.mech_obs):
				clave = (tuple(ds), (0,) if bit else ())
				pd = D(raw[clave].numerator) / D(raw[clave].denominator)
				q = proyectada[clave]
				r1, r2 = q / pd, (1 - q) / (1 - pd)
				rmax *= max(r1, r2)
				rmin *= min(r1, r2)
				desv = max(desv, abs(r1 - 1))
			margen = F(1, 10 ** 40)    # cubre con creces el redondeo de las ~10^4 operaciones a 60 cifras
			salida[p] = {"canales": dict(canales), "errores_dem": errores, "silenciosos_descartados": silenciosos,
						 "desviacion_relativa_max_error_dem": float(desv_dem),
						 "desviacion_relativa_max_mecanismo": float(desv),
						 "R_min": F(str(rmin)) - margen, "R_max": F(str(rmax)) + margen}
	return salida


# ------------------------------------------------------------------------------ autocomprobaciones

def binomios(C):
	return np.array([[math.comb(n, r) for r in range(7)] for n in range(C + 8)], dtype=np.int64)


def rango(ordenadas, BIN):
	"""Rango de una multiconjunto ordenado c_1 <= ... <= c_k: sum C(c_i + i - 1, i) (sistema combinatorio)."""
	k = ordenadas.shape[1]
	return BIN[ordenadas + np.arange(k), np.arange(1, k + 1)].sum(axis=1)


def plan_tareas(k, m, primero, NT, trozo=LOTE):
	"""Tareas (b, r0, r1): la historia {a < b < c < d < e} corresponde a (b; a < b; fila de (c, d, e) con c > b)."""
	inicios = np.searchsorted(primero, np.arange(m + 1))
	tareas = []
	if k == 3:
		tareas = [(-1, r0, min(r0 + trozo, NT)) for r0 in range(0, NT, trozo)]
	else:
		for b in range(1 if k == 5 else 0, m):
			for r0 in range(int(inicios[b + 1]), NT, trozo):
				tareas.append((b, r0, min(r0 + trozo, NT)))
	arr = np.array(tareas, dtype=np.int64).reshape(-1, 3)
	mult = arr[:, 0] if k == 5 else np.ones(len(arr), dtype=np.int64)
	return arr, mult * (arr[:, 2] - arr[:, 1]), inicios


def verificar_particion(k, m, arr, trabajo, inicios, NT):
	assert int(trabajo.sum()) == math.comb(m, k), "La partición no suma C(m, k)"
	assert np.all(arr[:, 2] > arr[:, 1])
	if k == 3:
		assert arr[0, 1] == 0 and arr[-1, 2] == NT and np.all(arr[1:, 1] == arr[:-1, 2])
		return
	esperados = [b for b in range(1 if k == 5 else 0, m) if inicios[b + 1] < NT]
	assert sorted(set(arr[:, 0].tolist())) == esperados
	for b in esperados:
		sel = arr[arr[:, 0] == b]
		assert sel[0, 1] == inicios[b + 1] and sel[-1, 2] == NT and np.all(sel[1:, 1] == sel[:-1, 2])


def expandir(k, T, arr):
	salida = []
	for b, r0, r1 in arr.tolist():
		for fila in T[r0:r1].tolist():
			suf = tuple(fila)
			if k == 3:
				salida.append(suf)
			elif k == 4:
				salida.append((b,) + suf)
			else:
				salida.extend((a, b) + suf for a in range(b))
	return salida


def autocomprobaciones(model, cls, C):
	t0 = time.time()
	out = {}
	# 1. Generador en un caso chico, con trozos pequeños para forzar varios por pivote.
	mm = 13
	Ts = np.array(list(itertools.combinations(range(mm), 3)), dtype=np.int64)
	for k in (3, 4, 5):
		arr, trabajo, inicios = plan_tareas(k, mm, Ts[:, 0], len(Ts), trozo=7)
		verificar_particion(k, mm, arr, trabajo, inicios, len(Ts))
		h = expandir(k, Ts, arr)
		assert len(h) == len(set(h)) == math.comb(mm, k) and set(h) == set(itertools.combinations(range(mm), k))
	out["generador_caso_chico"] = {"mecanismos": mm, "pesos": [3, 4, 5], "trozo": 7, "resultado": "sin omisiones ni duplicados"}
	# 2. Rango de composiciones: biyección con [0, C(C+k-1, k)) y fórmula de inserción del peso 5.
	BIN = binomios(C)
	INS = np.array([[math.comb(c + q, q + 1) for q in range(5)] for c in range(C)], dtype=np.int64)
	for k in range(1, 6):
		comps = np.array(list(itertools.combinations_with_replacement(range(C), k)), dtype=np.int64)
		r = rango(comps, BIN)
		assert np.array_equal(np.sort(r), np.arange(math.comb(C + k - 1, k)))
	rng = np.random.default_rng(SEMILLA)
	s4 = np.sort(rng.integers(0, C, (20000, 4)), axis=1)
	ca = rng.integers(0, C, 20000)
	directo = rango(np.sort(np.column_stack([s4, ca]), axis=1), BIN)
	A = BIN[s4 + np.arange(4), np.arange(1, 5)]
	B = BIN[s4 + np.arange(4) + 1, np.arange(2, 6)]
	R = np.concatenate([np.zeros((len(s4), 1), np.int64), np.cumsum(A, axis=1)], axis=1) + \
		np.concatenate([np.cumsum(B[:, ::-1], axis=1)[:, ::-1], np.zeros((len(s4), 1), np.int64)], axis=1)
	pos = (s4 <= ca[:, None]).sum(axis=1)
	assert np.array_equal(R[np.arange(len(s4)), pos] + INS[ca, pos], directo)
	out["rango_composiciones"] = "biyección comprobada para k = 1..5; inserción del peso 5 comprobada en 20.000 casos"
	# 3. Error de cada LLR del decodificador frente a ln((1-p)/p) con 60 cifras (p = prior binary64 exacto).
	e_llr = np.empty(model.num_mechanisms)
	peor_ulp = 0.0
	with localcontext() as ctx:
		ctx.prec = 60
		for j, (pj, lj) in enumerate(zip(model.probs, model.llrs)):
			p = D(float(pj))
			L = ((1 - p) / p).ln()
			err = abs(D(float(lj)) - L)
			e_llr[j] = float(err) * (1 + 1e-9) + 1e-300
			peor_ulp = max(peor_ulp, float(err) / (math.ulp(float(lj))))
	assert np.all(model.llrs > 0)
	out["llr"] = {"error_absoluto_max": float(e_llr.max()), "error_max_en_ulp": peor_ulp}
	# 4. np.exp sobre vectores frente a exp con 40 cifras (apoyo empírico de la cota supuesta EXP_ULP).
	t = np.concatenate([rng.uniform(0, 1, 50000), rng.uniform(0, 40, 100000), rng.uniform(40, 700, 50000)])
	w = np.exp(-t)
	peor = 0.0
	with localcontext() as ctx:
		ctx.prec = 40
		for ti, wi in zip(t.tolist(), w.tolist()):
			exacto = (-D(ti)).exp()
			peor = max(peor, float(abs(D(wi) - exacto)) / math.ulp(wi))
	assert peor <= EXP_ULP / 4, "np.exp más inexacto de lo esperado"
	out["exp"] = {"muestras": len(t), "error_max_en_ulp": peor, "cota_supuesta_ulp": EXP_ULP}
	out["segundos"] = time.time() - t0
	return out, e_llr


# ---------------------------------------------------------------------------- procesos de trabajo

W = {}


def _iniciar(dll, k, cls, of, e_llr, C, semilla):
	alta_calidad()
	_, model, _ = design(3, RATES[0], 7)
	lib = cargar(dll)
	near, single, marked = ge.graph(lib, model)
	nd = model.num_detectors
	masks = ge.packed([sum(1 << d for d in ds) for ds in model.mech_dets], True)
	m = len(masks)
	T = np.fromiter(itertools.combinations(range(m), 3), dtype=np.dtype((np.int16, (3,))), count=math.comb(m, 3))
	G, NC = grupos(k), math.comb(C + k - 1, k)
	W.clear()
	W.update(k=k, model=model, lib=lib, near=near, nd=nd, masks=masks, m=m, T=T, G=G, NC=NC, C=C, cls=cls,
			 of=of, e_llr=e_llr, llr=np.asarray(model.llrs, dtype=np.float64), obs=model.mech_obs.astype(np.uint8),
			 markmask=ge.packed([marked], True)[0], unmarked=ge.packed([single ^ marked], True)[0],
			 sin_marca=single ^ marked, decoder=idc.IslandDecoder(model, inner="mlc"),
			 vacio=np.zeros(nd, dtype=np.uint8), decode=cert._cache_decoder(model, cert._cache_growth(model)),
			 growth=idc.IslandGrowth(model), adj=[{i for i in range(nd) if nb >> i & 1} for nb in near],
			 BIN=binomios(C), INS=np.array([[math.comb(c + q, q + 1) for q in range(5)] for c in range(C)], dtype=np.int64),
			 densa=np.zeros(G * NC, dtype=np.uint32), cache={}, cache_par={}, semilla=semilla,
			 largo_ticks=max(5, lib.tick_limit + 1))
	_reiniciar()


def _reiniciar():
	W["cuenta"] = np.zeros(W["G"], dtype=np.int64)
	W["flags"] = np.zeros(4, dtype=np.int64)
	W["ticks"] = np.zeros(W["largo_ticks"], dtype=np.int64)
	W["acc"] = {p: [0] * W["G"] for p in RATES}
	W["est"] = Counter()
	W["banda"] = []


def cota(pf, n, S, E):
	"""Intervalo demostrado para r = M_otra / (M_0 + M_1) exacta a partir del pfail binary64 del MLC.

    n: mecanismos de la isla; S >= sum |LLR binary64|; E >= sum |LLR binary64 - ln((1-p)/p)|.
    Modelo: operaciones IEEE con redondeo al más cercano (|error| <= u), producto escalar con error
    <= gamma_n sum|x_j L_j|, sumas de <= 4096 pesos con error <= gamma_4096, np.exp con <= EXP_ULP ulp.
    Cada peso de solución tiene error relativo <= e^Delta; cada masa de clase <= e^Delta' (Delta' =
    Delta + 2 gamma_4096); el cociente, <= e^(2 Delta'); las tres operaciones finales del decodificador
    (suma, resta, división) añaden <= 4u relativo y u absoluto. Delta' se duplica para absorber el
    redondeo de esta misma evaluación."""
	gn = n * U / (1 - n * U)
	gN = 4096 * U / (1 - 4096 * U)
	delta = E + gn * S + U * S * (1 + gn) + 2.02 * EXP_ULP * U
	dp = 2 * (delta + 2 * gN) + 1e-300
	lo = max(0.0, (pf * (1 - 4 * U) - U) * (1 - 2 * dp))
	hi = (pf * (1 + 4 * U) + U) * (1 + 4 * dp)
	return lo, hi


def _region(r):
	nd, masks = W["nd"], W["masks"]
	ds = tuple(i for i in range(nd) if r >> i & 1)
	inc = ((masks & ge.packed([r], True)[0]) == masks).all(axis=1)
	return ds, tuple(int(i) for i in np.flatnonzero(inc))


def pf_exacto(ds, es, ls):
	"""MLC local con racionales exactos y los mismos priors del decodificador (binary64 tomados exactos)."""
	model = W["model"]
	H, s, probs, _ = idc._build_local_problem(model, idc.Island(ds, es, ls, 0))
	x0, nulo = idc._solve_gf2_particular_and_nullspace(H, s)
	assert x0 is not None and nulo.shape[0] <= NULIDAD
	odds = [F(float(x)) / (1 - F(float(x))) for x in probs]
	a = [o.numerator for o in odds]
	b = [o.denominator for o in odds]
	marca = [int(model.mech_obs[e]) & 1 for e in es]
	d = nulo.shape[0]
	coef = ((np.arange(1 << d)[:, None] >> np.arange(d)) & 1).astype(np.int64)
	sols = ((coef @ nulo.astype(np.int64)) & 1) ^ x0[None, :].astype(np.int64)
	masa = [0, 0]
	for x in sols.tolist():
		t, clase = 1, 0
		for j, xj in enumerate(x):
			if xj:
				t *= a[j]
				clase ^= marca[j]
			else:
				t *= b[j]
		masa[clase] += t
	total = masa[0] + masa[1]
	bit = 1 if masa[1] > masa[0] else 0
	pf = F(min(masa), total)
	return {"bit_exacto": bit, "pf_exacto": [decimal(pf, False), decimal(pf, True)],
			"acepta_1_entre_1000": pf <= F(1, 1000), "acepta_literal_1e-3": pf <= F(TAU)}


def _local_crudo(r, ls):
	ds, es = _region(r)
	out = W["decoder"].decode_shot(W["vacio"], ([idc.Island(ds, es, ls, 0)], 0))
	bit, pf, fb = int(out.obs_pred[0]), float(out.max_post_fail), int(out.mle_fallbacks)
	keep = bool(cert.RULES[RULE](len(ds), pf, fb))
	if fb:
		return bit, keep, False, 0
	e = np.array(es, dtype=np.int64)
	n = len(es)
	S = float(W["llr"][e].sum()) * (1 + 2 * n * U)
	E = float(W["e_llr"][e].sum()) * (1 + 2 * n * U)
	lo, hi = cota(pf, n, S, E)
	empate = hi >= 0.5
	pf_lo = lo if hi < 0.5 else min(lo, 1 - hi)
	pf_hi = min(hi, 0.5)
	if pf_lo <= TAU * (1 + 1e-14) and pf_hi >= TAU * (1 - 1e-14):
		ex = pf_exacto(ds, es, ls)
		coincide = ex["acepta_1_entre_1000"] == keep and ex["acepta_literal_1e-3"] == keep and (not keep or ex["bit_exacto"] == bit)
		W["banda"].append({"region": str(r), "sindrome_local": str(ls), "pf_binary64": pf, "intervalo": [lo, hi],
						   "bit": bit, "acepta": keep, **ex, "coincide": coincide})
		return bit, keep, empate, 2 if coincide else 3
	return bit, keep, empate, 1


def decision_local(r, ls):
	"""Decisión MLC de una isla mixta, con caché (región, síndrome local) y recomprobación periódica."""
	clave, cache, est = (r, ls), W["cache"], W["est"]
	v = cache.get(clave)
	if v is not None:
		est["aciertos_cache"] += 1
		if est["aciertos_cache"] % 1000 == 0:
			n = len(W["banda"])
			assert _local_crudo(r, ls) == v, "Una clave de caché no determina la decisión"
			del W["banda"][n:]
			est["recomprobaciones_cache"] += 1
		return v
	est["evaluaciones_mlc"] += 1
	if len(cache) >= 400000:
		cache.clear()
		est["vaciados_cache"] += 1
	v = cache[clave] = _local_crudo(r, ls)
	return v


def _paridad_cruda(r, ls):
	"""Paridad de una región con marca en un rechazo forzado (lógica de three_fault_parity)."""
	ds, es = _region(r)
	if not (r & W["sin_marca"]) and len(es) - len(ds) <= NULIDAD:
		return ls.bit_count() & 1, False
	out = W["decoder"].decode_shot(W["vacio"], ([idc.Island(ds, es, ls, 0)], 0))
	bit = int(out.obs_pred[0])
	if out.mle_fallbacks:
		return bit, False             # paridad MLE del decodificador de producción; sin análisis de empate
	e = np.array(es, dtype=np.int64)
	n = len(es)
	lo, hi = cota(float(out.max_post_fail), n, float(W["llr"][e].sum()) * (1 + 2 * n * U),
				  float(W["e_llr"][e].sum()) * (1 + 2 * n * U))
	return bit, hi >= 0.5


def paridad_local(r, ls):
	clave, cache, est = (r, ls), W["cache_par"], W["est"]
	v = cache.get(clave)
	if v is not None:
		est["aciertos_cache_paridad"] += 1
		if est["aciertos_cache_paridad"] % 1000 == 0:
			assert _paridad_cruda(r, ls) == v, "Una clave de caché de paridad no determina el resultado"
			est["recomprobaciones_cache_paridad"] += 1
		return v
	est["evaluaciones_paridad"] += 1
	if len(cache) >= 400000:
		cache.clear()
	v = cache[clave] = _paridad_cruda(r, ls)
	return v


def mixtas(estados):
	_, _, _, regiones = ge.classify(W["lib"], estados, np.zeros_like(estados), True)
	pred = np.zeros(len(estados), dtype=np.uint8)
	keep = np.ones(len(estados), dtype=np.uint8)
	empate = np.zeros(len(estados), dtype=bool)
	est = W["est"]
	for rcol in np.moveaxis(regiones, 1, 0):
		if not rcol.any():
			break
		norte = ((rcol & W["markmask"]) != 0).any(axis=1)
		sur = ((rcol & W["unmarked"]) != 0).any(axis=1)
		local = estados & rcol
		paridad = np.bitwise_count(local).sum(axis=1) & 1
		pred ^= np.where(norte & ~sur, paridad, 0).astype(np.uint8)
		for j in np.flatnonzero(norte & sur):
			bit, kp, t, st = decision_local(ge.number(rcol[j]), ge.number(local[j]))
			pred[j] ^= bit
			keep[j] &= kp
			empate[j] |= t
			est[f"decisiones_mlc_estado_{st}"] += 1
	return pred, keep, empate


def forzadas(estados):
	_, _, _, regiones = ge.classify(W["lib"], estados, np.zeros_like(estados), True)
	pred = np.zeros(len(estados), dtype=np.uint8)
	empate = np.zeros(len(estados), dtype=bool)
	for rcol in np.moveaxis(regiones, 1, 0):
		if not rcol.any():
			break
		for j in np.flatnonzero(((rcol & W["markmask"]) != 0).any(axis=1)):
			bit, t = paridad_local(ge.number(rcol[j]), ge.number(estados[j] & rcol[j]))
			pred[j] ^= bit
			empate[j] |= t
	return pred, empate


def procesar(s, u, true, rank, valores):
	"""Clasifica un lote y acumula conteos enteros por (grupo, composición) y el contraste binary64."""
	k, NC = W["k"], W["NC"]
	native, tick, conn, _ = ge.classify(W["lib"], s, u)
	conn64 = conn.astype(np.int64)
	cat = np.where(native < 2, native ^ true, 4).astype(np.int64)
	pred = native.astype(np.uint8).copy()
	keep = (native < 2).astype(np.uint8)
	empate = np.zeros(len(s), dtype=bool)
	mixta = native == 3
	if mixta.any():
		v, inv = np.unique(s[mixta], axis=0, return_inverse=True)
		pr, kp, em = mixtas(v)
		cat[mixta] = (1 - kp[inv].astype(np.int64)) * 2 + (pr[inv] ^ true[mixta])
		empate[mixta] = em[inv] & (kp[inv] == 0)
		pred[mixta], keep[mixta] = pr[inv], kp[inv]
	g = cat + 5 * conn64
	t = empate & ((cat == 2) | (cat == 3))
	g[t] = 10 + (cat[t] - 2) + 2 * conn64[t]
	forzada = native == 2
	if k <= 3 and forzada.any():
		v, inv = np.unique(s[forzada], axis=0, return_inverse=True)
		pr, em = forzadas(v)
		par = (pr[inv] ^ true[forzada]).astype(np.int64)
		g[forzada] = 14 + par + 2 * conn64[forzada] + 4 * em[inv].astype(np.int64)
		pred[forzada] = pr[inv]
	np.add.at(W["densa"], g * NC + rank, 1)
	W["cuenta"] += np.bincount(g, minlength=W["G"])
	W["flags"] += np.bincount(native, minlength=4)
	W["ticks"] += np.bincount(tick, minlength=W["largo_ticks"])
	for p in RATES:
		sumas = np.bincount(g, weights=valores[p], minlength=W["G"])
		acc = W["acc"][p]
		for j in np.flatnonzero(sumas):
			num, den = float(sumas[j]).as_integer_ratio()
			acc[j] += num << (ESCALA - (den.bit_length() - 1))
	return native, tick, conn, cat, pred, keep


def contrastar(s, u, native, tick, conn, pred, keep, filas):
	"""Crecimiento, ticks, conexión y decisión frente al decodificador completo de producción."""
	if len(filas) == 0:
		return
	ss, uu = s[filas], u[filas]
	_, _, _, regiones = ge.classify(W["lib"], ss, uu, True)
	nd = W["nd"]
	for jj, j in enumerate(filas):
		v = ge.number(ss[jj])
		sindrome = np.fromiter(((v >> d) & 1 for d in range(nd)), dtype=np.uint8)
		islas, ticks = W["growth"].grow(sindrome)
		esperado = sorted(sum(1 << d for d in isl.dets) for isl in islas)
		assert esperado == sorted(z for z in (ge.number(r) for r in regiones[jj]) if z) and ticks == tick[j]
		fisico = ge.number(uu[jj])
		soporte = {d for d in range(nd) if fisico >> d & 1}
		soporte.update(d for isl in islas for d in isl.dets)
		assert bool(conn[j]) == cert._connected_in_k1(soporte, W["adj"])
		bit, size, pf, fb = W["decode"](v, "mlc")
		acepta = bool(cert.RULES[RULE](size, pf, fb))
		if native[j] < 2:
			assert acepta and int(bit) == int(native[j])
		elif native[j] == 3:
			assert (int(bit), acepta) == (int(pred[j]), bool(keep[j]))
		else:
			assert not acepta
			if W["k"] <= 3:
				assert fb and int(bit) == int(pred[j])
		W["est"]["contrastes_decodificador_completo"] += 1


def _resultado(t0, historias, ejemplos, extra=None):
	densa = W["densa"]
	nz = np.flatnonzero(densa)
	valores = densa[nz].copy()
	densa[nz] = 0
	return {"nz": nz.astype(np.int64), "valores": valores, "cuenta": W["cuenta"].tolist(),
			"flags": W["flags"].tolist(), "ticks": W["ticks"].tolist(),
			"acc": {str(p): W["acc"][p] for p in RATES}, "est": dict(W["est"]), "banda": W["banda"],
			"ejemplos": ejemplos, "historias": historias, "segundos": time.time() - t0,
			"pico_mib": peak_mib(), "pid": os.getpid(), **(extra or {})}


def tarea_bloque(args):
	k, bid, tareas = args
	t0 = time.time()
	_reiniciar()
	T, masks, obs, cls, of, BIN, INS = (W[x] for x in ("T", "masks", "obs", "cls", "of", "BIN", "INS"))
	rng = random.Random(W["semilla"] + 100003 * k + bid)
	trabajo = [(b if k == 5 else 1) * (r1 - r0) for b, r0, r1 in tareas]
	objetivos = Counter(rng.choices(range(len(tareas)), weights=trabajo, k=MUESTRA_BLOQUE))
	especiales, ejemplos, historias = Counter(), [], 0
	for ti, (b, r0, r1) in enumerate(tareas):
		filas_t = T[r0:r1].astype(np.intp)
		c0, c1, c2 = filas_t[:, 0], filas_t[:, 1], filas_t[:, 2]
		n = len(filas_t)
		sb = masks[c0] ^ masks[c1] ^ masks[c2]
		ub = masks[c0] | masks[c1] | masks[c2]
		lb = obs[c0] ^ obs[c1] ^ obs[c2]
		ob = {p: of[p][c0] * of[p][c1] * of[p][c2] for p in RATES}
		if k == 3:
			rank_base = rango(np.sort(np.column_stack([cls[c0], cls[c1], cls[c2]]), axis=1), BIN)
			prefijos = [None]
		else:
			sb, ub, lb = sb ^ masks[b], ub | masks[b], lb ^ obs[b]
			ob = {p: ob[p] * of[p][b] for p in RATES}
			s4 = np.sort(np.column_stack([np.full(n, cls[b]), cls[c0], cls[c1], cls[c2]]), axis=1)
			if k == 4:
				rank_base = rango(s4, BIN)
				prefijos = [None]
			else:
				A = BIN[s4 + np.arange(4), np.arange(1, 5)]
				B = BIN[s4 + np.arange(4) + 1, np.arange(2, 6)]
				R = np.concatenate([np.zeros((n, 1), np.int64), np.cumsum(A, axis=1)], axis=1) + \
					np.concatenate([np.cumsum(B[:, ::-1], axis=1)[:, ::-1], np.zeros((n, 1), np.int64)], axis=1)
				filas_n = np.arange(n)
				prefijos = range(b)
		al_azar = Counter(rng.randrange(len(prefijos)) for _ in range(objetivos.get(ti, 0)))
		for ai, a in enumerate(prefijos):
			if a is None:
				s, u, true, rank, valores = sb, ub, lb, rank_base, ob
			else:
				s, u, true = sb ^ masks[a], ub | masks[a], lb ^ obs[a]
				ca = int(cls[a])
				pos = (s4 <= ca).sum(axis=1)
				rank = R[filas_n, pos] + INS[ca, pos]
				valores = {p: ob[p] * of[p][a] for p in RATES}
			native, tick, conn, cat, pred, keep = procesar(s, u, true, rank, valores)
			historias += len(s)
			filas = [rng.randrange(len(s)) for _ in range(al_azar.get(ai, 0))]
			for nombre, mascara in (("fallo_aceptado", cat == 1), ("mixta", native == 3), ("forzada", native == 2)):
				if especiales[nombre] < 4 and mascara.any():
					filas.append(int(np.flatnonzero(mascara)[0]))
					especiales[nombre] += 1
			if filas:
				contrastar(s, u, native, tick, conn, pred, keep, np.array(sorted(set(filas))))
			if len(ejemplos) < 3 and (cat == 1).any():
				j = int(np.flatnonzero(cat == 1)[0])
				mech = ([] if a is None else [int(a)]) + ([] if k == 3 else [int(b)]) + [int(x) for x in filas_t[j]]
				ejemplos.append({"mecanismos": mech, "sindrome": str(ge.number(s[j])), "verdadero": int(true[j]),
								 "prediccion": int(pred[j])})
	assert historias == sum(trabajo)
	return _resultado(t0, historias, ejemplos, {"k": k, "bloque": bid})


# ------------------------------------------------------------------------------------- etapas

def nuevo_estado(k, C):
	G, NC = grupos(k), math.comb(C + k - 1, k)
	return {"conteos": np.zeros(G * NC, dtype=np.uint64), "hechos": set(),
			"meta": {"cuenta": [0] * G, "flags": [0] * 4, "ticks": None, "acc": {str(p): [0] * G for p in RATES},
					 "est": {}, "banda": [], "ejemplos": [], "historias": 0, "cpu": 0.0, "pico_mib": 0.0,
					 "segundos_pared": 0.0, "procesos": []}}


def fusionar(estado, r):
	estado["conteos"][r["nz"]] += r["valores"]
	m = estado["meta"]
	m["cuenta"] = [x + y for x, y in zip(m["cuenta"], r["cuenta"])]
	m["flags"] = [x + y for x, y in zip(m["flags"], r["flags"])]
	m["ticks"] = r["ticks"] if m["ticks"] is None else [x + y for x, y in zip(m["ticks"], r["ticks"])]
	for p in m["acc"]:
		m["acc"][p] = [int(x) + y for x, y in zip(m["acc"][p], r["acc"][p])]
	est = Counter(m["est"])
	est.update(r["est"])
	m["est"] = dict(est)
	m["banda"].extend(r["banda"])
	m["ejemplos"].extend(r["ejemplos"][: max(0, 60 - len(m["ejemplos"]))])
	m["historias"] += r["historias"]
	m["cpu"] += r["segundos"]
	m["pico_mib"] = max(m["pico_mib"], r["pico_mib"])
	if r["pid"] not in m["procesos"]:
		m["procesos"].append(r["pid"])


def guardar_punto(ruta, estado, huella):
	meta = dict(estado["meta"], acc={p: [str(x) for x in v] for p, v in estado["meta"]["acc"].items()}, huella=huella)
	tmp = ruta.with_name(ruta.stem + ".tmp.npz")
	np.savez(tmp, conteos=estado["conteos"], hechos=np.array(sorted(estado["hechos"]), dtype=np.int64),
			 meta=np.frombuffer(json.dumps(meta).encode(), dtype=np.uint8))
	os.replace(tmp, ruta)


def cargar_punto(ruta, huella, k, C):
	if not ruta.exists():
		return nuevo_estado(k, C)
	with np.load(ruta) as z:
		meta = json.loads(bytes(z["meta"]).decode())
		if meta.get("huella") != huella:
			raise RuntimeError(f"{ruta} pertenece a otro plan o a otra versión del script; no se mezcla")
		meta.pop("huella")
		meta["acc"] = {p: [int(x) for x in v] for p, v in meta["acc"].items()}
		return {"conteos": z["conteos"].copy(), "hechos": set(z["hechos"].tolist()), "meta": meta}


def repartir(trabajo, n):
	acum = np.cumsum(trabajo)
	cortes = sorted(set(int(np.searchsorted(acum, acum[-1] * (i + 1) / n)) + 1 for i in range(n)))
	cortes[-1] = len(trabajo)
	return [(a, b) for a, b in zip([0] + cortes[:-1], cortes) if b > a]


def etapa(k, ctx, args, bloques_max=None):
	m, NT, primero, C = ctx["m"], ctx["NT"], ctx["primero"], ctx["C"]
	arr, trabajo, inicios = plan_tareas(k, m, primero, NT)
	verificar_particion(k, m, arr, trabajo, inicios, NT)
	bloques = repartir(trabajo, ctx["bloques"][k])
	assert bloques[0][0] == 0 and bloques[-1][1] == len(arr) and all(x[1] == y[0] for x, y in zip(bloques, bloques[1:]))
	plan = hashlib.sha256(arr.tobytes() + np.array(bloques, dtype=np.int64).tobytes() + bytes([k])).hexdigest()
	huella = {"plan": plan, "script": ctx["huellas"]["script"], "k": k}
	ruta = args.puntos / f"peso{k}.npz"
	estado = cargar_punto(ruta, huella, k, C)
	pendientes = [i for i in range(len(bloques)) if i not in estado["hechos"]]
	if bloques_max is not None:
		pendientes = pendientes[:max(0, bloques_max - len(estado["hechos"]))]
	total = int(trabajo.sum())
	print(f"peso {k}: {len(arr)} tareas, {len(bloques)} bloques, {total:,} historias; "
		  f"{len(estado['hechos'])} bloques ya hechos, {len(pendientes)} por hacer", flush=True)
	t0 = ultimo = time.time()
	hechas0 = estado["meta"]["historias"]
	previas = estado["meta"]["segundos_pared"]
	if pendientes:
		ex = ProcessPoolExecutor(args.trabajadores, initializer=_iniciar,
								 initargs=(ctx["dll"], k, ctx["cls"], ctx["of"], ctx["e_llr"], C, SEMILLA))
		try:
			orden = sorted(pendientes, key=lambda i: -int(trabajo[bloques[i][0]:bloques[i][1]].sum()))
			futuros = {ex.submit(tarea_bloque, (k, i, arr[bloques[i][0]:bloques[i][1]].tolist())): i for i in orden}
			for f in as_completed(futuros):
				r = f.result()
				fusionar(estado, r)
				estado["hechos"].add(futuros[f])
				ahora = time.time()
				hechas = estado["meta"]["historias"]
				ritmo = (hechas - hechas0) / max(ahora - t0, 1e-9)
				print(f"peso {k}: bloque {futuros[f]} listo ({len(estado['hechos'])}/{len(bloques)}), "
					  f"{hechas:,} historias ({100 * hechas / total:.1f} %), {ritmo / 1e6:.2f} M/s, "
					  f"faltan ~{(total - hechas) / max(ritmo, 1) / 60:.0f} min", flush=True)
				if ahora - ultimo > GUARDAR_CADA:
					estado["meta"]["segundos_pared"] = previas + ahora - t0
					guardar_punto(ruta, estado, huella)
					ultimo = ahora
		except BaseException:
			ex.shutdown(wait=False, cancel_futures=True)
			raise
		ex.shutdown()
		estado["meta"]["segundos_pared"] = previas + time.time() - t0
		guardar_punto(ruta, estado, huella)
	estado["completo"] = len(estado["hechos"]) == len(bloques)
	estado["plan"] = {"tareas": len(arr), "bloques": len(bloques), "huella_plan": plan,
					  "historias_esperadas": total, "particion_verificada": True}
	if estado["completo"]:
		assert estado["meta"]["historias"] == total == math.comb(m, k)
	return estado


def pesos_bajos(k, ctx):
	"""Pesos 1 y 2 en el proceso principal, con todas las historias contrastadas como en el estudio publicado."""
	t0 = time.time()
	_iniciar(ctx["dll"], k, ctx["cls"], ctx["of"], ctx["e_llr"], ctx["C"], SEMILLA)
	masks, obs, cls, of, BIN = (W[x] for x in ("masks", "obs", "cls", "of", "BIN"))
	combos = np.array(list(itertools.combinations(range(W["m"]), k)), dtype=np.intp).reshape(-1, k)
	ejemplos = []
	for i in range(0, len(combos), LOTE):
		cb = combos[i:i + LOTE]
		s, u, true = masks[cb[:, 0]].copy(), masks[cb[:, 0]].copy(), obs[cb[:, 0]].copy()
		valores = {p: of[p][cb[:, 0]].copy() for p in RATES}
		for col in range(1, k):
			s ^= masks[cb[:, col]]
			u |= masks[cb[:, col]]
			true ^= obs[cb[:, col]]
			for p in RATES:
				valores[p] = valores[p] * of[p][cb[:, col]]
		rank = rango(np.sort(cls[cb], axis=1), BIN)
		native, tick, conn, cat, pred, keep = procesar(s, u, true, rank, valores)
		contrastar(s, u, native, tick, conn, pred, keep, np.arange(len(s)))
	r = _resultado(t0, len(combos), ejemplos)
	estado = nuevo_estado(k, ctx["C"])
	fusionar(estado, r)
	estado["meta"]["segundos_pared"] = time.time() - t0
	estado["completo"] = True
	estado["plan"] = {"historias_esperadas": math.comb(W["m"], k)}
	assert estado["meta"]["historias"] == math.comb(W["m"], k)
	return estado


# ------------------------------------------------------------------------------- masas exactas

def composiciones(k, C):
	comps = np.array(list(itertools.combinations_with_replacement(range(C), k)), dtype=np.int64)
	return comps, rango(comps, binomios(C))


def totales_composicion(comps, tam):
	"""Número de historias de cada composición: prod_c C(n_c, k_c) (índices en orden lexicográfico)."""
	out = []
	for fila in comps.tolist():
		t = 1
		for c, kc in Counter(fila).items():
			t *= math.comb(int(tam[c]), kc)
		out.append(t)
	return out


def horner(valores, comps, A):
	"""sum_i valores[i] * prod_j A[comps[i, j]] con enteros exactos (comps en orden lexicográfico)."""
	cur, v = comps, valores
	for nivel in range(comps.shape[1], 0, -1):
		ult = cur[:, nivel - 1].tolist()
		if nivel > 1:
			cambia = np.ones(len(cur), dtype=bool)
			cambia[1:] = np.any(cur[1:, :nivel - 1] != cur[:-1, :nivel - 1], axis=1)
		else:
			cambia = np.zeros(len(cur), dtype=bool)
			cambia[0] = True
		ini = np.flatnonzero(cambia).tolist()
		fin = ini[1:] + [len(cur)]
		nuevo = []
		for a, b in zip(ini, fin):
			acc = 0
			for i in range(a, b):
				x = v[i]
				if x:
					acc += A[ult[i]] * x
			nuevo.append(acc)
		cur = cur[ini, :nivel - 1] if nivel > 1 else None
		v = nuevo
	return v[0]


def masas_capa(k, estado, exacta, C, tam, completo):
	"""Masas exactas de cada clase de cota y de cada grupo publicado, más las comprobaciones de identidad."""
	t0 = time.time()
	G, NC = grupos(k), math.comb(C + k - 1, k)
	comps, rangos = composiciones(k, C)
	tot = totales_composicion(comps, tam)
	assert max(tot) < 2 ** 32, "Un conteo por composición podría desbordar uint32"
	tabla = estado["conteos"].reshape(G, NC)
	out = {"composiciones": NC, "max_historias_por_composicion": max(tot)}
	if completo:
		por_comp = tabla.sum(axis=0)[rangos]
		assert np.array_equal(por_comp, np.array(tot, dtype=np.uint64)), "Conteos por composición distintos de prod C(n_c, k_c)"
		out["conteos_por_composicion"] = "cada composición suma exactamente prod_c C(n_c, k_c)"
	masas = {p: {} for p in RATES}
	for p in RATES:
		e = exacta[p]
		escala = e["base"] / F(e["den"]) ** k
		assert escala * horner(tot, comps, e["A"]) == e["law"][k], "Las clases no reproducen la ley exacta"
		for nombre, gs in CLASES_COTA.items():
			gs = [g for g in gs if g < G]
			fila = tabla[gs].sum(axis=0)[rangos]
			masas[p][nombre] = escala * horner([int(x) for x in fila], comps, e["A"]) if fila.any() else F(0)
		if k <= 4:
			pub = {}
			for j in range(10):
				gs = [g for g in range(G) if publicado_de(g, k) == j]
				fila = tabla[gs].sum(axis=0)[rangos] if gs else np.zeros(NC, dtype=np.uint64)
				pub[j] = escala * horner([int(x) for x in fila], comps, e["A"]) if fila.any() else F(0)
			masas[p]["_publicados"] = pub
			if k == 3:
				par = {}
				for c in range(4):    # desconexo correcto/errado, conexo correcto/errado
					conn, bit = divmod(c, 2)
					gs = [14 + bit + 2 * conn, 18 + bit + 2 * conn]
					fila = tabla[gs].sum(axis=0)[rangos]
					par[c] = escala * horner([int(x) for x in fila], comps, e["A"]) if fila.any() else F(0)
				masas[p]["_paridad"] = par
		if completo:
			assert sum(v for n, v in masas[p].items() if not n.startswith("_")) == e["law"][k], "Las clases no suman la capa"
	out["segundos_masas"] = time.time() - t0
	return masas, out


def publicado_de(g, k):
	"""Índice de la disposición publicada (categoría + 5 · conexo) que corresponde a cada grupo."""
	if g < 10:
		return g
	if g < 14:
		cat, conn = 2 + (g - 10) % 2, (g - 10) // 2
		return cat + 5 * conn
	bit, conn = (g - 14) % 2, ((g - 14) // 2) % 2
	return 2 + bit + 5 * conn if k <= 2 else 4 + 5 * conn


def contraste_flotante(estado, masas, exacta, k):
	"""La suma binary64 (con su relleno demostrado) debe encerrar la masa exacta de cada clase."""
	G = grupos(k)
	for p in RATES:
		acc = estado["meta"]["acc"][str(p)]
		for nombre, gs in CLASES_COTA.items():
			gs = [g for g in gs if g < G]
			x = exacta[p]["base"] * F(sum(int(acc[g]) for g in gs), 1 << ESCALA)
			assert x * (1 - TOL) <= masas[p][nombre] <= x / (1 - TOL), f"Contraste binary64 fuera de tolerancia ({nombre}, p={p})"
	return "las masas exactas caen dentro del relleno demostrado de la suma binary64 en todas las clases y tasas"


# ------------------------------------------------------------------------------------- regresión

def regresion(k, estado, masas, publicado):
	sh = publicado["weight_four_reference"]["shells"][k - 1]
	assert sh["weight"] == k
	G = grupos(k)
	cuenta = [0] * 10
	for g in range(G):
		cuenta[publicado_de(g, k)] += estado["meta"]["cuenta"][g]
	assert cuenta == sh["counts"], f"Peso {k}: conteos {cuenta} distintos de los publicados {sh['counts']}"
	assert estado["meta"]["flags"] == sh["flags"], f"Peso {k}: banderas distintas"
	assert estado["meta"]["ticks"] == sh["ticks"], f"Peso {k}: ticks distintos"
	for p in RATES:
		fila = sh["rates"][str(p)]
		for j in range(10):
			v = masas[p]["_publicados"][j] * (1 << 192)
			assert int(fila["lower_units"][j]) <= v <= int(fila["upper_units"][j]), f"Peso {k}: masa {j} fuera del intervalo publicado"
	out = {"conteos_identicos": True, "banderas_identicas": True, "ticks_identicos": True,
		   "masas_exactas_dentro_del_intervalo_publicado": True}
	if k == 3:
		par = publicado["three_fault_parity"]
		mias = [sum(estado["meta"]["cuenta"][g] for g in (14 + b + 2 * c, 18 + b + 2 * c)) for c in (0, 1) for b in (0, 1)]
		assert mias == par["counts"], f"Paridad de peso 3 distinta: {mias} frente a {par['counts']}"
		for p in RATES:
			for c in range(4):
				v = masas[p]["_paridad"][c] * (1 << 192)
				assert int(par["rates"][str(p)]["lower"][c]) <= v <= int(par["rates"][str(p)]["upper"][c])
		out["paridad_peso_3"] = "conteos idénticos y masas exactas dentro del intervalo publicado"
	return out


# --------------------------------------------------------------------------------------- cotas

def cotas_desde(a, b, r, cola):
	"""a, b, r: intervalos de masa de aceptados fallidos, aceptados correctos y rechazos fallidos."""
	(al, au), (bl, bu), (rl, ru) = a, b, r
	return {"risk": [al / (al + bu + cola), (au + cola) / (au + cola + bl)],
			"P_accept": [al + bl, min(F(1), au + bu + cola)],
			"P_fail_and_accept": [al, min(F(1), au + cola)],
			"P_log": [al + rl, min(F(1), au + ru + cola)]}


def formato(c):
	return {n: cert._bounds(lo, hi) for n, (lo, hi) in c.items()}


def relacion(x, y):
	xl, xh = map(F, x)
	yl, yh = map(F, y)
	return "d7_menor" if xh < yl else "d7_mayor" if xl > yh else "solapan"


def ensamblar(capas, masas, exacta, circ, publicado):
	p0 = RATES[0]
	mc7 = publicado["circuit_checks"]["d7"]
	assert mc7["p"] == p0 and mc7["shots"] == 300000
	U_log = verified_mc_upper(mc7["metrics"]["P_log"])
	U_conj = verified_mc_upper(mc7["metrics"]["P_fail_and_accept"])
	salida, abierto = {}, {}
	for p in RATES:
		e = exacta[p]
		S = lambda nombre, ks=range(1, 6): sum((masas[k][p][nombre] for k in ks), F(0))
		a = S("aceptado_fallido")
		b = e["base"] + S("aceptado_correcto")
		r_lo = S("rechazado_fallido") + S("forzado_fallido", (1, 2, 3))
		empates = S("empate_correcto") + S("empate_fallido") + S("forzado_empate_correcto", (1, 2, 3)) + \
			S("forzado_empate_fallido", (1, 2, 3))
		sin_paridad = S("rechazado_sin_paridad", (4, 5))
		assert S("rechazado_sin_paridad", (1, 2, 3)) == 0
		r_hi = r_lo + empates + sin_paridad
		cola = e["cola6"]
		det = cotas_desde((a, a), (b, b), (r_lo, r_hi), cola)
		Rn, Rx = circ[p]["R_min"], circ[p]["R_max"]
		cir = cotas_desde((Rn * a, Rx * a), (Rn * b, Rx * b), (Rn * r_lo, Rx * r_hi), Rx * cola)
		# Monte Carlo publicado (ley del circuito, p0): en el suceso de cobertura simultánea A,
		# P_circ,p0(E) <= U. Para p <= p0: P_DEM,p(E, |x| >= w) <= (base_p / base_p0) rho^w P_DEM,p0(E)
		# y P_DEM,p0(E) <= P_circ,p0(E) / R_min(p0). Vale para todo w y toda tasa a la vez en A.
		base0 = exacta[p0]["base"]
		rho = max(o / o0 for o, o0 in zip(e["odds"], exacta[p0]["odds"]))
		assert 0 < rho <= 1
		factor = e["base"] / base0
		hasta3 = S("aceptado_fallido", (1, 2, 3)) + S("rechazado_fallido", (1, 2, 3)) + \
			S("empate_correcto", (1, 2, 3)) + S("empate_fallido", (1, 2, 3)) + S("forzado_fallido", (1, 2, 3)) + \
			S("forzado_empate_correcto", (1, 2, 3)) + S("forzado_empate_fallido", (1, 2, 3))
		if p == p0:
			conj_mc, log_mc = U_conj, U_log
		else:
			Rn0 = circ[p0]["R_min"]
			conj_mc = Rx * (a + factor * rho ** 6 * U_conj / Rn0)
			log_mc = Rx * (hasta3 + factor * rho ** 4 * U_log / Rn0)
		mc = dict(cir)
		mc["P_fail_and_accept"] = [cir["P_fail_and_accept"][0], min(cir["P_fail_and_accept"][1], conj_mc)]
		mc["risk"] = [cir["risk"][0], min(cir["risk"][1], mc["P_fail_and_accept"][1] / cir["P_accept"][0])]
		mc["P_log"] = [cir["P_log"][0], min(cir["P_log"][1], log_mc)]
		pub = publicado["rates"][str(p)]
		d5 = pub["d5_reference"]
		f_det, f_cir, f_mc = formato(det), formato(cir), formato(mc)
		anchura = {}
		for n in det:
			nl, nh = det[n]
			ol, oh = map(F, pub["deterministic"][n])
			anchura[n] = {"publicada_relativa": float((oh - ol) / oh) if oh else 0.0,
						  "nueva_relativa": float((nh - nl) / nh) if nh else 0.0,
						  "estrechamiento": float((oh - ol) / (nh - nl)) if nh > nl else None,
						  "techo_publicado_sobre_nuevo": float(oh / nh) if nh else None}
		contencion = {n: F(pub["deterministic"][n][0]) <= det[n][0] and det[n][1] <= F(pub["deterministic"][n][1]) for n in det}
		salida[str(p)] = {
			"deterministas_ley_dem": f_det,
			"deterministas_ley_circuito": f_cir,
			"con_mc_99_ley_circuito": f_mc,
			"publicado_deterministas": pub["deterministic"],
			"publicado_con_mc_99": pub["with_mc_99"],
			"nuevo_dentro_del_publicado": contencion,
			"anchuras": anchura,
			"d5_referencia": d5,
			"d7_frente_a_d5_deterministas": {n: relacion(f_det[n], d5[n]) for n in ("risk", "P_fail_and_accept", "P_log", "P_accept")},
			"d7_frente_a_d5_con_mc": {n: relacion(f_mc[n], d5[n]) for n in ("risk", "P_fail_and_accept", "P_log", "P_accept")},
			"aceptacion": {"d7": f_det["P_accept"], "d5": d5["P_accept"]},
			"fallos_aceptados_peso_5": [decimal(masas[5][p]["aceptado_fallido"], False), decimal(masas[5][p]["aceptado_fallido"], True)],
			"cola_peso_6_o_mas": [decimal(cola, False), decimal(cola, True)],
			"factor_razon_odds": decimal(rho, True), "factor_base": decimal(factor, True),
			"factor_circuito": [decimal(Rn, False), decimal(Rx, True)],
		}
		abierto[str(p)] = {"masa_sin_paridad_pesos_4_y_5": [decimal(sin_paridad, False), decimal(sin_paridad, True)],
						   "masa_con_empate_de_paridad": [decimal(empates, False), decimal(empates, True)],
						   "cola_peso_6_o_mas": [decimal(cola, False), decimal(cola, True)],
						   "P_log_ley_dem": f_det["P_log"]}
	return salida, abierto


# ---------------------------------------------------------------------------------------- main

def main():
	if not __debug__:
		raise RuntimeError("Ejecutar sin -O: las comprobaciones son parte del resultado")
	parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
	parser.add_argument("--trabajadores", type=int, default=8)
	parser.add_argument("--prueba", action="store_true", help="pesos 1-3 completos y pocos bloques de 4 y 5")
	parser.add_argument("--bloques-prueba", type=int, default=2)
	parser.add_argument("--output", type=Path, default=SALIDA)
	parser.add_argument("--puntos", type=Path, default=PUNTOS)
	args = parser.parse_args()
	conteos_ruta = args.output.with_name(args.output.stem + "_conteos.npz")
	for ruta in (args.output, conteos_ruta):
		if ruta.exists():
			raise SystemExit(f"{ruta} ya existe; este script no sobrescribe resultados")
	args.puntos.mkdir(parents=True, exist_ok=True)
	t_ini = time.time()
	print(alta_calidad(), flush=True)
	publicado = json.loads(PUBLICADO.read_text(encoding="utf-8"))
	assert publicado["setup"]["policy"] == "Z sector, one observable, degree growth, no extra ticks, MLC, local pfail <= .001, no fallback"
	huellas = {"script": sha(__file__), "publicado": sha(PUBLICADO),
			   **{n: sha(ROOT / n) for n in ("g4_espacial.py", "island_decoder.py", "certified_postsel_demo.py",
											  "g4_crecimiento_grafo.cpp", "codes.py", "g4_surface_temporal.py",
											  "g4_distancia_siete.py")}}
	costes = {}
	t = time.time()
	model, exacta, cls, C, soportes, marcas = ley()
	tam = np.bincount(cls, minlength=C)
	circ = ley_circuito(model)
	costes["ley"] = time.time() - t
	print(f"ley: {model.num_mechanisms} mecanismos, {C} clases, {costes['ley']:.1f}s", flush=True)
	auto, e_llr = autocomprobaciones(model, cls, C)
	print(f"autocomprobaciones: {auto['segundos']:.1f}s, LLR {auto['llr']['error_max_en_ulp']:.2f} ulp, "
		  f"exp {auto['exp']['error_max_en_ulp']:.2f} ulp", flush=True)
	m = model.num_mechanisms
	T = np.fromiter(itertools.combinations(range(m), 3), dtype=np.dtype((np.int16, (3,))), count=math.comb(m, 3))
	of = {p: np.array([float(x) for x in exacta[p]["odds"]]) for p in RATES}
	capas, masas, resumen, regr = {}, {}, {}, {}
	with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
		CARGADAS.append(ge.library(Path(tmp), True))
		ctx = {"m": m, "NT": len(T), "primero": T[:, 0].astype(np.int64), "C": C, "cls": cls, "of": of,
			   "e_llr": e_llr, "dll": Path(tmp) / "geometry_wide.dll", "huellas": huellas,
			   "bloques": BLOQUES_PRUEBA if args.prueba else BLOQUES}
		del T
		try:
			for k in range(1, 6):
				t = time.time()
				if k <= 2:
					capas[k] = pesos_bajos(k, ctx)
				else:
					limite = args.bloques_prueba if (args.prueba and k >= 4) else None
					capas[k] = etapa(k, ctx, args, limite)
				completo = capas[k]["completo"]
				masas[k], info = masas_capa(k, capas[k], exacta, C, tam, completo)
				info["contraste_binary64"] = contraste_flotante(capas[k], masas[k], exacta, k) if completo else "capa incompleta (prueba)"
				if k <= 4 and completo:
					regr[k] = regresion(k, capas[k], masas[k], publicado)
					print(f"peso {k}: regresión frente al estudio publicado superada", flush=True)
				costes[f"peso_{k}"] = time.time() - t
				resumen[k] = info
				print(f"peso {k}: {capas[k]['meta']['historias']:,} historias, completo={completo}, {costes[f'peso_{k}']:.1f}s", flush=True)
		finally:
			W.clear()
			if os.name == "nt":
				import _ctypes
				for lib in CARGADAS:
					_ctypes.FreeLibrary(lib._handle)
				CARGADAS.clear()
	if not args.prueba:
		assert all(capas[k]["completo"] for k in range(1, 6)) and sorted(regr) == [1, 2, 3, 4]
	t = time.time()
	cotas, abierto = ensamblar(capas, masas, exacta, circ, publicado)
	costes["ensamblado"] = time.time() - t
	banda = [x for k in capas for x in capas[k]["meta"]["banda"]]
	unicos = {(x["region"], x["sindrome_local"]): x for x in banda}
	est_total = Counter()
	for k in capas:
		est_total.update(capas[k]["meta"]["est"])
	resultado = {
		"configuracion": {"distancia": 7, "rondas": 3, "distancia_referencia": 5, "rondas_referencia": 3, "tasas": list(RATES),
						  "politica": publicado["setup"]["policy"], "pesos_enumerados": [1, 2, 3, 4, 5],
						  "prueba": args.prueba, "trabajadores": args.trabajadores,
						  "metodo": "Conteo entero de historias por (grupo, composición de clases); masas con enteros y racionales exactos"},
		"huellas_sha256": huellas,
		"ley": {"mecanismos": m, "soportes": {str(a): b for a, b in soportes.items()}, "con_marca_logica": len(marcas),
				"clases": [{"mecanismos": int(tam[c]),
							"odds": {str(p): f"{exacta[p]['clase'][c].numerator}/{exacta[p]['clase'][c].denominator}" for p in RATES}}
						   for c in range(C)],
				"leyes_de_peso": {str(p): {str(k): [decimal(exacta[p]["law"][k], False), decimal(exacta[p]["law"][k], True)]
											for k in range(6)} for p in RATES},
				"representacion": "Cada probabilidad del DEM de Stim (binary64) se toma como racional exacto; los errores con la misma "
								  "proyección al sector Z se combinan con la fórmula XOR exacta; odds = q/(1-q) exactas; clase = tupla "
								  "exacta de odds en las cuatro tasas.",
				"frente_a_ley_del_circuito": {str(p): {kk: (str(vv) if isinstance(vv, F) else vv) for kk, vv in v.items()}
											  for p, v in circ.items()}},
		"autocomprobaciones": auto,
		"capas": {str(k): {"historias": capas[k]["meta"]["historias"], "completa": capas[k]["completo"],
						   "conteos_por_grupo": capas[k]["meta"]["cuenta"], "banderas": capas[k]["meta"]["flags"],
						   "ticks": capas[k]["meta"]["ticks"], "plan": capas[k]["plan"], "estadisticas": capas[k]["meta"]["est"],
						   "ejemplos_fallo_aceptado": capas[k]["meta"]["ejemplos"][:12],
						   "segundos_pared": capas[k]["meta"]["segundos_pared"], "cpu_segundos": capas[k]["meta"]["cpu"],
						   "pico_mib_proceso": capas[k]["meta"]["pico_mib"], "procesos": len(capas[k]["meta"]["procesos"]),
						   "masas_exactas": {str(p): {n: [unidades(v, False), unidades(v, True)] for n, v in masas[k][p].items()
													  if not n.startswith("_")} for p in RATES},
						   "unidades_masa_bits": UNIDADES, **resumen[k]} for k in capas},
		"regresion_pesos_1_a_4": {str(k): v for k, v in regr.items()},
		"fallos_aceptados_por_peso": {str(k): capas[k]["meta"]["cuenta"][1] + capas[k]["meta"]["cuenta"][6] for k in capas},
		"umbral": {"evaluaciones_mlc_locales": est_total.get("evaluaciones_mlc", 0),
				   "decisiones_mlc_por_estado": {k: v for k, v in est_total.items() if k.startswith("decisiones_mlc_estado_")},
				   "recomprobaciones_de_cache": est_total.get("recomprobaciones_cache", 0) + est_total.get("recomprobaciones_cache_paridad", 0),
				   "casos_en_banda": len(unicos), "casos_en_banda_que_no_coinciden": sum(1 for x in unicos.values() if not x["coincide"]),
				   "detalle_banda": list(unicos.values())[:200],
				   "estados": "0 fallback (estructural), 1 decidido por la cota demostrada, 2 en banda y recalculado exacto: coincide, 3 en banda: no coincide"},
		"cotas": cotas,
		"fallo_global_abierto": abierto,
		"coste": {"segundos_pared_total": time.time() - t_ini, "por_etapa": costes,
				  "cpu_segundos_por_capa": {str(k): capas[k]["meta"]["cpu"] for k in capas}},
		"entorno": {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
					"stim": stim.__version__, "platform": platform.platform(), "procesador": platform.processor()},
	}
	np.savez_compressed(conteos_ruta, **{f"peso_{k}": capas[k]["conteos"] for k in capas}, clases=cls)
	with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=args.output.parent, delete=False, suffix=".tmp") as f:
		json.dump(resultado, f, indent=2, ensure_ascii=False)
		f.write("\n")
	if args.output.exists():
		os.remove(f.name)
		raise SystemExit(f"{args.output} apareció durante la corrida; no se sobrescribe")
	os.replace(f.name, args.output)
	print("Verificado", args.output, flush=True)


if __name__ == "__main__":
	main()
