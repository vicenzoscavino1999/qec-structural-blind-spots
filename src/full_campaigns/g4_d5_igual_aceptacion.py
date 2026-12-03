"""G4 · Seguimiento 4 · Fase A: d = 5 más estricta, a igual aceptación que d = 7 (superficie, T = 3).

La política de partida es la congelada del estudio publicado de d = 5 (results/g4_surface_d5_t3.json, que sólo
se lee): sector Z, un observable, crecimiento por grado sin ticks extra, MLC local con pfail <= 1e-3, sin
fallback, priors fijados en p0 = 0,002. d = 7 queda como una sola caja: su política no cambia y su aceptación y
su riesgo son los certificados en results/g4_superficie_d7_peso5.json (sólo se leen).

Tres reglas más estrictas para d = 5, siempre sobre los bloques que la política ya acepta. La moneda U_B es
uniforme e independiente de la historia física y de su resultado lógico:
  R0(q)     descarte al azar: acepta con probabilidad q.
  R1(j, θ)  por posterior. score(B) = máximo, sobre las islas mixtas del bloque, del pfail local exacto
            min(r, 1 - r), con racionales y los priors binary64 del decodificador tomados exactos (calibración
            original, p0 = 0,002); 0 si el bloque no tiene islas mixtas. Los scores se agrupan en los niveles de
            una rejilla fija, declarada antes de la corrida: serie 1-3 entre 1e-3 y 1e-14, el nivel (0, 1e-14] y
            el nivel exacto 0. Se rechazan enteros los niveles más altos que j y el nivel j con probabilidad 1 - θ.
  R2(z, θ)  por tamaño. z(B) = detectores de la mayor región del bloque (0 con síndrome vacío). Se rechazan
            enteros los tamaños mayores que z y el tamaño z con probabilidad 1 - θ.
Con la moneda, la masa aceptada y la fallida son lineales a trozos en el parámetro:
A(j, θ) = A(nivel menos sospechoso que j) + θ A(nivel j), y lo mismo para el fallo.

Etapas (subcomandos), cada una condición de la siguiente:
  enumerar  Ley exacta de d = 5, autocomprobaciones, pesos 1 a 4 con el mismo motor y regresión frente al
            estudio publicado (condición previa) y peso 5 completo en varios procesos, con puntos de
            recuperación. Las historias se cuentan enteras por (grupo, composición de clases); las aceptadas,
            además, por (nivel de R1, fallo, composición) y por (tamaño de R2, fallo, composición). Las masas se
            evalúan al final con enteros exactos. Escribe las masas del lado de la aceptación (_aceptacion.json)
            y, aparte y sin imprimirlas, las de fallo (_fallo.json).
  calibrar  Lee sólo _aceptacion.json y la aceptación certificada de d = 7. Fija, por tasa, ley y regla, el
            rango de parámetros compatible, el reparto del rechazo y la huella de todo ello (_calibracion.json).
  evaluar   Comprueba las huellas y sólo entonces lee las masas de fallo: riesgo de d = 5 en todo el rango de
            aceptación compatible frente al de d = 7, curvas certificadas de riesgo frente a aceptación y suelo
            físico de peso cinco.

Uso:  .venv\\Scripts\\python.exe -B g4_d5_igual_aceptacion.py enumerar [--trabajadores 8] [--prueba]
      .venv\\Scripts\\python.exe -B g4_d5_igual_aceptacion.py calibrar
      .venv\\Scripts\\python.exe -B g4_d5_igual_aceptacion.py evaluar
      (las tres aceptan --salida BASE para escribir en otra ruta; enumerar también --puntos CARPETA)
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
from g4_surface_temporal import ROOT, RATES, RULE, design, peak_mib

sys.set_int_max_str_digits(0)   # las masas exactas son enteros de miles de cifras

PUBLICADO = ROOT / "results" / "g4_surface_d5_t3.json"
D7 = ROOT / "results" / "g4_superficie_d7_peso5.json"
SALIDA = ROOT / "results" / "g4_d5_igual_aceptacion"
DISTANCIA = 5
SEMILLA = 2026113004
LOTE = 32768                  # filas por lote: también el límite de términos de cada suma de contraste
U = 2.0 ** -53                # unidad de redondeo de binary64
TAU = 1e-3                    # umbral de la regla congelada
EXP_ULP = 16                  # cota supuesta del error de np.exp (se comprueba empíricamente muy por debajo)
NULIDAD = 12                  # enum_nullity_cap del MLC: a lo sumo 4096 soluciones enumeradas
BLOQUES = {3: 16, 4: 32, 5: 96}
BLOQUES_PRUEBA = {3: 16, 4: 200, 5: 4000}   # bloques chicos para la prueba corta
GUARDAR_CADA = 600            # segundos entre puntos de recuperación
MUESTRA_BLOQUE = 24           # historias al azar por bloque contrastadas con el decodificador completo
ESCALA = 1100                 # las sumas binary64 de contraste se acumulan exactas en unidades de 2^-1100
TOL = F(32768 + 16, 1 << 51)  # relleno del contraste en coma flotante (el mismo del estudio publicado)
CONTRASTE_DIRECTO = 997       # cada tantos pfail exactos nuevos se repite el cálculo solución por solución
LIM_EXTRA = 4_000_000         # entradas del acumulador disperso de R1/R2 antes de compactarlo

# Rejilla de R1, fijada antes de la corrida: t_0 = 1e-3 > t_1 = 3e-4 > t_2 = 1e-4 > ... > t_22 = 1e-14.
UMBRALES = []
for _e in range(3, 15):
	UMBRALES.append(F(1, 10 ** _e))
	if _e < 14:
		UMBRALES.append(F(3, 10 ** (_e + 1)))
UMBRALES_F = [float(t) for t in UMBRALES]
NB = len(UMBRALES) + 1        # niveles 0..21: (t_{j+1}, t_j] (el 0 sin techo); 22: (0, t_22]; 23: score exacto 0
CERO = NB - 1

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
ACEPTACION = {   # clases del lado de la aceptación (sin separar el fallo)
	"aceptadas": ("aceptado_correcto", "aceptado_fallido"),
	"rechazo_posterior": ("rechazado_correcto", "rechazado_fallido", "empate_correcto", "empate_fallido"),
	"rechazo_forzado": ("rechazado_sin_paridad", "forzado_correcto", "forzado_fallido",
						"forzado_empate_correcto", "forzado_empate_fallido"),
}


def grupos(k):
	return 22 if k <= 3 else 14


def sha(path):
	return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def sha_bytes(b):
	return hashlib.sha256(b).hexdigest()


def fr(x):
	x = F(x)
	return f"{x.numerator}/{x.denominator}"


def nivel_exacto(x):
	"""Nivel de R1 de un pfail exacto (0 = el más sospechoso)."""
	if x == 0:
		return CERO
	return sum(1 for t in UMBRALES[1:] if t >= x)


def nivel_flotante(x):
	if x == 0.0:
		return CERO
	return sum(1 for t in UMBRALES_F[1:] if t >= x)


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


def decimal(x, techo):
	return cert._endpoint(F(x), ROUND_CEILING if techo else ROUND_FLOOR)


def intervalo(lo, hi):
	return [decimal(lo, False), decimal(hi, True)]


# ------------------------------------------------------------------------------------------ ley

def ley():
	"""Probabilidades exactas, clases de mecanismos y leyes de peso exactas hasta cinco."""
	model, laws = ge.exact_laws(DISTANCIA, 3, exact_odds=True)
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
	"""Factor que transporta la ley del DEM de Stim a la ley ideal del circuito, por tasa: para todo suceso E,
    R_min · P_DEM(E) <= P_circuito(E) <= R_max · P_DEM(E) (el mismo método que en d = 7)."""
	salida = {}
	with localcontext() as ctx:
		ctx.prec = 60
		for p in RATES:
			circuit, op, sel = design(3, p, DISTANCIA)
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
					silenciosos += 1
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
			margen = F(1, 10 ** 40)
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
	# 5. Rejilla de R1: estrictamente decreciente y niveles iguales a los de una búsqueda directa.
	assert len(UMBRALES) == 23 and all(a > b for a, b in zip(UMBRALES, UMBRALES[1:]))
	assert UMBRALES[0] == F(1, 1000) and UMBRALES[-1] == F(1, 10 ** 14)
	prueba = [F(0), F(TAU), F(1, 1000)] + list(UMBRALES) + [t * F(1001, 1000) for t in UMBRALES] + \
			 [t * F(999, 1000) for t in UMBRALES] + [F(int(x), 10 ** 18) for x in rng.integers(1, 10 ** 15, 2000)]
	for x in prueba:
		if x == 0:
			esperado = CERO
		else:
			esperado = next((j for j in range(NB - 2) if x > UMBRALES[j + 1]), NB - 2)
		assert nivel_exacto(x) == esperado
	out["rejilla_R1"] = {"umbrales": [str(t) for t in UMBRALES], "niveles": NB,
						 "comprobacion": f"niveles iguales a una búsqueda directa en {len(prueba)} valores"}
	out["segundos"] = time.time() - t0
	return out, e_llr


# ---------------------------------------------------------------------------- procesos de trabajo

W = {}


def _iniciar(dll, k, cls, of, e_llr, C, semilla):
	alta_calidad()
	_, model, _ = design(3, RATES[0], DISTANCIA)
	lib = cargar(dll)
	near, single, marked = ge.graph(lib, model)
	nd = model.num_detectors
	masks = ge.packed([sum(1 << d for d in ds) for ds in model.mech_dets], True)
	m = len(masks)
	T = np.fromiter(itertools.combinations(range(m), 3), dtype=np.dtype((np.int16, (3,))), count=math.comb(m, 3))
	G, NC = grupos(k), math.comb(C + k - 1, k)
	odds = [F(float(p)) / (1 - F(float(p))) for p in model.probs]
	unicas = sorted(set(odds))
	idx = {v: i for i, v in enumerate(unicas)}
	W.clear()
	W.update(k=k, model=model, lib=lib, near=near, nd=nd, masks=masks, m=m, T=T, G=G, NC=NC, C=C, cls=cls,
			 of=of, e_llr=e_llr, llr=np.asarray(model.llrs, dtype=np.float64), obs=model.mech_obs.astype(np.uint8),
			 markmask=ge.packed([marked], True)[0], unmarked=ge.packed([single ^ marked], True)[0],
			 sin_marca=single ^ marked, decoder=idc.IslandDecoder(model, inner="mlc"),
			 vacio=np.zeros(nd, dtype=np.uint8), decode=cert._cache_decoder(model, cert._cache_growth(model)),
			 growth=idc.IslandGrowth(model), adj=[{i for i in range(nd) if nb >> i & 1} for nb in near],
			 BIN=binomios(C), INS=np.array([[math.comb(c + q, q + 1) for q in range(5)] for c in range(C)], dtype=np.int64),
			 densa=np.zeros(G * NC, dtype=np.uint32), cache={}, cache_par={}, semilla=semilla,
			 largo_ticks=max(5, lib.tick_limit + 1),
			 odds_ex=odds, odds_clase=np.array([idx[v] for v in odds], dtype=np.int64),
			 odds_a=[v.numerator for v in unicas], odds_b=[v.denominator for v in unicas],
			 marca=np.array([int(o) & 1 for o in model.mech_obs], dtype=np.int64))
	_reiniciar()


def _reiniciar():
	W["cuenta"] = np.zeros(W["G"], dtype=np.int64)
	W["flags"] = np.zeros(4, dtype=np.int64)
	W["ticks"] = np.zeros(W["largo_ticks"], dtype=np.int64)
	W["acc"] = {p: [0] * W["G"] for p in RATES}
	W["est"] = Counter()
	W["banda"] = []
	W["extra"] = []
	W["extra_n"] = 0
	W["extra_lim"] = LIM_EXTRA


def cota(pf, n, S, E):
	"""Intervalo demostrado para r = M_otra / (M_0 + M_1) exacta a partir del pfail binary64 del MLC
    (la misma cota del seguimiento 3; ver su documentación)."""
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


def _soluciones(ds, es, ls):
	model = W["model"]
	H, s, probs, _ = idc._build_local_problem(model, idc.Island(ds, es, ls, 0))
	assert all(float(x) == float(model.probs[e]) for x, e in zip(probs, es))
	x0, nulo = idc._solve_gf2_particular_and_nullspace(H, s)
	assert x0 is not None and nulo.shape[0] <= NULIDAD
	d = nulo.shape[0]
	coef = ((np.arange(1 << d)[:, None] >> np.arange(d)) & 1).astype(np.int64)
	return ((coef @ nulo.astype(np.int64)) & 1) ^ x0[None, :].astype(np.int64)


def pf_exacto(ds, es, ls):
	"""pfail local exacto min(r, 1 - r) y bit MLC exacto, con los priors binary64 del decodificador tomados
    exactos. Las soluciones se agrupan por (número de mecanismos de cada clase de odds, clase lógica)."""
	sols = _soluciones(ds, es, ls)
	e = np.array(es, dtype=np.int64)
	usadas, loc = np.unique(W["odds_clase"][e], return_inverse=True)
	uno = np.zeros((len(es), len(usadas)), dtype=np.int64)
	uno[np.arange(len(es)), loc.ravel()] = 1
	filas = np.column_stack([sols @ uno, (sols @ W["marca"][e]) & 1])
	u, mult = np.unique(filas, axis=0, return_counts=True)
	tam = uno.sum(axis=0).tolist()
	a = [W["odds_a"][c] for c in usadas.tolist()]
	b = [W["odds_b"][c] for c in usadas.tolist()]
	masa = [0, 0]
	for fila, mu in zip(u.tolist(), mult.tolist()):
		t = mu
		for c in range(len(a)):
			t *= a[c] ** fila[c] * b[c] ** (tam[c] - fila[c])
		masa[fila[-1]] += t
	return F(min(masa), masa[0] + masa[1]), (1 if masa[1] > masa[0] else 0)


def pf_directo(ds, es, ls):
	"""El mismo pfail exacto, solución por solución (contraste independiente del agrupamiento)."""
	sols = _soluciones(ds, es, ls)
	odds = [W["odds_ex"][e] for e in es]
	marca = [int(W["marca"][e]) for e in es]
	masa = [F(0), F(0)]
	for x in sols.tolist():
		t, c = F(1), 0
		for j, xj in enumerate(x):
			if xj:
				t *= odds[j]
				c ^= marca[j]
		masa[c] += t
	return min(masa) / (masa[0] + masa[1]), (1 if masa[1] > masa[0] else 0)


def _local_crudo(r, ls):
	"""Decisión de producción de una isla mixta. Toda isla aceptada, y toda isla cuyo intervalo demostrado
    corta pfail = 0,001, se recalcula con racionales exactos: da el nivel de R1 y comprueba la decisión."""
	ds, es = _region(r)
	out = W["decoder"].decode_shot(W["vacio"], ([idc.Island(ds, es, ls, 0)], 0))
	bit, pf, fb = int(out.obs_pred[0]), float(out.max_post_fail), int(out.mle_fallbacks)
	keep = bool(cert.RULES[RULE](len(ds), pf, fb))
	if fb:
		return bit, keep, False, 0, None, None
	e = np.array(es, dtype=np.int64)
	n = len(es)
	S = float(W["llr"][e].sum()) * (1 + 2 * n * U)
	E = float(W["e_llr"][e].sum()) * (1 + 2 * n * U)
	lo, hi = cota(pf, n, S, E)
	empate = hi >= 0.5
	pf_lo = lo if hi < 0.5 else min(lo, 1 - hi)
	pf_hi = min(hi, 0.5)
	en_banda = pf_lo <= TAU * (1 + 1e-14) and pf_hi >= TAU * (1 - 1e-14)
	if not (keep or en_banda):
		return bit, keep, empate, 1, None, None
	ex, bit_ex = pf_exacto(ds, es, ls)
	dentro = F(pf_lo) <= ex <= F(pf_hi)
	coincide = (ex <= F(1, 1000)) == keep and (ex <= F(TAU)) == keep and (not keep or bit_ex == bit)
	nv = nivel_exacto(ex) if keep else None
	nvf = nivel_flotante(pf) if keep else None
	estado = (2 if coincide else 3) if en_banda else (1 if coincide else 3)
	if en_banda or not coincide or not dentro:
		W["banda"].append({"region": str(r), "sindrome_local": str(ls), "pf_binary64": pf, "intervalo": [lo, hi],
						   "bit": bit, "acepta": keep, "bit_exacto": bit_ex,
						   "pf_exacto": [decimal(ex, False), decimal(ex, True)], "en_banda": en_banda,
						   "coincide": coincide, "dentro_de_la_cota": dentro})
	return bit, keep, empate, estado, nv, nvf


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
	if v[1]:
		est["aceptadas_con_pf_exacto"] += 1
		if v[4] != v[5]:
			est["nivel_binary64_distinto_del_exacto"] += 1
		if est["aceptadas_con_pf_exacto"] % CONTRASTE_DIRECTO == 1:
			ds, es = _region(r)
			assert pf_exacto(ds, es, ls) == pf_directo(ds, es, ls), "El pfail agrupado no coincide con el directo"
			est["pf_exacto_contrastado_solucion_por_solucion"] += 1
	return v


def _paridad_cruda(r, ls):
	"""Paridad de una región con marca en un rechazo forzado (lógica de three_fault_parity)."""
	ds, es = _region(r)
	if not (r & W["sin_marca"]) and len(es) - len(ds) <= NULIDAD:
		return ls.bit_count() & 1, False
	out = W["decoder"].decode_shot(W["vacio"], ([idc.Island(ds, es, ls, 0)], 0))
	bit = int(out.obs_pred[0])
	if out.mle_fallbacks:
		return bit, False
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
	n = len(estados)
	pred = np.zeros(n, dtype=np.uint8)
	keep = np.ones(n, dtype=np.uint8)
	empate = np.zeros(n, dtype=bool)
	nivel = np.full(n, CERO, dtype=np.int64)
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
			bit, kp, t, st, nv, _ = decision_local(ge.number(rcol[j]), ge.number(local[j]))
			pred[j] ^= bit
			keep[j] &= kp
			empate[j] |= t
			if kp:
				nivel[j] = min(nivel[j], nv)
			est[f"decisiones_mlc_estado_{st}"] += 1
	return pred, keep, empate, nivel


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


def _compactar():
	if not W["extra"]:
		return
	k = np.concatenate([x[0] for x in W["extra"]])
	c = np.concatenate([x[1] for x in W["extra"]])
	o = np.argsort(k, kind="stable")
	k, c = k[o], c[o]
	ini = np.flatnonzero(np.r_[True, k[1:] != k[:-1]])
	W["extra"] = [(k[ini], np.add.reduceat(c, ini))]
	W["extra_n"] = len(ini)
	W["extra_lim"] = max(LIM_EXTRA, 2 * len(ini))


def procesar(s, u, true, rank, valores):
	"""Clasifica un lote; acumula conteos enteros por (grupo, composición), por (nivel de R1, fallo, composición)
    y por (tamaño de R2, fallo, composición), y el contraste binary64."""
	k, NC = W["k"], W["NC"]
	native, tick, conn, regiones = ge.classify(W["lib"], s, u, True)
	z = np.bitwise_count(regiones).sum(axis=2, dtype=np.int64).max(axis=1, initial=0)
	conn64 = conn.astype(np.int64)
	cat = np.where(native < 2, native ^ true, 4).astype(np.int64)
	pred = native.astype(np.uint8).copy()
	keep = (native < 2).astype(np.uint8)
	empate = np.zeros(len(s), dtype=bool)
	nivel = np.full(len(s), CERO, dtype=np.int64)
	mixta = native == 3
	if mixta.any():
		v, inv = np.unique(s[mixta], axis=0, return_inverse=True)
		inv = inv.ravel()
		pr, kp, em, nv = mixtas(v)
		cat[mixta] = (1 - kp[inv].astype(np.int64)) * 2 + (pr[inv] ^ true[mixta])
		empate[mixta] = em[inv] & (kp[inv] == 0)
		pred[mixta], keep[mixta] = pr[inv], kp[inv]
		nivel[mixta] = nv[inv]
	g = cat + 5 * conn64
	t = empate & ((cat == 2) | (cat == 3))
	g[t] = 10 + (cat[t] - 2) + 2 * conn64[t]
	forzada = native == 2
	if k <= 3 and forzada.any():
		v, inv = np.unique(s[forzada], axis=0, return_inverse=True)
		inv = inv.ravel()
		pr, em = forzadas(v)
		par = (pr[inv] ^ true[forzada]).astype(np.int64)
		g[forzada] = 14 + par + 2 * conn64[forzada] + 4 * em[inv].astype(np.int64)
		pred[forzada] = pr[inv]
	np.add.at(W["densa"], g * NC + rank, 1)
	acept = cat < 2
	if acept.any():
		f, r = cat[acept], rank[acept]
		claves = np.concatenate([(nivel[acept] * 2 + f) * NC + r, (2 * NB + z[acept] * 2 + f) * NC + r])
		kk, cc = np.unique(claves, return_counts=True)
		W["extra"].append((kk, cc.astype(np.int64)))
		W["extra_n"] += len(kk)
		if W["extra_n"] > W["extra_lim"]:
			_compactar()
	W["cuenta"] += np.bincount(g, minlength=W["G"])
	W["flags"] += np.bincount(native, minlength=4)
	W["ticks"] += np.bincount(tick, minlength=W["largo_ticks"])
	for p in RATES:
		sumas = np.bincount(g, weights=valores[p], minlength=W["G"])
		acc = W["acc"][p]
		for j in np.flatnonzero(sumas):
			num, den = float(sumas[j]).as_integer_ratio()
			acc[j] += num << (ESCALA - (den.bit_length() - 1))
	return native, tick, conn, cat, pred, keep, nivel, z


def contrastar(s, u, native, tick, conn, pred, keep, nivel, z, filas):
	"""Crecimiento, ticks, conexión, decisión, tamaño y nivel frente al decodificador completo de producción."""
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
		assert esperado == sorted(x for x in (ge.number(r) for r in regiones[jj]) if x) and ticks == tick[j]
		fisico = ge.number(uu[jj])
		soporte = {d for d in range(nd) if fisico >> d & 1}
		soporte.update(d for isl in islas for d in isl.dets)
		assert bool(conn[j]) == cert._connected_in_k1(soporte, W["adj"])
		bit, size, pf, fb = W["decode"](v, "mlc")
		acepta = bool(cert.RULES[RULE](size, pf, fb))
		assert int(size) == int(z[j]), "El tamaño de R2 no coincide con max_island_dets del decodificador"
		if native[j] < 2:
			assert acepta and int(bit) == int(native[j])
		elif native[j] == 3:
			assert (int(bit), acepta) == (int(pred[j]), bool(keep[j]))
		else:
			assert not acepta
			if W["k"] <= 3:
				assert fb and int(bit) == int(pred[j])
		if acepta:
			pf = float(pf)
			nv = int(nivel[j])
			assert (nv == CERO) == (pf == 0.0), "Score nulo exacto y pfail binary64 nulo no coinciden"
			if nv != CERO:
				techo = float(F(TAU)) if nv == 0 else UMBRALES_F[nv]
				suelo = 0.0 if nv == NB - 2 else UMBRALES_F[nv + 1]
				assert suelo * (1 - 1e-9) - 1e-15 <= pf <= techo * (1 + 1e-9) + 1e-15, "Nivel de R1 incoherente con el pfail del decodificador"
		W["est"]["contrastes_decodificador_completo"] += 1


def _resultado(t0, historias, ejemplos, extra=None):
	densa = W["densa"]
	nz = np.flatnonzero(densa)
	valores = densa[nz].copy()
	densa[nz] = 0
	_compactar()
	ek, ev = W["extra"][0] if W["extra"] else (np.zeros(0, np.int64), np.zeros(0, np.int64))
	W["extra"], W["extra_n"], W["extra_lim"] = [], 0, LIM_EXTRA
	return {"nz": nz.astype(np.int64), "valores": valores, "extra_k": ek, "extra_v": ev, "cuenta": W["cuenta"].tolist(),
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
			native, tick, conn, cat, pred, keep, nivel, z = procesar(s, u, true, rank, valores)
			historias += len(s)
			filas = [rng.randrange(len(s)) for _ in range(al_azar.get(ai, 0))]
			for nombre, mascara in (("fallo_aceptado", cat == 1), ("mixta", native == 3), ("forzada", native == 2),
									("aceptada_con_score", (cat < 2) & (nivel < CERO))):
				if especiales[nombre] < 4 and mascara.any():
					filas.append(int(np.flatnonzero(mascara)[0]))
					especiales[nombre] += 1
			if filas:
				contrastar(s, u, native, tick, conn, pred, keep, nivel, z, np.array(sorted(set(filas))))
			if len(ejemplos) < 3 and (cat == 1).any():
				j = int(np.flatnonzero(cat == 1)[0])
				mech = ([] if a is None else [int(a)]) + ([] if k == 3 else [int(b)]) + [int(x) for x in filas_t[j]]
				ejemplos.append({"mecanismos": mech, "sindrome": str(ge.number(s[j])), "verdadero": int(true[j]),
								 "prediccion": int(pred[j]), "nivel_R1": int(nivel[j]), "tamano_R2": int(z[j])})
	assert historias == sum(trabajo)
	return _resultado(t0, historias, ejemplos, {"k": k, "bloque": bid})


# ------------------------------------------------------------------------------------- etapas

def nuevo_estado(k, C):
	G, NC = grupos(k), math.comb(C + k - 1, k)
	return {"conteos": np.zeros(G * NC, dtype=np.uint64), "extra": {}, "NC": NC, "hechos": set(),
			"meta": {"cuenta": [0] * G, "flags": [0] * 4, "ticks": None, "acc": {str(p): [0] * G for p in RATES},
					 "est": {}, "banda": [], "ejemplos": [], "historias": 0, "cpu": 0.0, "pico_mib": 0.0,
					 "segundos_pared": 0.0, "procesos": []}}


def fusionar(estado, r):
	estado["conteos"][r["nz"]] += r["valores"]
	if len(r["extra_k"]):
		NC = estado["NC"]
		cat, rk = np.divmod(r["extra_k"], NC)
		for c in np.unique(cat).tolist():
			sel = cat == c
			fila = estado["extra"].get(c)
			if fila is None:
				fila = estado["extra"][c] = np.zeros(NC, dtype=np.uint32)
			fila[rk[sel]] += r["extra_v"][sel].astype(np.uint32)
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
	ids = sorted(estado["extra"])
	filas = np.stack([estado["extra"][c] for c in ids]) if ids else np.zeros((0, estado["NC"]), dtype=np.uint32)
	tmp = ruta.with_name(ruta.stem + ".tmp.npz")
	np.savez(tmp, conteos=estado["conteos"], hechos=np.array(sorted(estado["hechos"]), dtype=np.int64),
			 extra_ids=np.array(ids, dtype=np.int64), extra=filas,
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
		extra = {int(c): z["extra"][i].copy() for i, c in enumerate(z["extra_ids"].tolist())}
		return {"conteos": z["conteos"].copy(), "extra": extra, "NC": math.comb(C + k - 1, k),
				"hechos": set(z["hechos"].tolist()), "meta": meta}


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
		native, tick, conn, cat, pred, keep, nivel, z = procesar(s, u, true, rank, valores)
		contrastar(s, u, native, tick, conn, pred, keep, nivel, z, np.arange(len(s)))
	r = _resultado(t0, len(combos), [])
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


def horner_nz(fila, comps, A):
	"""horner restringido a las composiciones con conteo no nulo (fila en orden lexicográfico)."""
	nz = np.flatnonzero(fila)
	if len(nz) == 0:
		return 0
	return horner([int(x) for x in fila[nz]], comps[nz], A)


def masas_capa(k, estado, exacta, C, tam, completo):
	"""Enteros exactos N con masa = base · N / den^k para cada clase de cota, cada fila de R1 y R2 y cada grupo
    publicado, con las comprobaciones de identidad."""
	t0 = time.time()
	G, NC = grupos(k), math.comb(C + k - 1, k)
	comps, rangos = composiciones(k, C)
	tot = totales_composicion(comps, tam)
	assert max(tot) < 2 ** 32, "Un conteo por composición podría desbordar uint32"
	tabla = estado["conteos"].reshape(G, NC)
	extra = estado["extra"]
	out = {"composiciones": NC, "max_historias_por_composicion": max(tot)}
	if completo:
		por_comp = tabla.sum(axis=0)[rangos]
		assert np.array_equal(por_comp, np.array(tot, dtype=np.uint64)), "Conteos por composición distintos de prod C(n_c, k_c)"
		out["conteos_por_composicion"] = "cada composición suma exactamente prod_c C(n_c, k_c)"
	# Identidad de conteo: R1 y R2 reparten exactamente las aceptadas de cada composición, con y sin fallo.
	for f in (0, 1):
		objetivo = tabla[f] + tabla[f + 5]
		r1 = np.zeros(NC, dtype=np.uint64)
		r2 = np.zeros(NC, dtype=np.uint64)
		for c, fila in extra.items():
			if c % 2 == f:
				(r1 if c < 2 * NB else r2)[:] += fila
		assert np.array_equal(r1, objetivo) and np.array_equal(r2, objetivo), "R1 o R2 no reparten las aceptadas"
	out["reparto_R1_R2"] = "por composición, los niveles de R1 y los tamaños de R2 suman exactamente las aceptadas (con y sin fallo)"
	masas, enteros = {p: {} for p in RATES}, {p: {} for p in RATES}
	for p in RATES:
		e = exacta[p]
		escala = e["base"] / F(e["den"]) ** k
		assert escala * horner(tot, comps, e["A"]) == e["law"][k], "Las clases no reproducen la ley exacta"
		for nombre, gs in CLASES_COTA.items():
			gs = [g for g in gs if g < G]
			N = horner_nz(tabla[gs].sum(axis=0)[rangos], comps, e["A"])
			enteros[p][nombre] = N
			masas[p][nombre] = escala * N
		for c, fila in extra.items():
			enteros[p][("x", c)] = horner_nz(fila[rangos], comps, e["A"])
		for f, nombre in ((0, "aceptado_correcto"), (1, "aceptado_fallido")):
			s1 = sum(N for kk, N in enteros[p].items() if isinstance(kk, tuple) and kk[1] < 2 * NB and kk[1] % 2 == f)
			s2 = sum(N for kk, N in enteros[p].items() if isinstance(kk, tuple) and kk[1] >= 2 * NB and kk[1] % 2 == f)
			assert s1 == s2 == enteros[p][nombre], "Las masas de R1 o R2 no suman las aceptadas"
		if k <= 4:
			pub = {}
			for j in range(10):
				gs = [g for g in range(G) if publicado_de(g, k) == j]
				fila = tabla[gs].sum(axis=0)[rangos] if gs else np.zeros(NC, dtype=np.uint64)
				pub[j] = escala * horner_nz(fila, comps, e["A"])
			masas[p]["_publicados"] = pub
		if completo:
			assert sum(v for n, v in masas[p].items() if not n.startswith("_")) == e["law"][k], "Las clases no suman la capa"
	out["segundos_masas"] = time.time() - t0
	return masas, enteros, out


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


def regresion(k, estado, masas, publicado):
	sh = publicado["four_fault_reference"]["shells"][k - 1]
	assert sh["weight"] == k
	G = grupos(k)
	cuenta = [0] * 10
	for g in range(G):
		cuenta[publicado_de(g, k)] += estado["meta"]["cuenta"][g]
	assert cuenta == sh["counts"], f"Peso {k}: conteos distintos de los publicados"
	assert estado["meta"]["flags"] == sh["flags"], f"Peso {k}: banderas distintas"
	assert estado["meta"]["ticks"] == sh["ticks"], f"Peso {k}: ticks distintos"
	unidades = publicado["four_fault_reference"]["units_bits"]
	for p in RATES:
		fila = sh["rates"][str(p)]
		for j in range(10):
			v = masas[p]["_publicados"][j] * (1 << unidades)
			assert int(fila["lower_units"][j]) <= v <= int(fila["upper_units"][j]), f"Peso {k}: masa {j} fuera del intervalo publicado"
	return {"conteos_identicos": True, "banderas_identicas": True, "ticks_identicos": True,
			"masas_exactas_dentro_del_intervalo_publicado": True,
			"nota": "d = 5 no publica paridades de los rechazos forzados de peso 3; no hay nada que comparar ahí"}


# ------------------------------------------------------------------------------------- salidas

def rutas_de(base):
	base = Path(base)
	return {"conteos": base.with_name(base.name + "_conteos.npz"),
			"aceptacion": base.with_name(base.name + "_aceptacion.json"),
			"fallo": base.with_name(base.name + "_fallo.json"),
			"calibracion": base.with_name(base.name + "_calibracion.json"),
			"final": base.with_name(base.name + ".json")}


def escribir_json(ruta, doc):
	with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=ruta.parent, delete=False, suffix=".tmp") as f:
		json.dump(doc, f, indent=2, ensure_ascii=False)
		f.write("\n")
	if ruta.exists():
		os.remove(f.name)
		raise SystemExit(f"{ruta} apareció durante la corrida; no se sobrescribe")
	os.replace(f.name, ruta)


def enumerar(args):
	rutas = rutas_de(args.salida)
	for n in ("conteos", "aceptacion", "fallo"):
		if rutas[n].exists():
			raise SystemExit(f"{rutas[n]} ya existe; este script no sobrescribe resultados")
	args.puntos.mkdir(parents=True, exist_ok=True)
	t_ini = time.time()
	print(alta_calidad(), flush=True)
	publicado = json.loads(PUBLICADO.read_text(encoding="utf-8"))
	st = publicado["setup"]
	assert st["distance"] == DISTANCIA and st["rounds"] == 3 and st["growth"] == "degree, extra_ticks=0"
	assert st["decoder"] == "MLC pfail <= 1e-3, no fallback" and tuple(st["operating_rates"]) == RATES
	assert RULE == "MLC pfail <= 1e-3"
	huellas = {"script": sha(__file__), "publicado": sha(PUBLICADO),
			   **{n: sha(ROOT / n) for n in ("g4_espacial.py", "island_decoder.py", "certified_postsel_demo.py",
											  "g4_crecimiento_grafo.cpp", "codes.py", "g4_surface_temporal.py")}}
	costes = {}
	t = time.time()
	model, exacta, cls, C, soportes, marcas = ley()
	tam = np.bincount(cls, minlength=C)
	circ = ley_circuito(model)
	costes["ley"] = time.time() - t
	nd = model.num_detectors
	print(f"ley: {model.num_mechanisms} mecanismos, {nd} detectores, {C} clases, {len(marcas)} con marca, {costes['ley']:.1f}s", flush=True)
	auto, e_llr = autocomprobaciones(model, cls, C)
	print(f"autocomprobaciones: {auto['segundos']:.1f}s, LLR {auto['llr']['error_max_en_ulp']:.2f} ulp, "
		  f"exp {auto['exp']['error_max_en_ulp']:.2f} ulp", flush=True)
	m = model.num_mechanisms
	T = np.fromiter(itertools.combinations(range(m), 3), dtype=np.dtype((np.int16, (3,))), count=math.comb(m, 3))
	of = {p: np.array([float(x) for x in exacta[p]["odds"]]) for p in RATES}
	capas, masas, enteros, resumen, regr = {}, {}, {}, {}, {}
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
				masas[k], enteros[k], info = masas_capa(k, capas[k], exacta, C, tam, completo)
				info["contraste_binary64"] = contraste_flotante(capas[k], masas[k], exacta, k) if completo else "capa incompleta (prueba)"
				if k <= 4 and completo:
					regr[k] = regresion(k, capas[k], masas[k], publicado)
					print(f"peso {k}: regresión frente al estudio publicado de d = 5 superada", flush=True)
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
	banda = [x for k in capas for x in capas[k]["meta"]["banda"]]
	unicos = {(x["region"], x["sindrome_local"]): x for x in banda}
	est_total = Counter()
	for k in capas:
		est_total.update(capas[k]["meta"]["est"])
	anomalias = {"aceptadas_que_no_coinciden_con_la_exacta": sum(1 for x in unicos.values() if not x["coincide"]),
				 "pfail_exacto_fuera_de_la_cota_demostrada": sum(1 for x in unicos.values() if not x["dentro_de_la_cota"])}
	# Conteos de R1 y R2 por capa, con y sin fallo.
	def fila_conteo(k, c):
		return int(capas[k]["extra"][c].sum(dtype=np.uint64)) if c in capas[k]["extra"] else 0
	np.savez_compressed(rutas["conteos"], clases=cls, niveles_R1=NB, detectores=nd,
						**{f"peso_{k}": capas[k]["conteos"] for k in capas},
						**{f"peso_{k}_extra_ids": np.array(sorted(capas[k]["extra"]), dtype=np.int64) for k in capas},
						**{f"peso_{k}_extra": (np.stack([capas[k]["extra"][c] for c in sorted(capas[k]["extra"])])
											   if capas[k]["extra"] else np.zeros((0, 1), np.uint32)) for k in capas})
	id_corrida = sha(rutas["conteos"])
	leyes = {str(p): {"base": fr(exacta[p]["base"]), "den": str(exacta[p]["den"]), "cola6": fr(exacta[p]["cola6"]),
					  "R_min": fr(circ[p]["R_min"]), "R_max": fr(circ[p]["R_max"]),
					  "leyes_de_peso": [intervalo(x, x) for x in exacta[p]["law"]],
					  "cola_peso_6_o_mas": intervalo(exacta[p]["cola6"], exacta[p]["cola6"])} for p in RATES}
	capas_acep, capas_fallo = {}, {}
	for k in capas:
		cu = capas[k]["meta"]["cuenta"]
		Gk = grupos(k)
		def suma_grupos(nombres):
			return sum(cu[g] for n in nombres for g in CLASES_COTA[n] if g < Gk)
		capas_acep[str(k)] = {
			"historias": capas[k]["meta"]["historias"], "completa": capas[k]["completo"],
			"conteos": {**{n: suma_grupos(v) for n, v in ACEPTACION.items()},
						"R1": [fila_conteo(k, 2 * j) + fila_conteo(k, 2 * j + 1) for j in range(NB)],
						"R2": [fila_conteo(k, 2 * NB + 2 * z) + fila_conteo(k, 2 * NB + 2 * z + 1) for z in range(nd + 1)]},
			"banderas": capas[k]["meta"]["flags"], "ticks": capas[k]["meta"]["ticks"], "plan": capas[k]["plan"],
			"estadisticas": capas[k]["meta"]["est"], "segundos_pared": capas[k]["meta"]["segundos_pared"],
			"cpu_segundos": capas[k]["meta"]["cpu"], "pico_mib_proceso": capas[k]["meta"]["pico_mib"],
			"procesos": len(capas[k]["meta"]["procesos"]), **resumen[k],
			"masas_enteras": {str(p): {**{n: str(sum(enteros[k][p][x] for x in v)) for n, v in ACEPTACION.items()},
									   "R1": [str(enteros[k][p].get(("x", 2 * j), 0) + enteros[k][p].get(("x", 2 * j + 1), 0)) for j in range(NB)],
									   "R2": [str(enteros[k][p].get(("x", 2 * NB + 2 * z), 0) + enteros[k][p].get(("x", 2 * NB + 2 * z + 1), 0)) for z in range(nd + 1)]}
							  for p in RATES}}
		capas_fallo[str(k)] = {
			"conteos_por_grupo": cu,
			"R1_fallidas": [fila_conteo(k, 2 * j + 1) for j in range(NB)],
			"R2_fallidas": [fila_conteo(k, 2 * NB + 2 * z + 1) for z in range(nd + 1)],
			"masas_enteras": {str(p): {**{n: str(enteros[k][p][n]) for n in CLASES_COTA},
									   "R1_fallidas": [str(enteros[k][p].get(("x", 2 * j + 1), 0)) for j in range(NB)],
									   "R2_fallidas": [str(enteros[k][p].get(("x", 2 * NB + 2 * z + 1), 0)) for z in range(nd + 1)]}
							  for p in RATES},
			"ejemplos_fallo_aceptado": capas[k]["meta"]["ejemplos"][:12]}
	comun = {"id_corrida": id_corrida, "masa": "masa de peso k = base · N / den^k, con N el entero publicado y base, den los de la tasa",
			 "rejilla_R1": [str(t) for t in UMBRALES], "niveles_R1": NB, "nivel_cero": CERO, "detectores": nd}
	fallo = {**comun, "capas": capas_fallo}
	escribir_json(rutas["fallo"], fallo)          # se escribe sin imprimir nada de su contenido
	aceptacion = {
		**comun,
		"configuracion": {"distancia": DISTANCIA, "rondas": 3, "tasas": list(RATES), "prueba": args.prueba,
						  "trabajadores": args.trabajadores, "politica": {k: st[k] for k in ("growth", "decoder", "calibration")},
						  "reglas": {"R0": "descarte al azar", "R1": "rechazo por nivel de score exacto, del más alto al nivel cero",
									 "R2": "rechazo por tamaño de la mayor región, del mayor a 0"},
						  "metodo": "Conteo entero de historias por (grupo, composición) y, las aceptadas, por (nivel de R1, fallo, "
									"composición) y (tamaño de R2, fallo, composición); masas con enteros exactos"},
		"huellas_sha256": huellas,
		"ley": {"mecanismos": m, "soportes": {str(a): b for a, b in soportes.items()}, "con_marca_logica": len(marcas),
				"clases": [{"mecanismos": int(tam[c]), "odds": {str(p): fr(exacta[p]["clase"][c]) for p in RATES}} for c in range(C)],
				"por_tasa": leyes,
				"frente_a_ley_del_circuito": {str(p): {kk: (fr(vv) if isinstance(vv, F) else vv) for kk, vv in v.items()}
											  for p, v in circ.items()}},
		"autocomprobaciones": auto,
		"capas": capas_acep,
		"regresion_pesos_1_a_4": {str(k): v for k, v in regr.items()},
		"umbral_y_posterior_exacto": {
			"evaluaciones_mlc_locales": est_total.get("evaluaciones_mlc", 0),
			"islas_aceptadas_con_pfail_exacto": est_total.get("aceptadas_con_pf_exacto", 0),
			"evaluaciones_con_nivel_binary64_distinto_del_exacto": est_total.get("nivel_binary64_distinto_del_exacto", 0),
			"pfail_agrupado_contrastado_con_el_directo": est_total.get("pf_exacto_contrastado_solucion_por_solucion", 0),
			"decisiones_mlc_por_estado": {k: v for k, v in est_total.items() if k.startswith("decisiones_mlc_estado_")},
			"recomprobaciones_de_cache": est_total.get("recomprobaciones_cache", 0) + est_total.get("recomprobaciones_cache_paridad", 0),
			"contrastes_decodificador_completo": est_total.get("contrastes_decodificador_completo", 0),
			"casos_en_banda": sum(1 for x in unicos.values() if x["en_banda"]), **anomalias,
			"detalle": list(unicos.values())[:200],
			"estados": "0 fallback (estructural), 1 decidido por la cota demostrada (y, si se acepta, comprobado exacto), "
					   "2 en banda y recalculado exacto: coincide, 3 no coincide con la exacta"},
		"coste": {"segundos_pared_total": time.time() - t_ini, "por_etapa": costes,
				  "cpu_segundos_por_capa": {str(k): capas[k]["meta"]["cpu"] for k in capas}},
		"entorno": {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
					"stim": stim.__version__, "platform": platform.platform(), "procesador": platform.processor()},
	}
	escribir_json(rutas["aceptacion"], aceptacion)
	print(f"anomalías: {anomalias}", flush=True)
	print("Escritos", rutas["conteos"].name, rutas["aceptacion"].name, rutas["fallo"].name, flush=True)


# --------------------------------------------------------------------------- curvas y bandas

def masa_k(base, den, k, N):
	return base * int(N) / F(den) ** k


def leer_capas(doc, p, clave, idx=None):
	"""sum_k base · N_k / den^k de una clase (o de un índice de una lista) en un documento de masas."""
	L = doc_ley(p)
	tot = F(0)
	for k in range(1, 6):
		v = doc["capas"][str(k)]["masas_enteras"][str(p)][clave]
		tot += masa_k(L["base"], L["den"], k, v if idx is None else v[idx])
	return tot


LEY = {}


def doc_ley(p):
	return LEY[str(p)]


def curva(K0, niveles):
	"""Vértices de aceptación de una regla: se rechazan los niveles en el orden dado; termina en 0."""
	V = [K0]
	for a in niveles:
		V.append(V[-1] - a)
	assert V[-1] == 0
	return V


def F_de_K(VK, VF, K):
	"""Masa fallida enumerada en la curva lineal a trozos, para una aceptación enumerada 0 <= K <= K0."""
	if K <= 0:
		return F(0)
	for (K1, F1), (K2, F2) in zip(zip(VK, VF), zip(VK[1:], VF[1:])):
		if K2 <= K <= K1 and K1 > K2:
			return F2 + (F1 - F2) * (K - K2) / (K1 - K2)
	raise ValueError("K fuera de la curva")


def parametro(VK, K):
	"""(nivel en el orden de rechazo, θ = probabilidad de aceptar ese nivel) para una aceptación K."""
	if K <= 0:
		return {"nivel": len(VK) - 2, "theta": "0"}
	for i, (K1, K2) in enumerate(zip(VK, VK[1:])):
		if K2 < K <= K1:
			return {"nivel": i, "theta": fr((K - K2) / (K1 - K2))}
	return {"nivel": 0, "theta": "1"}


def K_inferior(a, T, Rx):
	return max(F(0), (a - Rx * T) / Rx)


def banda_riesgo(VK, VF, a, T, Rn, Rx):
	"""Riesgo de d = 5 con la regla cuando su aceptación verdadera es a. Sea K* la aceptación enumerada en el
    parámetro verdadero: (a - R_max T)/R_max <= K* <= min(K0, a/R_min). A lo largo de la regla F crece y F - K
    decrece, y la cola aporta a lo sumo R_max T. Por eso
      riesgo >= R_min F(K_inf)/a,
      riesgo <= (a + R_max F(K_inf) - R_min K_inf)/a   y   riesgo <= R_max (F(K_sup) + T)/a.
    Devuelve (inferior, superior1, superior2); en la ley del DEM la primera superior es la menor."""
	K = K_inferior(a, T, Rx)
	Fk = F_de_K(VK, VF, K)
	Fs = F_de_K(VK, VF, min(VK[0], a / Rn))
	return Rn * Fk / a, min(F(1), (a + Rx * Fk - Rn * K) / a), min(F(1), Rx * (Fs + T) / a)


def candidatos(VK, a_lo, a_hi, T, Rn, Rx):
	"""Aceptaciones donde las cotas pueden alcanzar su extremo: bordes del intervalo y vértices (cada cota es
    monótona entre ellos)."""
	c = {a_lo, a_hi}
	c.update(Rx * (K + T) for K in VK if a_lo < Rx * (K + T) < a_hi)
	c.update(Rn * K for K in VK if a_lo < Rn * K < a_hi)
	if a_lo < Rx * T < a_hi:
		c.add(Rx * T)
	return sorted(c)


def relacion(d7, d5):
	(xl, xh), (yl, yh) = d7, d5
	return "d7_menor" if xh < yl else "d7_mayor" if xl > yh else "sin_resolver"


def reparto(VK, K_lo, K_hi, K0):
	"""Rechazo propio de la regla en el rango de K: niveles enteros (estricto) y parte sorteada."""
	def techo(K):
		return min((v for v in VK if v >= K), default=K0)
	estricto = [K0 - techo(K_hi), K0 - techo(K_lo)]
	dentro = [v for v in VK if K_lo <= v <= K_hi]
	sorteo_min = F(0) if dentro else techo(K_hi) - K_hi
	sorteo_max = F(0)
	for K1, K2 in zip(VK, VK[1:]):
		if K1 > K2 and K2 < K_hi and K1 > K_lo:
			sorteo_max = max(sorteo_max, K1 - max(K_lo, K2))
	return {"estricto": intervalo(*estricto), "sorteo": intervalo(sorteo_min, sorteo_max)}


def d7_intervalos(d7, p):
	c = d7["cotas"][str(p)]
	g = lambda ley, n: tuple(F(x) for x in c[ley][n])
	return {"ley_dem": {"P_accept": g("deterministas_ley_dem", "P_accept"), "risk": g("deterministas_ley_dem", "risk")},
			"ley_circuito": {"P_accept": g("deterministas_ley_circuito", "P_accept"), "risk": g("deterministas_ley_circuito", "risk")},
			"ley_circuito_con_mc": {"P_accept": g("con_mc_99_ley_circuito", "P_accept"), "risk": g("con_mc_99_ley_circuito", "risk")}}


def d7_rechazo(d7, p):
	"""Rechazo de d = 7 por complejidad (forzado) y por incertidumbre lógica (posterior), por peso, desde sus masas
    exactas publicadas en unidades de 2^-256."""
	u = d7["capas"]["1"]["unidades_masa_bits"]
	out = {}
	for nombre, clases in (("forzado", ACEPTACION["rechazo_forzado"]), ("posterior", ACEPTACION["rechazo_posterior"])):
		por_peso = []
		for k in range(1, 6):
			ms = d7["capas"][str(k)]["masas_exactas"][str(p)]
			lo = sum(F(int(ms[n][0]), 1 << u) for n in clases if n in ms)
			hi = sum(F(int(ms[n][1]), 1 << u) for n in clases if n in ms)
			por_peso.append((lo, hi))
		out[nombre] = por_peso
	cola = tuple(F(x) for x in d7["cotas"][str(p)]["cola_peso_6_o_mas"])
	return out, cola


def cargar_ley(acep):
	LEY.clear()
	for p, L in acep["ley"]["por_tasa"].items():
		LEY[p] = {"base": F(L["base"]), "den": int(L["den"]), "cola6": F(L["cola6"]), "R_min": F(L["R_min"]), "R_max": F(L["R_max"])}


def calibrar(args):
	rutas = rutas_de(args.salida)
	if rutas["calibracion"].exists():
		raise SystemExit(f"{rutas['calibracion']} ya existe; no se sobrescribe")
	acep_bytes = rutas["aceptacion"].read_bytes()
	acep = json.loads(acep_bytes)
	d7 = json.loads(D7.read_text(encoding="utf-8"))
	assert not d7["configuracion"]["prueba"] and d7["configuracion"]["distancia"] == 7
	cargar_ley(acep)
	nd, nb, cero = acep["detectores"], acep["niveles_R1"], acep["nivel_cero"]
	assert nb == NB and cero == CERO and acep["rejilla_R1"] == [str(t) for t in UMBRALES]
	completo = all(acep["capas"][str(k)]["completa"] for k in range(1, 6))
	tasas = {}
	for p in RATES:
		L = doc_ley(p)
		base, T, Rn, Rx = L["base"], L["cola6"], L["R_min"], L["R_max"]
		A1 = [leer_capas(acep, p, "R1", j) for j in range(NB)]
		A1[CERO] += base
		A2 = [leer_capas(acep, p, "R2", z) for z in range(nd + 1)]
		A2[0] += base
		K0 = base + leer_capas(acep, p, "aceptadas")
		Fz, Pz = leer_capas(acep, p, "rechazo_forzado"), leer_capas(acep, p, "rechazo_posterior")
		assert sum(A1) == K0 == sum(A2), "R1 o R2 no suman la aceptación enumerada"
		if completo:
			assert K0 + Fz + Pz + T == 1, "Aceptación, rechazos y cola no suman 1"
		reglas = {"R0": curva(K0, [K0]), "R1": curva(K0, A1), "R2": curva(K0, A2[::-1])}
		d7i = d7_intervalos(d7, p)
		por_ley = {}
		for ley_n, Rn_l, Rx_l in (("ley_dem", F(1), F(1)), ("ley_circuito", Rn, Rx)):
			a_lo, a_hi = d7i[ley_n]["P_accept"]
			alcanzable = Rn_l * K0 >= a_hi
			K_banda = [K_inferior(a_lo, T, Rx_l), K_inferior(a_hi, T, Rx_l)]
			K_compat = [K_banda[0], min(K0, a_hi / Rn_l)]
			info = {"aceptacion_d7": intervalo(a_lo, a_hi), "d5_alcanza_la_aceptacion_de_d7": alcanzable,
					"K_rango_banda": [fr(x) for x in K_banda], "K_rango_compatible": [fr(x) for x in K_compat],
					"K_rango_compatible_decimal": intervalo(*K_compat), "reglas": {}}
			for rn, VK in reglas.items():
				cand = candidatos(VK, a_lo, a_hi, T, Rn_l, Rx_l)
				r = {"candidatos_a": [fr(x) for x in cand],
					 "parametro_en_los_extremos_compatibles": [parametro(VK, K_compat[0]), parametro(VK, K_compat[1])],
					 "rechazo_propio_en_el_rango_compatible": reparto(VK, K_compat[0], K_compat[1], K0)}
				if rn == "R1":
					r["rango_compatible_dentro_del_nivel_cero"] = K_compat[1] <= A1[CERO]
				if rn == "R2":
					pz = [parametro(VK, x)["nivel"] for x in K_compat]
					r["tamanos_umbral_en_el_rango_compatible"] = sorted({nd - i for i in range(min(pz), max(pz) + 1)})
				info["reglas"][rn] = r
			por_ley[ley_n] = info
		a_lo, a_hi = d7i["ley_dem"]["P_accept"]
		fuerza = {"forzado": [Fz, Fz + T], "posterior": [Pz, Pz + T]}
		d7r, cola7 = d7_rechazo(d7, p)
		por_peso5 = {n: [intervalo(leer_k(acep, p, n, k), leer_k(acep, p, n, k)) for k in range(1, 6)]
					 for n in ("rechazo_forzado", "rechazo_posterior")}
		tasas[str(p)] = {
			"K0_aceptacion_enumerada": fr(K0), "K0_decimal": intervalo(K0, K0), "cola": fr(T), "R_min": fr(Rn), "R_max": fr(Rx),
			"vertices": {rn: [fr(x) for x in VK] for rn, VK in reglas.items()},
			"aceptacion_por_nivel_R1": [intervalo(x, x) for x in A1],
			"aceptacion_por_tamano_R2": [intervalo(x, x) for x in A2],
			"separacion_de_aceptacion": {"d5_menos_d7_minima": intervalo(K0 - a_hi, K0 - a_hi),
										 "d5_menos_d7_maxima": intervalo(K0 + T - a_lo, K0 + T - a_lo)},
			"umbral_insuficiente": {
				"aceptacion_d5_con_umbral_tendiendo_a_0": intervalo(A1[CERO], A1[CERO] + T),
				"alcance_maximo_del_umbral": intervalo(K0 - A1[CERO], K0 - A1[CERO] + T),
				"certificado_ley_dem": A1[CERO] > a_hi,
				"certificado_ley_circuito": Rn * A1[CERO] > d7i["ley_circuito"]["P_accept"][1],
				"lectura": "ningún umbral del posterior (ni siquiera 0) baja la aceptación de d = 5 hasta la de d = 7: la "
						   "masa aceptada con score 0 ya supera la aceptación máxima de d = 7"},
			"rechazo_base_d5": {n: intervalo(*v) for n, v in fuerza.items()},
			"rechazo_base_d5_por_peso": por_peso5,
			"rechazo_d7_por_peso": {n: [intervalo(lo, hi) for lo, hi in v] for n, v in d7r.items()},
			"rechazo_d7_total": {n: intervalo(sum(x[0] for x in v), sum(x[1] for x in v) + cola7[1]) for n, v in d7r.items()},
			"cola_d7": intervalo(*cola7),
			"por_ley": por_ley,
		}
	nucleo = {"id_corrida": acep["id_corrida"], "completo": completo, "tasas": tasas}
	huella = sha_bytes(json.dumps(nucleo, sort_keys=True, ensure_ascii=False).encode())
	doc = {"huella_aceptacion": sha_bytes(acep_bytes), "huella_d7": sha(D7), "huella_calibracion": huella,
		   "script": sha(__file__), "nota": "calibración sólo con masas del lado de la aceptación; las masas de fallo no se leyeron",
		   **nucleo}
	escribir_json(rutas["calibracion"], doc)
	print("Calibración (sólo aceptación) escrita:", rutas["calibracion"].name)
	for p in RATES:
		t = tasas[str(p)]
		u = t["umbral_insuficiente"]
		print(f"  p={p}: K0={t['K0_decimal'][0]}, separación mínima {t['separacion_de_aceptacion']['d5_menos_d7_minima'][0]}, "
			  f"alcance del umbral {u['alcance_maximo_del_umbral'][1]}, umbral insuficiente (DEM/circuito): "
			  f"{u['certificado_ley_dem']}/{u['certificado_ley_circuito']}, "
			  f"R1 en nivel cero: {t['por_ley']['ley_dem']['reglas']['R1']['rango_compatible_dentro_del_nivel_cero']}, "
			  f"R2 tamaños umbral: {t['por_ley']['ley_dem']['reglas']['R2']['tamanos_umbral_en_el_rango_compatible']}")


def leer_k(doc, p, clave, k):
	L = doc_ley(p)
	return masa_k(L["base"], L["den"], k, doc["capas"][str(k)]["masas_enteras"][str(p)][clave])


def evaluar(args):
	rutas = rutas_de(args.salida)
	if rutas["final"].exists():
		raise SystemExit(f"{rutas['final']} ya existe; no se sobrescribe")
	cal_bytes = rutas["calibracion"].read_bytes()
	cal = json.loads(cal_bytes)
	acep_bytes = rutas["aceptacion"].read_bytes()
	assert cal["huella_aceptacion"] == sha_bytes(acep_bytes), "La aceptación cambió después de calibrar"
	nucleo = {"id_corrida": cal["id_corrida"], "completo": cal["completo"], "tasas": cal["tasas"]}
	assert cal["huella_calibracion"] == sha_bytes(json.dumps(nucleo, sort_keys=True, ensure_ascii=False).encode()), \
		"La calibración fue modificada"
	assert cal["huella_d7"] == sha(D7), "El certificado de d = 7 cambió después de calibrar"
	acep = json.loads(acep_bytes)
	cargar_ley(acep)
	# Sólo ahora, con la calibración congelada y comprobada, se abren las masas de fallo.
	fallo = json.loads(rutas["fallo"].read_text(encoding="utf-8"))
	assert fallo["id_corrida"] == cal["id_corrida"] == acep["id_corrida"]
	d7 = json.loads(D7.read_text(encoding="utf-8"))
	d7pub = json.loads((ROOT / "results" / "g4_surface_d7_t3.json").read_text(encoding="utf-8"))
	pub5 = json.loads(PUBLICADO.read_text(encoding="utf-8"))
	nd = acep["detectores"]
	salida = {}
	resumen = []
	for p in RATES:
		c = cal["tasas"][str(p)]
		L = doc_ley(p)
		base, T, Rn, Rx = L["base"], L["cola6"], L["R_min"], L["R_max"]
		K0 = F(c["K0_aceptacion_enumerada"])
		F1 = [leer_capas(fallo, p, "R1_fallidas", j) for j in range(NB)]
		F2 = [leer_capas(fallo, p, "R2_fallidas", z) for z in range(nd + 1)]
		F0 = leer_capas(fallo, p, "aceptado_fallido")
		assert sum(F1) == sum(F2) == F0, "Las masas fallidas de R1 o R2 no suman las aceptadas fallidas"
		VF = {"R0": [F0, F(0)], "R1": curva(F0, F1), "R2": curva(F0, F2[::-1])}
		VKs = {rn: [F(x) for x in v] for rn, v in c["vertices"].items()}
		for rn in VKs:
			assert all(f1 - f2 <= k1 - k2 for (k1, f1), (k2, f2) in zip(zip(VKs[rn], VF[rn]), zip(VKs[rn][1:], VF[rn][1:]))), \
				"Un nivel tiene más masa fallida que aceptada"
		# Certificado de la política base de d = 5 (sin regla adicional) frente al publicado.
		b = K0 - F0
		cert_base = {"risk": [F0 / (F0 + b + T), (F0 + T) / (F0 + T + b)], "P_accept": [K0, min(F(1), K0 + T)],
					 "P_fail_and_accept": [F0, min(F(1), F0 + T)]}
		ref = d7pub["rates"][str(p)]["d5_reference"]
		ref4 = pub5["four_fault_reference"]["rates"][str(p)]["bounds"]
		contenido = {n: F(ref[n][0]) <= cert_base[n][0] and cert_base[n][1] <= F(ref[n][1]) and
					 F(ref4[n][0]) <= cert_base[n][0] and cert_base[n][1] <= F(ref4[n][1]) for n in cert_base}
		if cal["completo"]:
			assert all(contenido.values()), f"El certificado base de d = 5 no cae dentro del publicado (p={p})"
		d7i = d7_intervalos(d7, p)
		comparaciones = {}
		for ley_n, Rn_l, Rx_l, d7_ley in (("ley_dem", F(1), F(1), "ley_dem"), ("ley_circuito", Rn, Rx, "ley_circuito"),
										  ("ley_circuito_con_mc_de_d7", Rn, Rx, "ley_circuito_con_mc")):
			info_cal = c["por_ley"]["ley_dem" if ley_n == "ley_dem" else "ley_circuito"]
			a_lo, a_hi = d7i[d7_ley]["P_accept"]
			assert intervalo(a_lo, a_hi) == info_cal["aceptacion_d7"]
			r7 = d7i[d7_ley]["risk"]
			res = {"riesgo_d7": intervalo(*r7), "aceptacion_d7": intervalo(a_lo, a_hi),
				   "d5_alcanza": info_cal["d5_alcanza_la_aceptacion_de_d7"], "reglas": {}}
			for rn in ("R0", "R1", "R2"):
				VK = VKs[rn]
				cand = [F(x) for x in info_cal["reglas"][rn]["candidatos_a"]]
				assert cand == candidatos(VK, a_lo, a_hi, T, Rn_l, Rx_l), "Candidatos distintos de los calibrados"
				vals = [banda_riesgo(VK, VF[rn], a, T, Rn_l, Rx_l) for a in cand]
				lo5 = min(v[0] for v in vals)
				hi5 = min(max(v[1] for v in vals), max(v[2] for v in vals))   # max_a min(u1, u2) <= min(max u1, max u2)
				rel = relacion(r7, (lo5, hi5)) if info_cal["d5_alcanza_la_aceptacion_de_d7"] else "d5_no_alcanza"
				res["reglas"][rn] = {"riesgo_d5_en_todo_el_rango_compatible": intervalo(lo5, hi5), "relacion": rel,
									 "margen_relativo": float((lo5 - r7[1]) / r7[1]) if rel == "d7_menor" else
									 float((r7[0] - hi5) / hi5) if rel == "d7_mayor" else None}
				resumen.append((p, ley_n, rn, rel, decimal(lo5, False), decimal(hi5, True), decimal(r7[0], False), decimal(r7[1], True)))
			comparaciones[ley_n] = res
		# Curvas: vértices enumerados y banda certificada (ley del DEM) en una rejilla de aceptación fija.
		a_lo, a_hi = d7i["ley_dem"]["P_accept"]
		sep = K0 - a_hi
		eps = sorted({sep * F(f) for f in (F(1, 20), F(1, 10), F(1, 4), F(1, 2), F(3, 4), F(1), F(3, 2), F(2), F(4), F(10))} |
					 {K0 - a_lo, K0 - a_hi})
		curvas = {}
		for rn in ("R0", "R1", "R2"):
			VK, V = VKs[rn], VF[rn]
			vertices = [{"K": decimal(k1, False), "F": decimal(f1, True), "riesgo_enumerado": decimal(f1 / k1, True) if k1 else None}
						for k1, f1 in zip(VK, V) if k1 > 0]
			vistos, compact = set(), []
			for v in vertices:
				if v["K"] not in vistos:
					vistos.add(v["K"])
					compact.append(v)
			banda = []
			for e in eps:
				a = K0 - e
				if a <= T or a > K0:
					continue
				lo, hi1, hi2 = banda_riesgo(VK, V, a, T, F(1), F(1))
				hi = min(hi1, hi2)
				banda.append({"aceptacion": decimal(a, False), "rechazo_extra_sobre_K0": decimal(e, False),
							  "riesgo": intervalo(lo, hi), "caja_d7": bool(a_lo <= a <= a_hi)})
			curvas[rn] = {"vertices_enumerados": compact, "banda_ley_dem": banda}
		# Por nivel: fracción fallida de cada nivel de R1 y de cada tamaño de R2.
		niveles = {"R1": [], "R2": []}
		VK1 = VKs["R1"]
		for j in range(NB):
			a = VK1[j] - VK1[j + 1]
			niveles["R1"].append({"nivel": j, "aceptada": decimal(a, False), "fallida": decimal(F1[j], True),
								  "fraccion_fallida": decimal(F1[j] / a, True) if a else None})
		VK2 = VKs["R2"]
		for i in range(nd + 1):
			z = nd - i
			a = VK2[i] - VK2[i + 1]
			if a:
				niveles["R2"].append({"tamano": z, "aceptada": decimal(a, False), "fallida": decimal(F2[z], True),
									  "fraccion_fallida": decimal(F2[z] / a, True)})
		# Suelo físico: historias con síndrome vacío y lógico cambiado (aceptadas con score 0 y tamaño 0).
		suelo = {}
		for k in range(1, 6):
			n = fallo["capas"][str(k)]["R2_fallidas"][0]
			suelo[str(k)] = {"historias": n, "masa": intervalo(*(2 * [masa_k(base, L["den"], k, fallo["capas"][str(k)]["masas_enteras"][str(p)]["R2_fallidas"][0])]))}
		# Rechazos forzados de pesos 1 a 3 que el decodificador completo habría corregido.
		forz = {}
		for k in (1, 2, 3):
			ms = fallo["capas"][str(k)]["masas_enteras"][str(p)]
			bien = masa_k(base, L["den"], k, ms["forzado_correcto"])
			mal = masa_k(base, L["den"], k, ms["forzado_fallido"])
			emp = masa_k(base, L["den"], k, ms["forzado_empate_correcto"]) + masa_k(base, L["den"], k, ms["forzado_empate_fallido"])
			forz[str(k)] = {"correcto": intervalo(bien, bien), "fallido": intervalo(mal, mal), "empate": intervalo(emp, emp)}
		salida[str(p)] = {"certificado_base_d5": {n: intervalo(*v) for n, v in cert_base.items()},
						  "certificado_base_dentro_del_publicado": contenido,
						  "comparaciones": comparaciones, "curvas": curvas, "por_nivel": niveles,
						  "suelo_sindrome_vacio_logico_cambiado": suelo,
						  "rechazo_forzado_pesos_1_a_3_segun_decodificador_completo": forz,
						  "fallos_aceptados_por_peso": {str(k): sum(fallo["capas"][str(k)]["conteos_por_grupo"][g] for g in (1, 6)) for k in range(1, 6)}}
	doc = {"huella_calibracion": cal["huella_calibracion"], "id_corrida": cal["id_corrida"], "script": sha(__file__),
		   "completo": cal["completo"], "calibracion": cal["tasas"], "evaluacion": salida,
		   "advertencias": [
			   "Comparar a igual aceptación no aísla causalmente el efecto de la distancia: las instancias tienen tamaños "
			   "distintos (189 frente a 403 mecanismos, 48 frente a 96 detectores) y el decodificador rechaza por razones distintas.",
			   "Un rechazo forzado (nulidad > 12) no prueba incertidumbre lógica: es un límite de cómputo del decodificador.",
			   "La rejilla de R1 es fija; entre sus puntos la regla sortea el nivel entero.",
			   "d = 5 no tiene Monte Carlo publicado: su cota superior a 0,002 queda abierta por la cola de peso >= 6."]}
	escribir_json(rutas["final"], doc)
	print("Evaluación escrita:", rutas["final"].name)
	for fila in resumen:
		print("  p={} {:<26} {}: {:<13} d5 [{}, {}]  d7 [{}, {}]".format(*fila))


def main():
	if not __debug__:
		raise RuntimeError("Ejecutar sin -O: las comprobaciones son parte del resultado")
	parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
	parser.add_argument("etapa", choices=["enumerar", "calibrar", "evaluar"])
	parser.add_argument("--trabajadores", type=int, default=8)
	parser.add_argument("--prueba", action="store_true", help="pesos 1-3 completos y pocos bloques de 4 y 5")
	parser.add_argument("--bloques-prueba", type=int, default=2)
	parser.add_argument("--salida", type=Path, default=SALIDA)
	parser.add_argument("--puntos", type=Path, default=None)
	args = parser.parse_args()
	if args.puntos is None:
		args.puntos = args.salida.with_name(args.salida.name + "_puntos")
	{"enumerar": enumerar, "calibrar": calibrar, "evaluar": evaluar}[args.etapa](args)


if __name__ == "__main__":
	main()
