"""G4, seguimiento 1: un mismo catálogo con varios solvers locales.

Instancias: superficie d=5 con cinco rondas (catálogo de corte 3, recurrencia por componentes)
y HGP10 con tres rondas (cortes 2, 3 y 4, ley conjunta exacta). Los cinco solvers comparten el
catálogo, la partición en islas y la masa omitida; solo cambian las marcas lógicas y, con la
regla de G4, la aceptación de MLC.

Relay-BP se usa en una variante propia de este estudio: si la corrección local no converge o no
reproduce el síndrome de la isla, se sustituye por LSD de orden 0 sobre la misma isla. En G3 esos
bloques contaban como fallo; aquí la predicción siempre sale de una corrección válida.
"""
import argparse
import ctypes
import hashlib
import json
import math
import os
import platform
import random
import re
import tempfile
from collections import Counter
from fractions import Fraction as F
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import ldpc
import numpy as np
import psutil
import relay_bp
import scipy
import stim
from scipy.stats import beta

import certified_postsel_demo as cert
import g4_hgp_pequeno as hgp
import island_decoder as idc
from g4_d5_multirronda import audit_catalogue, catalogue, direction
from g4_espacial import library
from g4_recurrencia_espacial import component_study
from g4_surface_temporal import ROOT, RATES, RULE, design, peak_mib
from verify_surface_certificate import joint_law

SOLVERS = ("lsd", "bp_lsd", "relay", "mle", "mlc")
NOMBRES = {"lsd": "Isl-LSD", "bp_lsd": "Isl-BP+LSD", "relay": "Isl-Relay-BP con respaldo LSD",
		   "mle": "Isl-MLE", "mlc": "Isl-MLC"}
INNER = {"lsd": "inner_lsd_solve", "bp_lsd": "inner_bp_lsd_solve", "mle": "inner_mle_solve",
		 "mlc": "inner_mlc_solve"}
TAMANOS = {"tamano<=4": 4, "tamano<=6": 6}
REGLA_G4 = "G4: pfail local <= 1e-3 y sin respaldo"
# Parámetros y semilla de Isl-Relay-BP en G3 (results/g3_tanda3/source/g3_calibracion_500.py).
RELAY_SEMILLA = 941302981
RELAY_PARAMS = dict(pre_iter=80, num_sets=300, set_max_iter=60, gamma0=.125,
					gamma_dist_interval=(-.24, .66), stop_nconv=1)
MC_SEMILLA = 2026112905  # la del Monte Carlo publicado de d=5, T=5
MC_DISPAROS = 300000
SEMILLA_PARES = 20261130
FUENTE_G3 = ROOT / "results/g3_tanda3/source"


def mascara(indices):
	return sum(1 << int(i) for i in indices)


def sha(path):
	return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def alta_calidad():
	"""Desactiva el modo de eficiencia (EcoQoS) del propio proceso para medir tiempos en P-cores."""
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


def comprobar_parametros_g3():
	texto = (FUENTE_G3 / "g3_calibracion_500.py").read_text(encoding="utf-8")
	assert re.search(r"^SEED = 941302981$", texto, re.M)
	plano = " ".join(texto.split())
	llamada = ("relay_bp.RelayDecoderF64(H, error_priors=prior, pre_iter=80, num_sets=300, set_max_iter=60, "
			   "gamma0=.125, gamma_dist_interval=(-.24, .66), stop_nconv=1, seed=int(seed))")
	assert llamada in plano
	assert "repr((SEED, ds, es, syndrome, ticks))" in texto
	assert sha(ROOT / "island_decoder.py") == sha(FUENTE_G3 / "island_decoder.py")
	return {"semilla_relay": RELAY_SEMILLA, "parametros_relay": {k: list(v) if isinstance(v, tuple) else v
																 for k, v in RELAY_PARAMS.items()},
			"island_decoder_igual_a_g3": True}


class Solvers:
	"""Decisiones por síndrome de los cinco solvers sobre una partición en islas compartida."""

	def __init__(self, model, particion):
		self.model = model
		self.particion = particion
		self.columnas = [mascara(ds) for ds in model.mech_dets]
		self.caches = {nombre: {} for nombre in SOLVERS}
		self.perfil = {nombre: Counter() for nombre in SOLVERS}
		self.vacio = np.zeros(model.num_detectors, dtype=np.uint8)

	def residuo(self, isla, x):
		r = 0
		for j in np.flatnonzero(x):
			r ^= self.columnas[isla.mechs[int(j)]]
		return r

	def relay_isla(self, isla, perfil=None):
		mat, syn, probs, _ = idc._build_local_sparse(self.model, isla)
		semilla = int.from_bytes(hashlib.blake2b(
			repr((RELAY_SEMILLA, isla.dets, isla.mechs, isla.syn_mask, isla.ticks)).encode(),
			digest_size=8).digest(), "little")
		dec = relay_bp.RelayDecoderF64(mat.tocsr(), error_priors=probs, seed=semilla, **RELAY_PARAMS)
		res = dec.decode_detailed(syn)
		x = np.asarray(res.decoding, dtype=np.uint8)
		convergio = bool(res.success)
		valida = self.residuo(isla, x) == isla.syn_mask
		respaldo_invalido = False
		if not (convergio and valida):
			x = idc.inner_lsd_solve(self.model, isla)
			respaldo_invalido = self.residuo(isla, x) != isla.syn_mask
		if perfil is not None:
			perfil["no_convergidas"] += int(not convergio)
			perfil["invalidas_relay"] += int(not valida)
			perfil["convergidas_pero_invalidas"] += int(convergio and not valida)
			perfil["respaldo_lsd"] += int(not (convergio and valida))
			perfil["respaldo_lsd_invalido"] += int(respaldo_invalido)
			perfil["invalidas"] += int(respaldo_invalido)
		return x

	def prediccion(self, isla, x):
		pred = np.zeros(self.model.num_observables, dtype=np.uint8)
		for j in np.flatnonzero(x):
			pred ^= self.model.obs_matrix[:, isla.mechs[int(j)]]
		return pred

	def decidir(self, nombre, sindromes):
		"""Devuelve {s: (predicción como máscara, tamaño máximo de isla, aceptación G4 o None)}."""
		cache, perfil = self.caches[nombre], self.perfil[nombre]
		salida = {}
		inicio = perf_counter()
		if nombre == "relay":
			for s in sindromes:
				pred = np.zeros(self.model.num_observables, dtype=np.uint8)
				tam = 0
				for isla in self.particion(s):
					clave = (isla.dets, isla.mechs, isla.syn_mask, isla.ticks)
					x = cache.get(clave)
					if x is None:
						t = perf_counter()
						x = self.relay_isla(isla, perfil)
						perfil["segundos_islas_unicas"] += perf_counter() - t
						perfil["islas_unicas"] += 1
						cache[clave] = x
					else:
						perfil["repeticiones"] += 1
					pred ^= self.prediccion(isla, x)
					tam = max(tam, len(isla.dets))
				salida[s] = (mascara(np.flatnonzero(pred)), tam, None)
		else:
			original = getattr(idc, INNER[nombre])

			def envuelto(dem, isla, **kw):
				clave = (isla.dets, isla.mechs, isla.syn_mask)
				hit = cache.get(clave)
				if hit is not None:
					perfil["repeticiones"] += 1
					return hit
				t = perf_counter()
				r = original(dem, isla, **kw)
				perfil["segundos_islas_unicas"] += perf_counter() - t
				perfil["islas_unicas"] += 1
				x = r[0] if isinstance(r, tuple) else r
				perfil["invalidas"] += int(self.residuo(isla, x) != isla.syn_mask)
				if nombre in ("mle", "mlc"):
					perfil["respaldos_del_solver"] += int(bool(r[-1]))
				cache[clave] = r
				return r

			decoder = idc.IslandDecoder(self.model, inner=nombre)
			with patch.object(idc, INNER[nombre], envuelto):
				for s in sindromes:
					r = decoder.decode_shot(self.vacio, (self.particion(s), 0))
					acepta = (bool(cert.RULES[RULE](r.max_island_dets, r.max_post_fail, r.mle_fallbacks))
							  if nombre == "mlc" else None)
					salida[s] = (mascara(np.flatnonzero(r.obs_pred)), r.max_island_dets, acepta)
		perfil["segundos_total"] += perf_counter() - inicio
		perfil["sindromes"] += len(salida)
		return salida

	def fresco(self, nombre, s):
		"""Decodificación completa desde cero: crecimiento nuevo y solver sin caché."""
		bits = np.array([(s >> d) & 1 for d in range(self.model.num_detectors)], dtype=np.uint8)
		if nombre == "relay":
			islas, _ = idc.IslandGrowth(self.model).grow(bits)
			pred = np.zeros(self.model.num_observables, dtype=np.uint8)
			for isla in islas:
				pred ^= self.prediccion(isla, self.relay_isla(isla))
			return mascara(np.flatnonzero(pred)), max((len(i.dets) for i in islas), default=0), None
		r = idc.IslandDecoder(self.model, inner=nombre).decode_shot(bits)
		acepta = bool(cert.RULES[RULE](r.max_island_dets, r.max_post_fail, r.mle_fallbacks)) if nombre == "mlc" else None
		return mascara(np.flatnonzero(r.obs_pred)), r.max_island_dets, acepta


def perfil_publico(perfil):
	return {k: (round(v, 3) if isinstance(v, float) else v) for k, v in sorted(perfil.items())}


def huella_catalogo(cat):
	h = hashlib.sha256()
	for fila in cat[0]:
		h.update(repr(fila).encode())
	for soporte in cat[1]:
		h.update(repr(tuple(soporte)).encode())
	return h.hexdigest()


def huella_islas(particion, sindromes):
	h = hashlib.sha256()
	for s in sorted(sindromes):
		h.update(repr((s, [(i.dets, i.mechs, i.syn_mask, i.ticks) for i in particion(s)])).encode())
	return h.hexdigest()


def reglas_para(nombre):
	reglas = dict(TAMANOS)
	if nombre == "mlc":
		reglas[REGLA_G4] = None
	return reglas


def acepta(regla, tam, g4):
	if regla == "sin descarte":
		return True
	if regla == REGLA_G4:
		return bool(g4)
	return tam <= TAMANOS[regla]


def localidad(sv, cat, salidas, pares, semilla):
	"""Contrato de T1 sobre pares de componentes compatibles del catálogo, con decodificación desde cero."""
	inicio = perf_counter()
	entradas, soportes, vecinos = cat
	masks = [mascara(s) for s in soportes]
	halos = []
	for sitios in soportes:
		h = 0
		for d in sitios:
			h |= vecinos[d]
		halos.append(h)
	rng = random.Random(semilla)
	elegidos, intentos = [], 0
	resultado = {}
	if len(soportes) <= 5000:
		# Catálogo pequeño: se enumeran todos los pares de soportes compatibles y se muestrea entre ellos.
		por_soporte = {}
		for k, e in enumerate(entradas):
			por_soporte.setdefault(e[0], []).append(k)
		compatibles = [(i, j) for i in range(len(soportes)) for j in range(len(soportes))
					   if i != j and not masks[j] & halos[i]]
		resultado["pares_de_soportes_compatibles"] = len(compatibles)
		for _ in range(pares if compatibles else 0):
			i, j = rng.choice(compatibles)
			elegidos.append((rng.choice(por_soporte[i]), rng.choice(por_soporte[j])))
	else:
		while len(elegidos) < pares and intentos < 400 * pares:
			a, b = rng.randrange(len(entradas)), rng.randrange(len(entradas))
			intentos += 1
			if a != b and not (masks[entradas[b][0]] & halos[entradas[a][0]]):
				elegidos.append((a, b))
	resultado.update({"pares": len(elegidos), "intentos": intentos, "fallos_particion": 0, "por_solver": {}})
	crecimiento = idc.IslandGrowth(sv.model)

	def islas(s):
		bits = np.array([(s >> d) & 1 for d in range(sv.model.num_detectors)], dtype=np.uint8)
		return {(i.dets, i.mechs, i.syn_mask) for i in crecimiento.grow(bits)[0]}

	ejemplos = []
	for a, b in elegidos:
		sa, sb = entradas[a][2], entradas[b][2]
		if islas(sa ^ sb) != islas(sa) | islas(sb):
			resultado["fallos_particion"] += 1
			if len(ejemplos) < 5:
				ejemplos.append({"tipo": "particion", "componentes": [a, b]})
	for nombre in SOLVERS:
		fallos = Counter()
		for a, b in elegidos:
			sa, sb = entradas[a][2], entradas[b][2]
			union = sv.fresco(nombre, sa ^ sb)
			pa, ta, ga = sv.fresco(nombre, sa)
			pb, tb, gb = sv.fresco(nombre, sb)
			fallos["cache_distinta_de_cero"] += int((pa, ta, ga) != salidas[nombre][sa])
			fallos["cache_distinta_de_cero"] += int((pb, tb, gb) != salidas[nombre][sb])
			fallos["prediccion"] += int(union[0] != pa ^ pb)
			fallos["tamano"] += int(union[1] != max(ta, tb))
			if nombre == "mlc":
				fallos["aceptacion_g4"] += int(union[2] != (ga and gb))
			if any(fallos.values()) and len(ejemplos) < 5 and not any(e.get("solver") == nombre for e in ejemplos):
				ejemplos.append({"tipo": "decision", "solver": nombre, "componentes": [a, b]})
		resultado["por_solver"][nombre] = {"comprobaciones_fallidas": dict(fallos),
										   "cumple": not any(fallos.values())}
	resultado["ejemplos_de_fallo"] = ejemplos
	resultado["cumple_todo"] = (resultado["fallos_particion"] == 0 and
								all(v["cumple"] for v in resultado["por_solver"].values()))
	resultado["segundos"] = perf_counter() - inicio
	return resultado


def comparar(certificados, claves):
	"""Dirección certificada entre pares de solvers: menor, mayor o abierta (solapamiento)."""
	filas = []
	for i, a in enumerate(claves):
		for b in claves[i + 1:]:
			filas.append({"a": a, "b": b, "resultado": {"lower": "a menor", "higher": "a mayor",
														 "overlap": "abierta"}[direction(certificados[a], certificados[b])]})
	return filas


def clopper(eventos, n, cola):
	return [0. if eventos == 0 else float(beta.ppf(cola, eventos, n - eventos + 1)),
			1. if eventos == n else float(beta.isf(cola, eventos + 1, n - eventos))]


# ---------------------------------------------------------------- HGP10

def estudio_hgp10(pares):
	inicio = perf_counter()
	codigo = hgp.check_code()
	c0, ref = hgp.design(RATES[0])
	t = perf_counter()
	cat = cert._catalogue(ref, cert._cache_growth(ref), max_weight=max(hgp.CUTOFFS))
	t_cat = perf_counter() - t
	particion = cert._cache_growth(ref)
	sindromes = range(1 << ref.num_detectors)
	t = perf_counter()
	for s in sindromes:
		particion(s)
	t_islas = perf_counter() - t
	huella = huella_islas(particion, sindromes)
	sv = Solvers(ref, particion)
	salidas = {nombre: sv.decidir(nombre, sindromes) for nombre in SOLVERS}
	tam = [salidas["mlc"][s][1] for s in sindromes]
	assert all([salidas[n][s][1] for s in sindromes] == tam for n in SOLVERS)

	# Regresión de MLC: la auditoría independiente del crecimiento y de las decisiones publicadas.
	pred_mlc = [salidas["mlc"][s][0] for s in sindromes]
	keep_mlc = [salidas["mlc"][s][2] for s in sindromes]
	publicado = json.loads((ROOT / "results/g4_hgp10_t3.json").read_text())
	auditoria = hgp.audit_catalogue(ref, cat, pred_mlc, keep_mlc)
	assert [s for s, v in enumerate(keep_mlc) if v] == publicado["accepted_syndrome_masks"]

	capturas = []
	original = hgp.result_bounds

	def captura(unfiltered, fail, accept, omitted):
		capturas.append((unfiltered, fail, accept, omitted))
		return original(unfiltered, fail, accept, omitted)

	tasas = {}
	regresion = {"cortes_identicos": True, "exacto_identico": True}
	redondeo = {"extremos_comprobados": 0, "fallos": 0, "holgura_relativa_maxima": "0"}
	contenidos = {"comprobados": 0, "fallos": []}
	omitida_por_tasa = {}
	for p in RATES:
		circ, model = hgp.design(p)
		assert model.mech_dets == ref.mech_dets and np.array_equal(model.mech_obs, ref.mech_obs)
		t = perf_counter()
		ley = joint_law(circ, list(range(circ.num_detectors)))
		t_ley = perf_counter() - t
		fila = {"segundos_ley_exacta": t_ley, "solvers": {}}
		omitidas = set()
		aceptadas = {r: set() for r in TAMANOS}
		for nombre in SOLVERS:
			pred = [salidas[nombre][s][0] for s in sindromes]
			por_regla = {}
			for regla in ("sin descarte", *reglas_para(nombre)):
				keep = [acepta(regla, salidas[nombre][s][1], salidas[nombre][s][2]) for s in sindromes]
				exacto, _ = hgp.full_reference(circ, pred, keep, ley)
				capturas.clear()
				t = perf_counter()
				with patch.object(hgp, "result_bounds", captura):
					cortes = hgp.physical_catalogue(model, cat, pred, keep)
				t_cert = perf_counter() - t
				for (corte, item), (err, joint, acc, omit) in zip(cortes.items(), capturas):
					omitidas.add((corte, omit))
					if regla in TAMANOS:
						aceptadas[regla].add((corte, acc))
					exactos = {"P_log": (err, err + omit), "P_fail_and_accept": (joint, joint + omit),
							   "P_accept": (acc, acc + omit),
							   "risk": (joint / (acc + omit), (joint + omit) / (acc + omit))}
					for metrica, (lo, hi) in exactos.items():
						dlo, dhi = map(F, item["bounds"][metrica])
						redondeo["extremos_comprobados"] += 2
						if not (dlo <= lo and hi <= dhi):
							redondeo["fallos"] += 1
						for borde, dec in ((lo, dlo), (hi, dhi)):
							if borde:
								rel = abs(borde - dec) / borde
								if rel > F(redondeo["holgura_relativa_maxima"]):
									redondeo["holgura_relativa_maxima"] = str(float(rel))
						contenidos["comprobados"] += 1
						if not dlo <= exacto[metrica] <= dhi:
							contenidos["fallos"].append([str(p), nombre, regla, corte, metrica])
				if nombre == "mlc" and regla == REGLA_G4:
					pub = publicado["rates"][str(p)]
					regresion["cortes_identicos"] &= all(cortes[c]["bounds"] == pub["catalogues"][c]["bounds"]
														 for c in cortes)
					regresion["exacto_identico"] &= all(cert._bounds(v, v) == pub["global_dem"]["bounds"][k]
														for k, v in exacto.items())
				por_regla[regla] = {"exacto": {k: cert._bounds(v, v) for k, v in exacto.items()},
									"cortes": {c: {"bounds": v["bounds"], "omitted": v["omitted"]}
											   for c, v in cortes.items()},
									"segundos_certificado": t_cert}
			fila["solvers"][nombre] = por_regla
		# La masa omitida de cada corte es exactamente la misma para los cinco solvers y todas las reglas,
		# y con las reglas de tamaño también lo es la masa aceptada.
		cortes_vistos = {c for c, _ in omitidas}
		omitida_por_tasa[str(p)] = {
			"omitida_identica": len(omitidas) == len(cortes_vistos),
			"aceptada_identica_reglas_tamano": all(len(v) == len(cortes_vistos) for v in aceptadas.values())}
		fila["comparaciones_corte_4"] = {
			regla: {m: comparar({n: fila["solvers"][n][regla]["cortes"]["4"]["bounds"][m] for n in SOLVERS}, SOLVERS)
					for m in ("P_log", "risk")}
			for regla in ("sin descarte", *TAMANOS)}
		fila["orden_exacto"] = {
			regla: {m: sorted(SOLVERS, key=lambda n: F(fila["solvers"][n][regla]["exacto"][m][0]))
					for m in ("P_log", "risk")}
			for regla in ("sin descarte", *TAMANOS)}
		tasas[str(p)] = fila
		print(f"HGP10 p={p}: listo", flush=True)
	return {"codigo": codigo, "detectores": ref.num_detectors, "mecanismos": ref.num_mechanisms,
			"observables": ref.num_observables, "cortes": list(hgp.CUTOFFS),
			"huella_catalogo": huella_catalogo(cat), "huella_islas": huella,
			"huella_islas_al_final": huella_islas(particion, sindromes),
			"catalogo": {"historias_conexas": len(cat[0]), "soportes": len(cat[1]), "segundos": t_cat},
			"islas": {"sindromes": len(sindromes), "segundos": t_islas},
			"auditoria_mlc": auditoria,
			"decodificacion": {n: perfil_publico(sv.perfil[n]) for n in SOLVERS},
			"regresion_mlc": regresion, "redondeo_dirigido": redondeo, "contencion_exacta": contenidos,
			"reutilizacion": omitida_por_tasa,
			"localidad": localidad(sv, cat, salidas, pares, SEMILLA_PARES),
			"tasas": tasas, "segundos_total": perf_counter() - inicio, "pico_mib": peak_mib()}


# ---------------------------------------------------------------- Superficie d=5, T=5

def montecarlo(sv, mlc_publicado, disparos=MC_DISPAROS):
	inicio = perf_counter()
	circuito, model, seleccion = design(5, RATES[0], 5)
	assert model.mech_dets == sv.model.mech_dets
	muestreador = circuito.compile_detector_sampler(seed=MC_SEMILLA)
	cuentas = {}
	posiciones = np.left_shift(np.uint64(1), np.arange(64, dtype=np.uint64))
	for offset in range(0, disparos, 8192):
		det, obs = muestreador.sample(min(8192, disparos - offset), separate_observables=True)
		palabras = [det[:, seleccion[i:i + 64]].astype(np.uint64) @ posiciones[:len(seleccion[i:i + 64])]
					for i in range(0, len(seleccion), 64)]
		claves, n = np.unique(np.column_stack([*palabras, obs[:, 0]]), axis=0, return_counts=True)
		for clave, k in zip(claves, n):
			clave = (sum(int(z) << (64 * i) for i, z in enumerate(clave[:-1])) << 1) | int(clave[-1])
			cuentas[clave] = cuentas.get(clave, 0) + int(k)
	unicos = sorted({k >> 1 for k in cuentas})
	t_muestreo = perf_counter() - inicio
	salidas, tiempos = {}, {}
	for nombre in SOLVERS:
		t = perf_counter()
		salidas[nombre] = sv.decidir(nombre, unicos)
		tiempos[nombre] = perf_counter() - t
	cola = 0.01 / (2 * 4)
	metricas, fallo = {}, {}
	for nombre in SOLVERS:
		metricas[nombre] = {}
		for regla in ("sin descarte", *reglas_para(nombre)):
			aceptados = fallos = conjunta = 0
			for clave, n in cuentas.items():
				pred, tam, g4 = salidas[nombre][clave >> 1]
				mal = pred ^ (clave & 1)
				a = acepta(regla, tam, g4)
				aceptados += n * a
				fallos += n * mal
				conjunta += n * a * mal
			metricas[nombre][regla] = {
				"P_log": {"eventos": fallos, "ensayos": disparos, "intervalo": clopper(fallos, disparos, cola)},
				"P_accept": {"eventos": aceptados, "ensayos": disparos, "intervalo": clopper(aceptados, disparos, cola)},
				"P_fail_and_accept": {"eventos": conjunta, "ensayos": disparos,
									  "intervalo": clopper(conjunta, disparos, cola)},
				"risk": {"eventos": conjunta, "ensayos": aceptados, "intervalo": clopper(conjunta, aceptados, cola)}}
	pub = mlc_publicado["metrics"]
	regresion = (all(metricas["mlc"][REGLA_G4][k]["eventos"] == pub[k]["events"] for k in pub)
				 if disparos == MC_DISPAROS else None)
	emparejados = []
	for i, a in enumerate(SOLVERS):
		for b in SOLVERS[i + 1:]:
			for regla in ("sin descarte", *TAMANOS):
				solo_a = solo_b = 0
				for clave, n in cuentas.items():
					pa, ta, _ = salidas[a][clave >> 1]
					pb, tb, _ = salidas[b][clave >> 1]
					fa = (pa ^ (clave & 1)) and acepta(regla, ta, None)
					fb = (pb ^ (clave & 1)) and acepta(regla, tb, None)
					solo_a += n * int(bool(fa) and not fb)
					solo_b += n * int(bool(fb) and not fa)
				emparejados.append({"a": a, "b": b, "regla": regla, "fallos_solo_a": solo_a, "fallos_solo_b": solo_b})
	return {"semilla": MC_SEMILLA, "disparos": disparos, "p": RATES[0], "sindromes_distintos": len(unicos),
			"metodo": "Clopper-Pearson con Bonferroni para cuatro intervalos al 99 % por solver y regla",
			"metricas": metricas, "regresion_mlc_con_publicado": regresion, "fallos_emparejados": emparejados,
			"segundos_muestreo": t_muestreo, "segundos_decodificacion": tiempos,
			"segundos": perf_counter() - inicio}


def estudio_superficie(prueba, pares):
	inicio = perf_counter()
	etapas = {}
	publicado = json.loads((ROOT / "results/g4_surface_d5_t5.json").read_text())
	with tempfile.TemporaryDirectory() as tmp:
		lib = library(Path(tmp), wide=True)
		try:
			_, model, _ = design(5, RATES[0], 5)
			t = perf_counter()
			cat, info_cat = catalogue(lib, model)
			etapas["catalogo"] = {"segundos": perf_counter() - t, "pico_mib": peak_mib(),
								  "conexas_por_peso": info_cat["connected_by_weight"], "soportes": info_cat["supports"]}
			assert info_cat["connected_by_weight"] == publicado["catalogue_generation"]["connected_by_weight"]
			if prueba:
				entradas, soportes, vecinos = cat
				filas = [e for e in entradas if len(e[1]) <= 2]
				n = max(e[0] for e in filas) + 1
				cat = (filas, soportes[:n], vecinos)
				referencia = publicado["component_cutoff_2"]
			else:
				t = perf_counter()
				auditoria = audit_catalogue(cat, model)
				etapas["auditoria"] = {"segundos": perf_counter() - t, "pico_mib": peak_mib(),
									   "subconjuntos": auditoria["labelled_subsets_checked"]}
				referencia = publicado["component_cutoff_3"]
			etapas["catalogo"]["huella"] = huella_catalogo(cat)
			sindromes = sorted({e[2] for e in cat[0]})
			particion = cert._cache_growth(model)
			t = perf_counter()
			for s in sindromes:
				particion(s)
			etapas["islas"] = {"sindromes": len(sindromes), "segundos": perf_counter() - t, "pico_mib": peak_mib()}
			etapas["islas"]["huella"] = huella_islas(particion, sindromes)
			sv = Solvers(model, particion)
			salidas = {}
			for nombre in SOLVERS:
				salidas[nombre] = sv.decidir(nombre, sindromes)
				etapas[f"decodificacion_{nombre}"] = {"pico_mib": peak_mib()}
				print(f"Superficie: {nombre} decidido en {sv.perfil[nombre]['segundos_total']:.1f} s", flush=True)
			tamanos_iguales = all([salidas[n][s][1] for s in sindromes] == [salidas["mlc"][s][1] for s in sindromes]
								  for n in SOLVERS)
			perfiles_catalogo = {n: perfil_publico(sv.perfil[n]) for n in SOLVERS}
			loc = localidad(sv, cat, salidas, pares, SEMILLA_PARES)
			print(f"Superficie: localidad {loc['cumple_todo']}", flush=True)
			certificados, recurrencias = {}, {}
			for nombre in SOLVERS:
				certificados[nombre] = {}
				for regla in reglas_para(nombre):
					resultados = {s: (v[0], acepta(regla, v[1], v[2])) for s, v in salidas[nombre].items()}
					t = perf_counter()
					estudio = component_study(lib, cat, resultados, {}, 5, 5, True)
					certificados[nombre][regla] = estudio["rates"]
					recurrencias[f"{nombre} | {regla}"] = {"segundos": perf_counter() - t, "pico_mib": estudio["peak_mib"],
														  "transfer": estudio["transfer"]}
					print(f"Superficie: certificado {nombre} | {regla} en {perf_counter() - t:.1f} s", flush=True)
		finally:
			if os.name == "nt":
				import _ctypes
				_ctypes.FreeLibrary(lib._handle)
	# Regresión de MLC con la regla de G4 frente al resultado publicado del mismo corte.
	regresion = {p: certificados["mlc"][REGLA_G4][p]["lower_masses_192"] == referencia["rates"][p]["lower_masses_192"]
				 and certificados["mlc"][REGLA_G4][p]["bounds"] == referencia["rates"][p]["bounds"]
				 for p in map(str, RATES)}
	# Reutilización: la masa total superior, la cola y la estructura de la recurrencia son idénticas en todas las
	# corridas; las masas inferiores solo difieren por el truncamiento de la aritmética Q32.96.
	reutilizacion = {}
	estructuras = {json.dumps({k: v for k, v in r["transfer"].items() if k != "seconds_prepare"}, sort_keys=True)
				   for r in recurrencias.values()}
	for p in map(str, RATES):
		corridas = [(n, r, certificados[n][r][p]) for n in SOLVERS for r in reglas_para(n)]
		colas = {c["tail"][0] for _, _, c in corridas}
		relleno = max(F(c["numerical_padding_upper"]) for _, _, c in corridas)
		unidades = 1 << 192
		cubiertas = [sum(int(x) for x in c["lower_masses_192"]) for _, _, c in corridas]
		diferencia_q = F(max(cubiertas) - min(cubiertas), unidades)
		aceptacion = {}
		for regla in TAMANOS:
			valores = [int(certificados[n][regla][p]["lower_masses_192"][0]) + int(certificados[n][regla][p]["lower_masses_192"][1])
					   for n in SOLVERS]
			aceptacion[regla] = F(max(valores) - min(valores), unidades)
		plog = {}
		for n in SOLVERS:
			valores = [int(certificados[n][r][p]["lower_masses_192"][1]) + int(certificados[n][r][p]["lower_masses_192"][3])
					   for r in reglas_para(n)]
			plog[n] = F(max(valores) - min(valores), unidades)
		limite = relleno + F(8, unidades)
		reutilizacion[p] = {
			"cola_inferior_identica": len(colas) == 1, "cola_inferior": sorted(colas)[0],
			"relleno_numerico_maximo": cert._bounds(0, relleno)[1],
			"diferencia_maxima_masa_cubierta": cert._bounds(0, diferencia_q)[1],
			"diferencia_maxima_aceptacion_reglas_tamano": {r: cert._bounds(0, v)[1] for r, v in aceptacion.items()},
			"diferencia_maxima_P_log_entre_reglas": {n: cert._bounds(0, v)[1] for n, v in plog.items()},
			"dentro_del_relleno": diferencia_q <= limite and all(v <= limite for v in aceptacion.values())
								  and all(v <= limite for v in plog.values())}
	comparaciones = {}
	for p in map(str, RATES):
		comparaciones[p] = {regla: {m: comparar({n: certificados[n][regla][p]["bounds"][m] for n in SOLVERS}, SOLVERS)
									for m in ("P_log", "risk", "P_fail_and_accept")}
							for regla in TAMANOS}
	mc = montecarlo(sv, publicado["circuit_monte_carlo"], 20000 if prueba else MC_DISPAROS)
	if mc is not None:
		alto = str(RATES[0])
		for nombre in SOLVERS:
			for regla in reglas_para(nombre):
				cota = certificados[nombre][regla][alto]["bounds"]
				mc["metricas"][nombre][regla]["solapa_con_certificado"] = {
					m: direction(v["intervalo"], cota[m]) == "overlap" for m, v in mc["metricas"][nombre][regla].items()}
	compartido = sum(etapas[k]["segundos"] for k in ("catalogo", "auditoria", "islas") if k in etapas)
	marginal = {n: {"decodificacion": perfiles_catalogo[n]["segundos_total"],
					"recurrencias": {r: recurrencias[f"{n} | {r}"]["segundos"] for r in reglas_para(n)}}
				for n in SOLVERS}
	return {"instancia": {"distancia": 5, "rondas": 5, "detectores": model.num_detectors,
						  "mecanismos": model.num_mechanisms, "corte": 2 if prueba else 3},
			"etapas": etapas, "decodificacion": perfiles_catalogo, "tamanos_identicos_entre_solvers": tamanos_iguales,
			"huella_islas_al_final": huella_islas(particion, sindromes),
			"localidad": loc, "certificados": certificados, "recurrencias": recurrencias,
			"estructura_recurrencia_identica": len(estructuras) == 1,
			"regresion_mlc_con_publicado": regresion, "reutilizacion": reutilizacion,
			"comparaciones": comparaciones, "montecarlo": mc,
			"costes": {"compartido_segundos_medidos": compartido, "por_solver_segundos_medidos": marginal,
					   "nota": "La recurrencia se recalcula para cada solver y regla; no se comparte."},
			"segundos_total": perf_counter() - inicio, "pico_mib": peak_mib()}


def main():
	if not __debug__:
		raise RuntimeError("Ejecutar sin -O para conservar las comprobaciones")
	parser = argparse.ArgumentParser(description=__doc__)
	parser.add_argument("--prueba", action="store_true", help="superficie con corte 2, sin auditoría ni Monte Carlo")
	parser.add_argument("--solo-hgp10", action="store_true")
	parser.add_argument("--pares", type=int, default=3000)
	parser.add_argument("--output", type=Path, default=ROOT / "results/g4_varios_solvers.json")
	args = parser.parse_args()
	if args.output.exists():
		raise FileExistsError(f"No se sobrescribe {args.output}")
	qos = alta_calidad()
	inicio = perf_counter()
	datos = {"setup": {"solvers": NOMBRES, "reglas": ["sin descarte", *TAMANOS, REGLA_G4 + " (solo MLC)"],
					   "relay": {"variante": "Relay-BP local con los parámetros y la semilla por isla de G3; si no "
											 "converge o no reproduce el síndrome de la isla, LSD de orden 0 en la misma isla",
								 "diferencia_con_g3": "En G3 un bloque con corrección inválida contaba como fallo",
								 **comprobar_parametros_g3()},
					   "calibracion": RATES[0], "tasas": RATES, "crecimiento": "por grado, sin pasos extra",
					   "prueba": args.prueba},
			 "entorno": {"python": platform.python_version(), "plataforma": platform.platform(),
						 "numpy": np.__version__, "scipy": scipy.__version__, "stim": stim.__version__,
						 "ldpc": ldpc.__version__, "qos": qos, "afinidad": psutil.Process().cpu_affinity(),
						 "huellas": {f: sha(ROOT / f) for f in ("g4_varios_solvers.py", "island_decoder.py",
																 "certified_postsel_demo.py", "g4_recurrencia_espacial.py",
																 "g4_crecimiento_grafo.cpp", "g4_hgp_pequeno.py")}}}
	pares = min(args.pares, 200) if args.prueba else args.pares
	datos["hgp10"] = estudio_hgp10(pares)
	print("HGP10 terminado", flush=True)
	if not args.solo_hgp10:
		datos["superficie_d5_t5"] = estudio_superficie(args.prueba, pares)
	datos["segundos_total"] = perf_counter() - inicio
	datos["pico_mib"] = peak_mib()
	args.output.parent.mkdir(parents=True, exist_ok=True)
	with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=args.output.parent, delete=False) as f:
		json.dump(datos, f, indent=2)
		f.write("\n")
	os.replace(f.name, args.output)
	print(f"Escrito {args.output}", flush=True)


if __name__ == "__main__":
	main()
