"""Bloque 2, P1.1: la recurrencia por componentes de G4 con varios carriles en una sola pasada.

En G4_VARIOS_SOLVERS las 11 combinaciones de solver y regla recorren cada una, y en cada una de las cuatro
tasas, los mismos 6.322.073 estados y 608.145.242 transiciones. Aquí el recorrido se hace una vez por tasa y
cada transición actualiza a la vez los once carriles (b2_recurrencia_vectorial.cpp). La aritmética Q32.96 es
la de G4, operación por operación, así que los certificados deben salir idénticos bit a bit.

No edita ningún archivo de G4: reutiliza sus funciones y, en la corrida completa, ejecuta g4_varios_solvers.main
con component_study sustituido en memoria por un lote que evalúa las once combinaciones juntas.

Uso:
  python -B b2_recurrencia_vectorial.py --prueba
      corte 2 con los cinco solvers y las once combinaciones a las cuatro tasas, comparado con el núcleo de G4
      (pesos, resultados crudos y certificados, también a través del lote de la corrida completa), y corte 3
      con LSD, BP+LSD y Relay a p = 0,002, comparado con results/g4_varios_solvers.json.
      Escribe results/b2_recurrencia_vectorial_prueba.json.
  python -B b2_recurrencia_vectorial.py --completo --autorizado [--carriles-por-pasada 11|6]
      el estudio completo de G4 (HGP10 y superficie, con auditoría, localidad y Monte Carlo) con el lote
      vectorial; escribe results/b2_varios_solvers_vectorial.json y su _resumen.json, y lo compara campo a
      campo con results/g4_varios_solvers.json. Con 11 carriles por pasada hay un recorrido por tasa; con 6,
      dos (6 + 5), con unos 2 GB menos de memoria.
"""
import argparse
import ctypes
import json
import math
import os
import subprocess
import sys
import tempfile
from fractions import Fraction as F
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np

import certified_postsel_demo as cert
import codes
import g4_recurrencia_espacial as R
import g4_varios_solvers as V
from g4_d5_multirronda import catalogue
from g4_espacial import initialize_graph, library, packed, positive_bounds
from g4_surface_temporal import ROOT, RATES, design, peak_mib

FUENTE = ROOT / "b2_recurrencia_vectorial.cpp"
PUBLICADO = ROOT / "results/g4_varios_solvers.json"
SALIDA_PRUEBA = ROOT / "results/b2_recurrencia_vectorial_prueba.json"
SALIDA_COMPLETA = ROOT / "results/b2_varios_solvers_vectorial.json"
SCALE = 1 << 96
ORDEN = (2, 0, 1)  # el de component_study para cinco rondas


def carriles():
	"""Las once combinaciones, en el orden del bucle de G4."""
	return [(n, r) for n in V.SOLVERS for r in V.reglas_para(n)]


# ---------------------------------------------------------------- núcleo

def biblioteca(folder):
	"""Compila b2_recurrencia_vectorial.cpp con las mismas opciones que g4_espacial.library(wide=True)."""
	if os.name == "nt":
		from shutil import which
		locator = Path(os.environ["ProgramFiles(x86)"]) / "Microsoft Visual Studio/Installer/vswhere.exe"
		path = subprocess.check_output([str(locator), "-latest", "-products", "*", "-requires",
										"Microsoft.VisualStudio.Component.VC.Tools.x86.x64", "-property",
										"installationPath"], text=True).strip()
		setup = Path(path) / "VC/Auxiliary/Build/vcvars64.bat"
		env_text = subprocess.check_output(f'call "{setup}" >nul && set', shell=True, encoding="mbcs", errors="replace")
		env = {k.upper(): v for line in env_text.splitlines() if "=" in line for k, v in [line.split("=", 1)] if k}
		out = folder / "b2_recurrencia_vectorial.dll"
		subprocess.run([which("cl", path=env["PATH"]), "/nologo", "/O2", "/EHsc", "/std:c++20", "/LD", "/DG4_WIDE_GRAPH",
						str(FUENTE), "/link", "/OUT:" + str(out)], env=env, cwd=folder, check=True)
	else:
		out = folder / "b2_recurrencia_vectorial.so"
		subprocess.run(["c++", "-std=c++20", "-O3", "-shared", "-fPIC", "-DG4_WIDE_GRAPH", str(FUENTE), "-o", str(out)],
					   check=True)
	lib = ctypes.CDLL(str(out))
	u64 = np.ctypeslib.ndpointer(dtype=np.uint64, flags="C_CONTIGUOUS")
	lib.initialize_words.argtypes = [ctypes.c_int, u64, *([ctypes.c_uint64] * 4)]
	lib.initialize_words.restype = None
	ptr = ctypes.c_void_p
	lib.spatial_partition_lanes.argtypes = [ctypes.c_int, ctypes.c_int, ptr, ctypes.c_int, ptr, ptr, ptr]
	lib.spatial_partition_lanes.restype = ctypes.c_int
	lib.wide = True
	return lib


def liberar(lib):
	if os.name == "nt":
		import _ctypes
		_ctypes.FreeLibrary(lib._handle)


def evaluador_carriles(lib, catalogue_, coords, order):
	"""Como g4_recurrencia_espacial.factorized_evaluator, con pesos de varios carriles."""
	start = perf_counter()
	_, supports, halos = catalogue_
	n = len(coords)
	sites = sorted(range(n), key=lambda d: tuple(coords[d][j] for j in order))
	bits = {site: 1 << i for i, site in enumerate(sites)}
	near = packed([sum(bits[d] for d in sites if d != site and (halos[site] >> d) & 1)
				   for site in sites], lib.wide)
	assert n <= 127 and all(len(ds) >= 2 for ds in supports)
	masks = packed([sum(bits[d] for d in ds) for ds in supports], lib.wide)
	stats = {"order": order, "seconds_prepare": perf_counter() - start}

	def evaluate(weights, lanes):
		assert weights.shape == (len(masks), 4 * lanes + 1, 2) and weights.flags.c_contiguous
		initialize_graph(lib, n, near, 0, 0)
		result = np.zeros((4 * lanes + 1, 2), dtype=np.uint64)
		counts = np.zeros(4, dtype=np.uint64)
		rc = lib.spatial_partition_lanes(n, len(masks), masks.ctypes.data, lanes, weights.ctypes.data,
										 result.ctypes.data, counts.ctypes.data)
		assert rc == 0, rc
		stats.update(zip(("states", "transitions", "factorizations"), map(int, counts[:3])))
		return result, int(counts[3])
	return evaluate, stats


# ---------------------------------------------------------------- leyes, pesos y cotas (como component_study)

def leyes(distance, rounds, tasas):
	circ, ref, sel = design(rounds, RATES[0], distance)
	xyz = circ.get_detector_coordinates()
	coords = [xyz[d] for d in sel]
	laws = {}
	for p in tasas:
		_, model, ds = design(rounds, p, distance)
		assert ds == sel and model.mech_dets == ref.mech_dets and np.array_equal(model.mech_obs, ref.mech_obs)
		raw = codes.projected_probabilities(model.dem, ds, exact=True)
		assert not raw.get(((), (0,)), 0)
		qs = [raw[(es, (0,) if obs else ())] for es, obs in zip(model.mech_dets, model.mech_obs)]
		laws[p] = (math.prod(1 - q for q in qs), [q / (1 - q) for q in qs])
	return coords, laws


def a_palabras(vals, destino):
	assert max(vals) < 4 * SCALE
	destino[:, 0] = np.fromiter((z & ((1 << 64) - 1) for z in vals), dtype=np.uint64, count=len(vals))
	destino[:, 1] = np.fromiter((z >> 64 for z in vals), dtype=np.uint64, count=len(vals))


def canales_de(catalogue_, outcomes):
	"""El canal de accumulate de cada historia del catálogo para un carril: (0 si se acepta, 2 si no)
    + (predicción xor observable). Un byte por historia, para no retener los dicts de decisiones."""
	canales = np.empty(len(catalogue_[0]), dtype=np.uint8)
	for k, (_, _, s, obs) in enumerate(catalogue_[0]):
		pred, keep = outcomes[s]
		fallo = pred ^ obs
		assert fallo in (0, 1)
		canales[k] = (0 if keep else 2) + fallo
	return canales


def pesos_comunes(catalogue_, odds):
	"""left de cada historia y el canal 4 de cada soporte, como en accumulate. No dependen de las decisiones:
    se calculan una vez por tasa."""
	entries, supp, _ = catalogue_
	low = [math.floor(x * SCALE) for x in odds]
	high = [math.ceil(x * SCALE) for x in odds]
	lefts = []
	total = [0] * len(supp)
	for index, es, s, obs in entries:
		left, right = SCALE, SCALE
		for e in es:
			left = (left * low[e]) >> 96
			right = (right * high[e] + SCALE - 1) >> 96
		lefts.append(left)
		total[index] += right
	return lefts, total


def pesos_carriles(catalogue_, lefts, total, lanes_canales):
	"""Los pesos de accumulate de cada carril, apilados: los left repartidos en los canales del carril, y
    el canal 4 compartido al final."""
	entries, supp, _ = catalogue_
	indices = [e[0] for e in entries]
	L = len(lanes_canales)
	weights = np.empty((len(supp), 4 * L + 1, 2), dtype=np.uint64)
	for j, canales in enumerate(lanes_canales):
		fields = [[0] * len(supp) for _ in range(4)]
		for ch, index, left in zip(canales.tolist(), indices, lefts):
			fields[ch][index] += left
		for i, vals in enumerate(fields):
			a_palabras(vals, weights[:, 4 * j + i, :])
	a_palabras(total, weights[:, 4 * L, :])
	return weights


def carril(result, j, L):
	return np.vstack([result[4 * j:4 * j + 4], result[4 * L:4 * L + 1]])


def cotas(result, base, seconds):
	"""El final de accumulate para un resultado (5, 2)."""
	units = [(int(h) << 64) + int(l) for l, h in result]
	known = [base * F(q, SCALE) for q in units[:4]]
	total_upper = base * F(units[4], SCALE)
	assert 0 <= sum(known) <= 1 and total_upper >= sum(known)
	padding = total_upper - sum(known)
	tail = 1 - sum(known)
	good, fail, r_good, r_fail = known
	bounds = positive_bounds((fail, fail), (good, good), (r_fail, r_fail), tail)
	return {"bounds": bounds, "tail": cert._bounds(max(0, 1 - total_upper), tail),
			"numerical_padding_upper": cert._bounds(0, padding)[1],
			"lower_masses_192": [str(math.floor(x * (1 << 192))) for x in known],
			"seconds": seconds}


def estudio_carriles(lib, catalogue_, lanes_canales, sindromes, distance=5, rounds=5, order=ORDEN, tasas=RATES,
					 por_pasada=None, captura=None):
	"""component_study para varios carriles a la vez (lanes_canales: canales_de de cada carril; sindromes: el
    número de decisiones de cada uno). Cada tasa se evalúa en pasadas de como mucho por_pasada carriles (todas
    juntas si es None), para acotar la memoria. Devuelve un dict por carril con la forma de G4 y la medición."""
	inicio = perf_counter()
	coords, laws = leyes(distance, rounds, tasas)
	L = len(lanes_canales)
	por_pasada = por_pasada or L
	grupos = [list(range(i, min(i + por_pasada, L))) for i in range(0, L, por_pasada)]
	medida = {"segundos_leyes": perf_counter() - inicio, "carriles": L, "carriles_por_pasada": por_pasada,
			  "pasadas_por_tasa": len(grupos), "tasas": {}}
	evaluate, stats = evaluador_carriles(lib, catalogue_, coords, order)
	rates = [{} for _ in range(L)]
	for p in tasas:
		t0 = perf_counter()
		base, odds = laws[p]
		lefts, total = pesos_comunes(catalogue_, odds)
		seg = {"segundos_pesos": perf_counter() - t0, "segundos_nucleo": [], "segundos_cotas": 0.0, "bytes_valores": []}
		for grupo in grupos:
			t = perf_counter()
			weights = pesos_carriles(catalogue_, lefts, total, [lanes_canales[j] for j in grupo])
			t1 = perf_counter()
			result, bytes_valores = evaluate(weights, len(grupo))
			t2 = perf_counter()
			for g, j in enumerate(grupo):
				rates[j][str(p)] = cotas(carril(result, g, len(grupo)), base, None)
				if captura is not None:
					captura[(j, str(p))] = (np.concatenate([weights[:, 4 * g:4 * g + 4], weights[:, 4 * len(grupo):]],
														   axis=1), carril(result, g, len(grupo)))
			seg["segundos_pesos"] += t1 - t
			seg["segundos_nucleo"].append(t2 - t1)
			seg["segundos_cotas"] += perf_counter() - t2
			seg["bytes_valores"].append(bytes_valores)
			del weights
			print(f"Lote p={p}: {len(grupo)} carriles, núcleo {t2 - t1:.1f} s", flush=True)
		t3 = perf_counter()
		for j in range(L):
			rates[j][str(p)]["seconds"] = t3 - t0  # la tasa entera del lote, compartida por los carriles
		seg["segundos"] = t3 - t0
		seg["pico_mib"] = peak_mib()
		medida["tasas"][str(p)] = seg
	counts = {}
	for _, events, _, _ in catalogue_[0]:
		k = str(len(events))
		counts[k] = counts.get(k, 0) + 1
	medida["segundos"] = perf_counter() - inicio
	estudios = [{"connected_by_weight": counts, "supports": len(catalogue_[1]), "syndromes": sindromes[j],
				 "transfer": dict(stats), "local_profile": {}, "rates": rates[j], "peak_mib": peak_mib()}
				for j in range(L)]
	return estudios, medida


class Lote:
	"""Sustituye en memoria a component_study dentro de g4_varios_solvers. G4 la llama once veces seguidas
    (una por solver y regla) y de cada resultado solo usa 'rates' y 'transfer', que guarda por referencia, y
    'peak_mib'. El lote devuelve en cada llamada esos dicts vacíos y, en la última, evalúa las once
    combinaciones juntas y los rellena en su sitio, antes de que G4 los lea."""

	def __init__(self, lib, total, por_pasada=None):
		self.lib, self.total, self.por_pasada = lib, total, por_pasada
		self.catalogo, self.canales, self.sindromes, self.estudios = None, [], [], []
		self.medida = None

	def __call__(self, lib, catalogue_, outcomes, decode_stats, distance=5, rounds=3, factorized=False, order=None):
		assert factorized and (distance, rounds) == (5, 5) and decode_stats == {} and order is None
		assert self.medida is None, "más llamadas de las previstas"
		if self.catalogo is None:
			self.catalogo = catalogue_
		assert catalogue_ is self.catalogo
		self.canales.append(canales_de(catalogue_, outcomes))
		self.sindromes.append(len(outcomes))
		estudio = {"rates": {}, "transfer": {}, "peak_mib": peak_mib()}
		self.estudios.append(estudio)
		if len(self.estudios) == self.total:
			nuevos, self.medida = estudio_carriles(self.lib, self.catalogo, self.canales, self.sindromes,
												   por_pasada=self.por_pasada)
			for e, nuevo in zip(self.estudios, nuevos):
				e["rates"].update(nuevo["rates"])
				e["transfer"].update(nuevo["transfer"])
				e.update({k: v for k, v in nuevo.items() if k not in ("rates", "transfer", "peak_mib")})
			self.catalogo, self.canales = None, []
		return estudio


# ---------------------------------------------------------------- comparación

def sin_segundos(cert_tasa):
	return {k: v for k, v in cert_tasa.items() if k != "seconds"}


def estructura(transfer):
	return {k: transfer[k] for k in ("states", "transitions", "factorizations")}


# ---------------------------------------------------------------- pasada corta

def prueba(salida):
	if salida.exists():
		raise FileExistsError(f"No se sobrescribe {salida}")
	inicio = perf_counter()
	out = {"qos": V.alta_calidad(), "huellas": {f: V.sha(ROOT / f) for f in (
		"b2_recurrencia_vectorial.py", "b2_recurrencia_vectorial.cpp", "g4_crecimiento_grafo.cpp",
		"g4_recurrencia_espacial.py", "g4_varios_solvers.py")}}
	pub = json.loads(PUBLICADO.read_text(encoding="utf-8"))["superficie_d5_t5"]
	ref2 = json.loads((ROOT / "results/g4_surface_d5_t5.json").read_text(encoding="utf-8"))["component_cutoff_2"]
	with tempfile.TemporaryDirectory() as tmp:
		lib_g4 = library(Path(tmp), wide=True)
		lib_v = biblioteca(Path(tmp))
		try:
			_, model, _ = design(5, RATES[0], 5)
			t = perf_counter()
			cat3, _ = catalogue(lib_g4, model)
			out["catalogo"] = {"segundos": perf_counter() - t,
							   "huella_igual_a_g4": V.huella_catalogo(cat3) == pub["etapas"]["catalogo"]["huella"]}
			assert out["catalogo"]["huella_igual_a_g4"]
			entradas, soportes, vecinos = cat3
			filas = [e for e in entradas if len(e[1]) <= 2]  # el recorte de --prueba de G4
			n = max(e[0] for e in filas) + 1
			cat2 = (filas, soportes[:n], vecinos)
			particion = cert._cache_growth(model)
			sv = V.Solvers(model, particion)

			# A. Corte 2: cinco solvers, once carriles, cuatro tasas, frente al núcleo de G4.
			sind2 = sorted({e[2] for e in cat2[0]})
			t = perf_counter()
			salidas = {nombre: sv.decidir(nombre, sind2) for nombre in V.SOLVERS}
			seg_dec = perf_counter() - t
			lanes = carriles()
			resultados = [{s: (v[0], V.acepta(r, v[1], v[2])) for s, v in salidas[nombre].items()}
						  for nombre, r in lanes]
			capt_g4 = {}
			original = R.factorized_evaluator

			def evaluador_g4(lib_, cat_, coords_, order):
				ev, st = original(lib_, cat_, coords_, order)

				def capturado(w):
					res = ev(w)
					capt_g4.setdefault(clave_actual[0], []).append((w.copy(), res.copy()))
					return res
				return capturado, st

			clave_actual = [None]
			viejos = {}
			t = perf_counter()
			with patch.object(R, "factorized_evaluator", evaluador_g4):
				for (nombre, r), res in zip(lanes, resultados):
					clave_actual[0] = (nombre, r)
					viejos[(nombre, r)] = R.component_study(lib_g4, cat2, res, {}, 5, 5, True)
			seg_viejo = perf_counter() - t
			capt_v = {}
			t = perf_counter()
			nuevos, medida2 = estudio_carriles(lib_v, cat2, [canales_de(cat2, r) for r in resultados],
											   [len(r) for r in resultados], captura=capt_v)
			seg_nuevo = perf_counter() - t
			L = len(lanes)
			fallos = []
			for j, clave in enumerate(lanes):
				for k, p in enumerate(map(str, RATES)):
					w_g4, r_g4 = capt_g4[clave][k]
					w_v, r_v = capt_v[(j, p)]
					if not np.array_equal(w_g4, w_v):
						fallos.append([*clave, p, "pesos"])
					if not np.array_equal(r_g4, r_v):
						fallos.append([*clave, p, "resultado_crudo"])
					if sin_segundos(viejos[clave]["rates"][p]) != sin_segundos(nuevos[j]["rates"][p]):
						fallos.append([*clave, p, "certificado"])
				if estructura(viejos[clave]["transfer"]) != estructura(nuevos[j]["transfer"]):
					fallos.append([*clave, "estructura"])
			# El lote de la corrida completa, llamado como lo llama G4: se guardan las referencias a 'rates' y
			# 'transfer' al volver de cada llamada, antes de que el lote las rellene en la última. Aquí con
			# pasadas de 6 carriles (6 + 5 por tasa), para probar también la partición en pasadas.
			lote = Lote(lib_v, L, por_pasada=6)
			referencias = []
			for res in resultados:
				e = lote(lib_g4, cat2, res, {}, 5, 5, True)
				referencias.append((e["rates"], e["transfer"]))
			for j, clave in enumerate(lanes):
				rates_ref, transfer_ref = referencias[j]
				for p in map(str, RATES):
					if sin_segundos(viejos[clave]["rates"][p]) != sin_segundos(rates_ref.get(p, {})):
						fallos.append([*clave, p, "certificado_lote"])
				if estructura(viejos[clave]["transfer"]) != estructura(transfer_ref):
					fallos.append([*clave, "estructura_lote"])
			mlc = nuevos[lanes.index(("mlc", V.REGLA_G4))]["rates"]
			publicado_corte2 = all(mlc[p]["lower_masses_192"] == ref2["rates"][p]["lower_masses_192"] and
								   mlc[p]["bounds"] == ref2["rates"][p]["bounds"] for p in map(str, RATES))
			out["corte_2"] = {
				"sindromes": len(sind2), "carriles": [" | ".join(c) for c in lanes],
				"comparaciones": {"pesos": L * len(RATES), "resultados_crudos": L * len(RATES),
								  "certificados": L * len(RATES), "estructuras": L,
								  "certificados_lote": L * len(RATES), "estructuras_lote": L},
				"fallos": fallos, "mlc_g4_igual_a_component_cutoff_2_publicado": publicado_corte2,
				"estructura": estructura(nuevos[0]["transfer"]),
				"segundos_decodificacion": seg_dec, "segundos_g4_11_recurrencias": seg_viejo,
				"segundos_lote": seg_nuevo, "lote": medida2, "lote_en_pasadas_de_6": lote.medida}
			print(f"Corte 2: {len(fallos)} fallos; MLC G4 igual al publicado: {publicado_corte2}", flush=True)
			if fallos or not publicado_corte2:
				raise SystemExit("Discrepancia en corte 2: se detiene la pasada")
			del capt_g4, capt_v, viejos

			# B. Corte 3: LSD, BP+LSD y Relay a p = 0,002, frente al JSON publicado.
			sind3 = sorted({e[2] for e in cat3[0]})
			t = perf_counter()
			for s in sind3:
				particion(s)
			seg_islas = perf_counter() - t
			rapidos = ("lsd", "bp_lsd", "relay")
			t = perf_counter()
			salidas3 = {nombre: sv.decidir(nombre, sind3) for nombre in rapidos}
			seg_dec3 = perf_counter() - t
			lanes3 = [(n_, r) for n_, r in carriles() if n_ in rapidos]
			res3 = [{s: (v[0], V.acepta(r, v[1], v[2])) for s, v in salidas3[nombre].items()} for nombre, r in lanes3]
			p0 = RATES[0]
			t = perf_counter()
			nuevos3, medida3 = estudio_carriles(lib_v, cat3, [canales_de(cat3, r) for r in res3],
												[len(r) for r in res3], tasas=(p0,))
			seg_lote3 = perf_counter() - t
			fallos3 = []
			for j, (nombre, r) in enumerate(lanes3):
				if sin_segundos(nuevos3[j]["rates"][str(p0)]) != sin_segundos(pub["certificados"][nombre][r][str(p0)]):
					fallos3.append([nombre, r, str(p0), "certificado"])
				if estructura(nuevos3[j]["transfer"]) != estructura(pub["recurrencias"][f"{nombre} | {r}"]["transfer"]):
					fallos3.append([nombre, r, "estructura"])
			g4_mismas = sum(pub["certificados"][nombre][r][str(p0)]["seconds"] for nombre, r in lanes3)
			out["corte_3"] = {
				"sindromes": len(sind3), "tasa": p0, "carriles": [" | ".join(c) for c in lanes3],
				"fallos_frente_al_publicado": fallos3, "estructura": estructura(nuevos3[0]["transfer"]),
				"segundos_islas": seg_islas, "segundos_decodificacion": seg_dec3, "segundos_lote": seg_lote3,
				"lote": medida3, "g4_segundos_mismas_tasas_y_carriles": g4_mismas}
			print(f"Corte 3: {len(fallos3)} fallos frente al publicado", flush=True)
		finally:
			liberar(lib_v)
			liberar(lib_g4)
	out["segundos_total"] = perf_counter() - inicio
	out["pico_mib"] = peak_mib()
	out["cumple"] = not out["corte_2"]["fallos"] and not out["corte_3"]["fallos_frente_al_publicado"]
	salida.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
	print(f"Escrito {salida}", flush=True)
	if not out["cumple"]:
		raise SystemExit("Discrepancia en corte 3")


# ---------------------------------------------------------------- corrida completa

VOLATILES = ("segundos", "seconds", "pico_mib", "peak_mib", "costes", "entorno")


def _diferencias(a, b, ruta=""):
	if isinstance(a, dict) and isinstance(b, dict):
		for k in sorted(set(a) | set(b), key=str):
			if k not in a or k not in b:
				yield f"{ruta}/{k}"
			else:
				yield from _diferencias(a[k], b[k], f"{ruta}/{k}")
	elif isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
		for i, (x, y) in enumerate(zip(a, b)):
			yield from _diferencias(x, y, f"{ruta}[{i}]")
	elif a != b:
		yield ruta


def regresion_json(a, b):
	"""Diferencias entre dos JSON del estudio. Son volátiles los tiempos, la memoria, la sección de costes
    (solo tiempos) y el entorno, que se compara aparte."""
	difs = list(_diferencias(a, b))
	volatil = [d for d in difs if any(f"/{v}" in d for v in VOLATILES)]
	resto = [d for d in difs if d not in volatil]
	return {"caminos_distintos": len(difs), "volatiles": len(volatil), "no_volatiles": len(resto),
			"no_volatiles_lista": resto[:100],
			"entorno_distinto": [d for d in difs if d.startswith("/entorno")],
			"huellas_g4_iguales": a["entorno"]["huellas"] == b["entorno"]["huellas"]}


def costes(nuevo, viejo, medida):
	"""Ahorro medido de la corrida completa frente a la publicada, con y sin auditoría."""
	def partes(d):
		s = d["superficie_d5_t5"]
		rec = sum(r["segundos"] for r in s["recurrencias"].values())
		return {"total": d["segundos_total"], "auditoria": s["etapas"]["auditoria"]["segundos"],
				"recurrencias": rec, "hgp10": d["hgp10"]["segundos_total"], "superficie": s["segundos_total"]}
	n, v = partes(nuevo), partes(viejo)
	out = {"g4": v, "vectorial": n, "lote": medida}
	for clave, quita in (("con_auditoria", 0), ("sin_auditoria", 1)):
		tv = v["total"] - quita * v["auditoria"]
		tn = n["total"] - quita * n["auditoria"]
		out[clave] = {"g4_segundos": tv, "vectorial_segundos": tn, "ahorro_segundos": tv - tn,
					  "ahorro_relativo": (tv - tn) / tv}
	out["recurrencias_ahorro_relativo"] = (v["recurrencias"] - n["recurrencias"]) / v["recurrencias"]
	return out


def corrida_completa(salida, por_pasada):
	resumen_ruta = salida.with_name(salida.stem + "_resumen.json")
	for r in (salida, resumen_ruta):
		if r.exists():
			raise SystemExit(f"{r} ya existe; no se sobrescribe")
	if os.name == "nt":  # mantener el equipo despierto mientras dure este proceso (ES_CONTINUOUS | ES_SYSTEM_REQUIRED)
		ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)
	huellas = {f: V.sha(ROOT / f) for f in ("b2_recurrencia_vectorial.py", "b2_recurrencia_vectorial.cpp",
											"g4_crecimiento_grafo.cpp", "g4_recurrencia_espacial.py",
											"g4_varios_solvers.py")}
	with tempfile.TemporaryDirectory() as tmp:
		lib_v = biblioteca(Path(tmp))
		try:
			lote = Lote(lib_v, len(carriles()), por_pasada)
			argv = ["g4_varios_solvers.py", "--output", str(salida)]
			print(f"g4_varios_solvers.main() con el lote vectorial ({por_pasada} carriles por pasada); "
				  f"argv = {argv[1:]}", flush=True)
			t0 = perf_counter()
			with patch.object(sys, "argv", argv), patch.object(V, "component_study", lote):
				V.main()
			pared = perf_counter() - t0
		finally:
			liberar(lib_v)
	assert lote.medida is not None, "el lote no llegó a evaluarse"
	nuevo = json.loads(salida.read_text(encoding="utf-8"))
	viejo = json.loads(PUBLICADO.read_text(encoding="utf-8"))
	regresion = regresion_json(nuevo, viejo)
	h = nuevo["hgp10"]
	resumen = {
		"salida": str(salida), "publicado": str(PUBLICADO), "huellas_sha256": huellas, "segundos_pared": pared,
		"regresion": regresion,
		"hgp10": {"contencion_exacta": {"comprobados": h["contencion_exacta"]["comprobados"],
										"fallos": len(h["contencion_exacta"]["fallos"])},
				  "redondeo_dirigido": h["redondeo_dirigido"], "regresion_mlc": h["regresion_mlc"]},
		"superficie": {"regresion_mlc_con_publicado": nuevo["superficie_d5_t5"]["regresion_mlc_con_publicado"],
					   "estructura_recurrencia_identica": nuevo["superficie_d5_t5"]["estructura_recurrencia_identica"]},
		"costes": costes(nuevo, viejo, lote.medida)}
	resumen["cumple"] = (regresion["no_volatiles"] == 0 and regresion["huellas_g4_iguales"]
						 and resumen["hgp10"]["contencion_exacta"] == {"comprobados": 768, "fallos": 0})
	resumen_ruta.write_text(json.dumps(resumen, indent=2) + "\n", encoding="utf-8")
	print(f"Escrito {resumen_ruta}; cumple = {resumen['cumple']}", flush=True)
	if not resumen["cumple"]:
		raise SystemExit("Discrepancia con el estudio publicado: ver el resumen")


def main():
	if not __debug__:
		raise RuntimeError("Ejecutar sin -O para conservar las comprobaciones")
	parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
	parser.add_argument("--prueba", action="store_true")
	parser.add_argument("--completo", action="store_true")
	parser.add_argument("--autorizado", action="store_true", help="la corrida completa dura más de 30 min")
	parser.add_argument("--carriles-por-pasada", type=int, default=11,
						help="corrida completa: 11 = una pasada por tasa; 6 = dos pasadas (6 + 5), menos memoria")
	parser.add_argument("--output", type=Path)
	args = parser.parse_args()
	if args.prueba == args.completo:
		parser.error("indica --prueba o --completo")
	if args.prueba:
		prueba(args.output or SALIDA_PRUEBA)
	else:
		if not args.autorizado:
			parser.error("--completo necesita --autorizado (más de 30 min; autorización del autor)")
		if not 1 <= args.carriles_por_pasada <= 11:
			parser.error("--carriles-por-pasada entre 1 y 11")
		corrida_completa(args.output or SALIDA_COMPLETA, args.carriles_por_pasada)


if __name__ == "__main__":
	main()
