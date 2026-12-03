"""Punto 5 del seguimiento de G4: comprobaciones de la nota matemática de la cota local.

1. Hipótesis del lema C en d = 5 y d = 7 (sector Z de superficie, tres rondas).
2. Lema R: enumeración exhaustiva, con poda por nulidad monótona, de las uniones conexas de bolas cerradas
   N[y] con nulidad <= 12, y contraste de su estructura con todas las regiones finales aceptadas de los
   síndromes de hasta tres detectores (cuatro en d = 5).
3. Término de piezas ligeras en racionales exactos: sum_j M_j * S_(6-j), con M_j la masa exacta de las
   historias conexas de peso j aceptadas y fallidas (grupo 6 de los conteos ya publicados) y
   S_r = sum_(t>=r) e_t(odds) = 1/base - sum_(t<r) e_t(odds). Ley del circuito con el factor R_max.

No modifica resultados previos: solo lee los conteos y escribe results/g4_cota_local.json (no sobrescribe).
"""
import hashlib
import itertools
import json
import math
import sys
import tempfile
import time
from fractions import Fraction as F
from pathlib import Path

import numpy as np

import g4_espacial as ge
import g4_superficie_d7_peso5 as P3
import g4_d5_igual_aceptacion as PA
from g4_surface_temporal import ROOT, RATES

SALIDA = ROOT / "results" / "g4_cota_local.json"
NPZ = {5: ROOT / "results" / "g4_d5_igual_aceptacion_conteos.npz", 7: ROOT / "results" / "g4_superficie_d7_peso5_conteos.npz"}
JSON_R = {5: ROOT / "results" / "g4_d5_igual_aceptacion.json", 7: ROOT / "results" / "g4_superficie_d7_peso5.json"}
CAP = 12
GRUPO_AF_CONEXO = 6           # categoría 1 (aceptado y fallido) + 5 · conexo
PESO_OMITIDO = 6              # la cola no clasificada empieza en seis mecanismos
LIT_MAX = {5: 4, 7: 3}        # tamaño máximo de los síndromes del contraste del lema R


def sha(path):
	return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def bits(x):
	while x:
		b = x & -x
		yield b.bit_length() - 1
		x ^= b


def grafo(model):
	n = model.num_detectors
	near = [0] * n
	single = marked = 0
	for ds, ob in zip(model.mech_dets, model.mech_obs):
		if len(ds) == 1:
			single |= 1 << ds[0]
			if ob:
				marked |= 1 << ds[0]
		else:
			a, b = ds
			near[a] |= 1 << b
			near[b] |= 1 << a
	return n, near, single, marked


def nulidad(S, near, single):
	"""e + b - v + [b = 0] de un conjunto conexo de detectores (la fórmula de classify_region)."""
	e2 = sum((near[x] & S).bit_count() for x in bits(S))
	b = (S & single).bit_count()
	return e2 // 2 + b - S.bit_count() + (b == 0)


def distancias(n, near):
	dist = [[-1] * n for _ in range(n)]
	for s in range(n):
		dist[s][s] = 0
		fr = [s]
		while fr:
			nf = []
			for x in fr:
				for y in bits(near[x]):
					if dist[s][y] < 0:
						dist[s][y] = dist[s][x] + 1
						nf.append(y)
			fr = nf
	return dist


def componentes(S, near):
	out, rest = [], S
	while rest:
		r = f = rest & -rest
		while f:
			nb = 0
			for x in bits(f):
				nb |= near[x]
			f = nb & S & ~r
			r |= f
		out.append(r)
		rest &= ~r
	return out


def hipotesis_c(model, n, near, single, marked, dist):
	tam = [len(ds) for ds in model.mech_dets]
	marcas = [i for i in range(model.num_mechanisms) if model.mech_obs[i]]
	unmarked = single ^ marked
	out = {
		"mecanismos": model.num_mechanisms, "detectores": n,
		"soportes_de_1_o_2_detectores": set(tam) <= {1, 2},
		"de_dos_detectores": tam.count(2), "de_un_detector": tam.count(1),
		"marcas_logicas": len(marcas),
		"todas_las_marcas_en_mecanismos_de_un_detector": all(tam[i] == 1 for i in marcas),
		"soportes_distintos": len(set(model.mech_dets)) == model.num_mechanisms,
		"detectores_M": marked.bit_count(), "detectores_U": unmarked.bit_count(),
		"M_y_U_disjuntos": (marked & unmarked) == 0,
		"distancia_M_U": min(dist[a][b] for a in bits(marked) for b in bits(unmarked)),
	}
	assert out["soportes_de_1_o_2_detectores"] and out["todas_las_marcas_en_mecanismos_de_un_detector"]
	assert out["soportes_distintos"] and out["M_y_U_disjuntos"]
	return out


def lema_r(n, near, single, marked, dist):
	"""Todas las uniones conexas de bolas cerradas con nulidad <= CAP.

    Completitud: si W = N[y1] ∪ ... ∪ N[yk] es conexa, sus bolas admiten un orden en que cada unión parcial es
    conexa (orden de un árbol generador del grafo de bolas que se cortan o se tocan). Cada unión parcial es un
    subconjunto conexo de W y la nulidad no decrece al añadir un detector adyacente, así que ninguna se poda."""
	ball = [(1 << y) | near[y] for y in range(n)]

	def vec(S):
		out = S
		for x in bits(S):
			out |= near[x]
		return out

	vistos = {b for b in ball if nulidad(b, near, single) <= CAP}
	pila = list(vistos)
	while pila:
		W = pila.pop()
		for y in bits(vec(vec(W))):
			W2 = W | ball[y]
			if W2 != W and W2 not in vistos and nulidad(W2, near, single) <= CAP:
				vistos.add(W2)
				pila.append(W2)
	unmarked = single ^ marked
	lista = sorted(vistos)
	diam = [max(dist[a][b] for a in bits(W) for b in bits(W)) for W in lista]
	return lista, {
		"uniones": len(lista), "tamano_max": max(W.bit_count() for W in lista), "diametro_max": max(diam),
		"nulidad_max": max(nulidad(W, near, single) for W in lista),
		"bolas_sueltas_con_nulidad_hasta_12": sum(nulidad(b, near, single) <= CAP for b in ball),
		"pares_de_bolas_adyacentes_con_nulidad_hasta_12": sum(
			1 for a in range(n) for b in bits(near[a]) if a < b and nulidad(ball[a] | ball[b], near, single) <= CAP),
		"tocan_M_y_U": sum(1 for W in lista if W & marked and W & unmarked),
		"uniones_hex": [format(W, "x") for W in lista],
	}


def contraste_r(lib, n, near, single, B, lit_max):
	"""Para cada síndrome de hasta lit_max detectores y cada región final aceptada R de lit L:
    R ∖ L ⊆ N[Y*], con Y* = {y ∈ R : N[y] ⊆ R}; cada componente de N[Y*] está en la lista B y contiene un
    detector de L. Es una comprobación de regresión del lema estructural, no su demostración."""
	ball = [(1 << y) | near[y] for y in range(n)]
	Bset = set(B)
	sindromes = [sum(1 << x for x in c) for k in range(1, lit_max + 1) for c in itertools.combinations(range(n), k)]
	s = ge.packed(sindromes, True)
	_, _, _, regs = ge.classify(lib, s, s, True)
	regiones = aceptadas = 0
	for j, L in enumerate(sindromes):
		for r in regs[j]:
			if not r.any():
				break
			R = ge.number(r)
			regiones += 1
			if nulidad(R, near, single) > CAP:
				continue
			aceptadas += 1
			Y = [y for y in bits(R) if ball[y] & ~R == 0]
			NY = 0
			for y in Y:
				NY |= ball[y]
			assert (R & ~L) & ~NY == 0, "Un detector no encendido de una región aceptada queda fuera de las bolas"
			for c in componentes(NY, near):
				assert c in Bset, "Una unión de bolas de una región aceptada no está en la enumeración"
				assert c & L, "Una unión de bolas de una región aceptada no contiene detectores encendidos"
	return {"sindromes": len(sindromes), "detectores_encendidos_max": lit_max, "regiones": regiones,
			"regiones_no_forzadas": aceptadas, "resultado": "todas cumplen"}


def termino_ligero(d, model, exacta, cls, C, Rmax):
	z = np.load(NPZ[d])
	assert np.array_equal(z["clases"], cls), "Las clases de los conteos no coinciden con la ley"
	tam = np.bincount(cls, minlength=C)
	out = {}
	for p in RATES:
		e = exacta[p]
		base, odds = e["base"], e["odds"]
		poly = [F(1)] + [F(0)] * PESO_OMITIDO
		for x in odds:
			for k in range(PESO_OMITIDO, 0, -1):
				poly[k] += x * poly[k - 1]
		S = {r: 1 / base - sum(poly[:r]) for r in range(1, PESO_OMITIDO + 1)}
		cola = 1 - base * sum(poly[:PESO_OMITIDO])
		M, U = {}, F(0)
		for k in range(1, PESO_OMITIDO):
			G, NC = PA.grupos(k), math.comb(C + k - 1, k)
			tabla = z[f"peso_{k}"].reshape(G, NC)
			comps, rangos = P3.composiciones(k, C)
			fila = tabla[GRUPO_AF_CONEXO][rangos]
			Mk = base / F(e["den"]) ** k * P3.horner([int(x) for x in fila], comps, e["A"]) if fila.any() else F(0)
			M[k] = Mk
			U += Mk * S[PESO_OMITIDO - k]
		out[str(p)] = {
			"masa_fallo_aceptado_conexo_por_peso": {str(k): [P3.decimal(v, False), P3.decimal(v, True)] for k, v in M.items()},
			"S_r": {str(r): P3.decimal(v, True) for r, v in S.items()},
			"U_ligera_DEM": P3.decimal(U, True), "U_ligera_DEM_exacta": f"{U.numerator}/{U.denominator}",
			"U_ligera_circuito": P3.decimal(U * Rmax[p], True),
			"cola_peso_6_o_mas": P3.decimal(cola, True),
		}
	return out


def main():
	if SALIDA.exists():
		raise SystemExit(f"{SALIDA} ya existe; este script no sobrescribe resultados")
	t0 = time.time()
	doc = {"script": sha(__file__), "entradas": {str(d): {"conteos": sha(NPZ[d]), "json": sha(JSON_R[d])} for d in (5, 7)},
		   "fuentes": {n: sha(ROOT / n) for n in ("g4_espacial.py", "g4_crecimiento_grafo.cpp",
												  "g4_superficie_d7_peso5.py", "g4_d5_igual_aceptacion.py")},
		   "instancias": {}}
	with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
		lib = ge.library(Path(tmp), True)
		for d, mod in ((5, PA), (7, P3)):
			t = time.time()
			model, exacta, cls, C, _, _ = mod.ley()
			n, near, single, marked = grafo(model)
			ge.graph(lib, model)
			dist = distancias(n, near)
			jr = json.loads(JSON_R[d].read_text(encoding="utf-8"))
			if d == 7:
				Rmax = {p: F(jr["ley"]["frente_a_ley_del_circuito"][str(p)]["R_max"]) for p in RATES}
			else:
				Rmax = {p: F(jr["calibracion"][str(p)]["R_max"]) for p in RATES}
			c = hipotesis_c(model, n, near, single, marked, dist)
			B, r = lema_r(n, near, single, marked, dist)
			r["contraste"] = contraste_r(lib, n, near, single, B, LIT_MAX[d])
			u = termino_ligero(d, model, exacta, cls, C, Rmax)
			doc["instancias"][str(d)] = {"hipotesis_lema_C": c, "lema_R": r, "termino_ligero": u,
										 "segundos": time.time() - t}
			print(f"d={d}: lema C {c['distancia_M_U']=}; lema R {r['uniones']} uniones, tamaño máx {r['tamano_max']}, "
				  f"diámetro máx {r['diametro_max']}, contraste {r['contraste']['regiones_no_forzadas']} regiones; "
				  f"U_ligera(0,002)={u['0.002']['U_ligera_DEM']}, U_ligera(0,0005)={u['0.0005']['U_ligera_DEM']} "
				  f"({time.time() - t:.0f}s)", flush=True)
	doc["segundos"] = time.time() - t0
	SALIDA.write_text(json.dumps(doc, indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
	main()
