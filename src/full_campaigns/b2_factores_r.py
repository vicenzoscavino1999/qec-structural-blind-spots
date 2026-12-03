"""Bloque 2 · P3.8 de docs/PLAN_ETAPA_MATEMATICA.md: factores R de la ley del circuito, certificados.

G4 calculó R_min y R_max (R_min · P_DEM(E) <= P_circuito(E) <= R_max · P_DEM(E) para todo suceso E) con
Decimal a 60 cifras y un margen fijo de 1e-40. Este script los recalcula con cotas racionales que se
comprueban solas, sin ninguna operación en coma flotante:

  1. Componentes de canal, con el mismo p decimal nominal que G4 (Decimal(repr(p))):
       DEPOLARIZE1  c = (1 - sqrt(1 - 4p/3)) / 2      raíz acotada con a^2 <= x <= b^2 en enteros;
       DEPOLARIZE2  c = (1 - (1 - 16p/15)^(1/8)) / 2  raíz acotada con a^8 <= y <= b^8 en enteros;
       X_ERROR      c = p, exacto.
  2. Combinación XOR q <- q + c - 2qc. Es creciente en q si c < 1/2 y en c si q < 1/2; se comprueba
     hi < 1/2 en cada paso, así que los extremos se propagan. Se redondea hacia fuera a la rejilla 2^-P.
  3. Proyección al sector Z igual que G4 (mismas claves de Stim) y, por mecanismo, con p_e las
     probabilidades binary64 del DEM tomadas exactas:
       R_max <= prod max(q_hi/p, (1 - q_lo)/(1 - p)),   R_min >= prod min(q_lo/p, (1 - q_hi)/(1 - p)).
  4. Cobertura: los factores publicados por G4 valen si R_min usado <= R_min certificado y
     R_max usado >= R_max certificado. Se comprueba en todos los JSON de G4 que los guardan.
  5. Contraste independiente con intervalos decimales de redondeo dirigido (módulo decimal, 90 cifras):
     otra base, otra raíz y otro redondeo. mpmath no está instalado en el entorno.

No modifica ningún archivo de G4. Escribe results/b2_factores_r.json y se niega a sobrescribirlo.
Uso:  .venv\\Scripts\\python.exe -B b2_factores_r.py [--salida RUTA] [--prueba]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import sys
from collections import Counter
from decimal import ROUND_CEILING, ROUND_FLOOR, Context, Decimal, localcontext
from fractions import Fraction as F
from pathlib import Path
from time import perf_counter

import numpy as np
import stim

import codes
from g4_surface_temporal import RATES, design

ROOT = Path(__file__).resolve().parent
P = 320                       # rejilla diádica 2^-P para los extremos
ESCALA = 1 << P
INSTANCIAS = {"d5": 5, "d7": 7}
USADOS = {   # dónde guarda G4 los factores que usó, por instancia
	"d7": [("results/g4_superficie_d7_peso5.json", ("ley", "frente_a_ley_del_circuito"))],
	"d5": [("results/g4_d5_igual_aceptacion.json", ("calibracion",)),
		   ("results/g4_d5_igual_aceptacion_calibracion.json", ("tasas",)),
		   ("results/g4_d5_igual_aceptacion_aceptacion.json", ("ley", "por_tasa")),
		   ("results/g4_d5_igual_aceptacion_aceptacion.json", ("ley", "frente_a_ley_del_circuito"))],
}


class Discrepancia(AssertionError):
	pass


def exigir(cond, msg):
	if not cond:
		raise Discrepancia(msg)


def huella(path):
	h = hashlib.sha256()
	with open(path, "rb") as f:
		for chunk in iter(lambda: f.read(1 << 20), b""):
			h.update(chunk)
	return h.hexdigest()


# ---------------------------------------------------------------------------
# Redondeo dirigido en la rejilla 2^-P (enteros exactos)
# ---------------------------------------------------------------------------

def abajo(x: F) -> F:
	return F((x.numerator << P) // x.denominator, ESCALA)


def arriba(x: F) -> F:
	return F(-((-x.numerator << P) // x.denominator), ESCALA)


def raiz_cuadrada(x: F):
	"""[a, b] con a^2 <= x <= b^2, a y b en la rejilla 2^-P; se comprueba con enteros."""
	exigir(0 < x < 1, "raíz cuadrada fuera de (0, 1)")
	m = (x.numerator << (2 * P)) // x.denominator          # floor(x 4^P)
	a = math.isqrt(m)
	b = a + 1
	# a^2 <= m <= x 4^P  y  b^2 >= m + 1 > x 4^P, comprobado sin redondeo:
	exigir(a * a * x.denominator <= x.numerator << (2 * P), "a^2 > x")
	exigir(b * b * x.denominator >= x.numerator << (2 * P), "b^2 < x")
	return F(a, ESCALA), F(b, ESCALA)


def raiz_octava(y: F):
	"""[a, b] con a^8 <= y <= b^8, a y b en la rejilla 2^-P; se comprueba con enteros."""
	exigir(0 < y < 1, "raíz octava fuera de (0, 1)")
	m = (y.numerator << (8 * P)) // y.denominator          # floor(y 2^(8P))
	a = math.isqrt(math.isqrt(math.isqrt(m)))               # floor de la raíz octava de m
	while a ** 8 > m:
		a -= 1
	while (a + 1) ** 8 <= m:
		a += 1
	b = a + 1
	exigir(a ** 8 * y.denominator <= y.numerator << (8 * P), "a^8 > y")
	exigir(b ** 8 * y.denominator >= y.numerator << (8 * P), "b^8 < y")
	return F(a, ESCALA), F(b, ESCALA)


def componente(gate, arg):
	"""Intervalo [lo, hi] de la probabilidad de cada componente independiente del canal."""
	a = F(Decimal(repr(arg)))                               # el mismo p decimal nominal que G4
	if gate == "DEPOLARIZE1":
		s_lo, s_hi = raiz_cuadrada(1 - 4 * a / 3)
		return (1 - s_hi) / 2, (1 - s_lo) / 2
	if gate == "DEPOLARIZE2":
		t_lo, t_hi = raiz_octava(1 - 16 * a / 15)
		return (1 - t_hi) / 2, (1 - t_lo) / 2
	if gate == "X_ERROR":
		return a, a
	raise ValueError(f"Canal no previsto: {gate}")


def xor(q, c):
	"""XOR de dos intervalos de probabilidad, ambos por debajo de 1/2 (monotonía comprobada)."""
	(ql, qh), (cl, ch) = q, c
	exigir(0 <= ql <= qh < F(1, 2) and 0 <= cl <= ch < F(1, 2), "XOR fuera de [0, 1/2)")
	return abajo(ql + cl - 2 * ql * cl), arriba(qh + ch - 2 * qh * ch)


# ---------------------------------------------------------------------------
# Ley ideal del circuito proyectada, con intervalos (misma estructura que ley_circuito de G4)
# ---------------------------------------------------------------------------

def ley_intervalos(distancia, p):
	circuit, op, sel = design(3, p, distancia)
	dem = circuit.detector_error_model(decompose_errors=False).flattened()
	expl = circuit.explain_detector_error_model_errors(reduce_to_one_representative_error=False)
	comp_cache, ideal, canales = {}, {}, Counter()
	for e in expl:
		clave = tuple(sorted(str(t.dem_target) for t in e.dem_error_terms))
		q = (F(0), F(0))
		for loc in e.circuit_error_locations:
			gate, args = loc.instruction_targets.gate, loc.instruction_targets.args
			exigir(len(args) == 1 and args[0] == p, "argumento de canal distinto de p")
			canales[gate] += 1
			c = comp_cache.get(gate)
			if c is None:
				c = comp_cache[gate] = componente(gate, args[0])
			q = xor(q, c)
		exigir(clave not in ideal, "clave repetida en la explicación de Stim")
		ideal[clave] = q
	mapa = {d: i for i, d in enumerate(sel)}
	proyectada, silenciosos, errores = {}, 0, 0
	for inst in dem:
		if inst.type != "error":
			continue
		q = ideal[tuple(sorted(str(t) for t in inst.targets_copy()))]
		errores += 1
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
		proyectada[clave] = q if q0 is None else xor(q0, q)
	exigir(errores == len(ideal), "hay errores del DEM sin explicación")
	exigir(((), (0,)) not in proyectada, "existe un error lógico indetectable")
	raw = codes.projected_probabilities(op.dem, sel, exact=True)
	exigir(set(raw) == set(proyectada) and len(raw) == op.num_mechanisms, "proyección distinta de la del DEM")
	mecanismos = []
	for ds, bit in zip(op.mech_dets, op.mech_obs):
		clave = (tuple(ds), (0,) if bit else ())
		mecanismos.append((raw[clave], proyectada[clave], clave))
	return {"canales": dict(canales), "errores_dem": errores, "silenciosos": silenciosos,
			"componentes": {g: (c[0], c[1]) for g, c in comp_cache.items()}, "mecanismos": mecanismos}


def factores(mecanismos):
	"""Encierros [lo, hi] de R_min y R_max, redondeados hacia fuera en cada producto."""
	rmax_lo = rmax_hi = rmin_lo = rmin_hi = F(1)
	desv = F(0)
	for pd, (ql, qh), _ in mecanismos:
		exigir(0 < pd < F(1, 2) and 0 < ql <= qh < F(1, 2), "probabilidad fuera de (0, 1/2)")
		r1 = (ql / pd, qh / pd)
		r2 = ((1 - qh) / (1 - pd), (1 - ql) / (1 - pd))
		rmax_hi = arriba(rmax_hi * max(r1[1], r2[1]))
		rmax_lo = abajo(rmax_lo * max(r1[0], r2[0]))
		rmin_lo = abajo(rmin_lo * min(r1[0], r2[0]))
		rmin_hi = arriba(rmin_hi * min(r1[1], r2[1]))
		desv = max(desv, abs(r1[1] - 1), abs(r1[0] - 1))
	return {"R_min": (rmin_lo, rmin_hi), "R_max": (rmax_lo, rmax_hi), "desviacion_max_q_sobre_p": desv}


# ---------------------------------------------------------------------------
# Contraste independiente con intervalos decimales dirigidos
# ---------------------------------------------------------------------------

class IntervaloDecimal:
	"""Aritmética de intervalos en base 10 con redondeo dirigido (módulo decimal), para cantidades >= 0.

    Suma, resta, producto y división se redondean hacia abajo en el extremo inferior y hacia arriba en el
    superior. La raíz cuadrada de decimal está correctamente redondeada (ROUND_HALF_EVEN, error <= 1/2 ulp),
    así que se ensancha un ulp hacia cada lado con next_minus / next_plus."""

	def __init__(self, prec):
		self.bajo = Context(prec=prec, rounding=ROUND_FLOOR, Emin=-999999, Emax=999999)
		self.alto = Context(prec=prec, rounding=ROUND_CEILING, Emin=-999999, Emax=999999)

	def de_fraccion(self, x: F):
		n, d = Decimal(x.numerator), Decimal(x.denominator)
		return self.bajo.divide(n, d), self.alto.divide(n, d)

	def mas(self, I, J):
		return self.bajo.add(I[0], J[0]), self.alto.add(I[1], J[1])

	def menos(self, I, J):
		return self.bajo.subtract(I[0], J[1]), self.alto.subtract(I[1], J[0])

	def por(self, I, J):
		assert I[0] >= 0 and J[0] >= 0
		return self.bajo.multiply(I[0], J[0]), self.alto.multiply(I[1], J[1])

	def entre(self, I, J):
		assert I[0] >= 0 and J[0] > 0
		return self.bajo.divide(I[0], J[1]), self.alto.divide(I[1], J[0])

	def raiz(self, I):
		return self.bajo.next_minus(self.bajo.sqrt(I[0])), self.alto.next_plus(self.alto.sqrt(I[1]))

	def xor(self, q, c):
		"""q + c - 2qc, creciente en cada argumento en [0, 1/2)."""
		lo = self.bajo.subtract(self.bajo.add(q[0], c[0]), self.alto.multiply(2, self.alto.multiply(q[0], c[0])))
		hi = self.alto.subtract(self.alto.add(q[1], c[1]), self.bajo.multiply(2, self.bajo.multiply(q[1], c[1])))
		return lo, hi


def contraste_decimal(distancia, p, mecanismos, prec=90):
	"""Recalcula R_min y R_max con intervalos decimales dirigidos, sin compartir código numérico con
    el certificado racional (otra base, otra raíz, otro redondeo)."""
	A = IntervaloDecimal(prec)
	uno = (Decimal(1), Decimal(1))
	a = (Decimal(repr(p)), Decimal(repr(p)))
	x = A.menos(uno, A.entre(A.por((Decimal(4), Decimal(4)), a), (Decimal(3), Decimal(3))))
	c1 = A.entre(A.menos(uno, A.raiz(x)), (Decimal(2), Decimal(2)))
	y = A.menos(uno, A.entre(A.por((Decimal(16), Decimal(16)), a), (Decimal(15), Decimal(15))))
	c2 = A.entre(A.menos(uno, A.raiz(A.raiz(A.raiz(y)))), (Decimal(2), Decimal(2)))
	comp = {"DEPOLARIZE1": c1, "DEPOLARIZE2": c2, "X_ERROR": a}
	circuit, op, sel = design(3, p, distancia)
	dem = circuit.detector_error_model(decompose_errors=False).flattened()
	expl = circuit.explain_detector_error_model_errors(reduce_to_one_representative_error=False)
	ideal = {}
	for e in expl:
		q = (Decimal(0), Decimal(0))
		for loc in e.circuit_error_locations:
			q = A.xor(q, comp[loc.instruction_targets.gate])
		ideal[tuple(sorted(str(t.dem_target) for t in e.dem_error_terms))] = q
	mapa = {d: i for i, d in enumerate(sel)}
	proy = {}
	for inst in dem:
		if inst.type != "error":
			continue
		q = ideal[tuple(sorted(str(t) for t in inst.targets_copy()))]
		ds, os_ = set(), set()
		for t in inst.targets_copy():
			if t.is_relative_detector_id():
				if int(t.val) in mapa:
					ds ^= {mapa[int(t.val)]}
			elif t.is_logical_observable_id():
				os_ ^= {int(t.val)}
		if not ds and not os_:
			continue
		k = (tuple(sorted(ds)), tuple(sorted(os_)))
		proy[k] = q if k not in proy else A.xor(proy[k], q)
	rmax = rmin = uno
	solapan = True
	for pd, (ql, qh), clave in mecanismos:
		q = proy[clave]
		solapan &= F(q[0]) <= qh and ql <= F(q[1])
		pdi = A.de_fraccion(pd)
		r1 = A.entre(q, pdi)
		r2 = A.entre(A.menos(uno, q), A.menos(uno, pdi))
		rmax = A.por(rmax, (max(r1[0], r2[0]), max(r1[1], r2[1])))
		rmin = A.por(rmin, (min(r1[0], r2[0]), min(r1[1], r2[1])))
	return {"q_solapan": bool(solapan), "R_min": (F(rmin[0]), F(rmin[1])), "R_max": (F(rmax[0]), F(rmax[1]))}


# ---------------------------------------------------------------------------

def leer_usados(inst):
	out = []
	for ruta, camino in USADOS[inst]:
		d = json.loads((ROOT / ruta).read_text(encoding="utf-8"))
		for k in camino:
			d = d[k]
		out.append({"archivo": ruta, "camino": "/".join(camino),
					"por_tasa": {p: (F(d[str(p)]["R_min"]), F(d[str(p)]["R_max"])) for p in RATES}})
	return out


def dec(x: F, cifras=40):
	with localcontext() as ctx:
		ctx.prec = cifras + 10
		return format(Decimal(x.numerator) / Decimal(x.denominator), f".{cifras}e")


def main():
	ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
	ap.add_argument("--salida", default=None)
	ap.add_argument("--prueba", action="store_true", help="solo d = 5 a 0,002; no escribe en results")
	args = ap.parse_args()
	t0 = perf_counter()
	out = {"etapa": "b2_factores_r", "rejilla": f"2^-{P}",
		   "entorno": {"python": platform.python_version(), "numpy": np.__version__, "stim": stim.__version__,
					   "platform": platform.platform()},
		   "fuentes": {n: huella(ROOT / n) for n in ("b2_factores_r.py", "codes.py", "g4_surface_temporal.py",
													"g4_superficie_d7_peso5.py", "g4_d5_igual_aceptacion.py")},
		   "referencias": {r: huella(ROOT / r) for r in sorted({r for v in USADOS.values() for r, _ in v})},
		   "instancias": {}}
	cubre_todo = True
	for inst, dist in INSTANCIAS.items():
		if args.prueba and inst != "d5":
			continue
		usados = leer_usados(inst)
		# Los JSON de una misma instancia deben guardar exactamente los mismos factores.
		for u in usados[1:]:
			exigir(u["por_tasa"] == usados[0]["por_tasa"], f"{inst}: factores distintos en {u['archivo']}")
		res = {"usados_en": [f"{u['archivo']}:{u['camino']}" for u in usados], "tasas": {}}
		for p in RATES:
			if args.prueba and p != RATES[0]:
				continue
			t = perf_counter()
			ley = ley_intervalos(dist, p)
			fac = factores(ley["mecanismos"])
			t_cert = perf_counter() - t
			t = perf_counter()
			civ = contraste_decimal(dist, p, ley["mecanismos"])
			t_iv = perf_counter() - t
			Rn_u, Rx_u = usados[0]["por_tasa"][p]
			(rn_lo, rn_hi), (rx_lo, rx_hi) = fac["R_min"], fac["R_max"]
			cubre = Rn_u <= rn_lo and Rx_u >= rx_hi
			cubre_todo &= cubre
			# El valor de G4 sin su margen (1e-40) debería caer, salvo el error de 60 cifras, en el encierro.
			g4_rn, g4_rx = Rn_u + F(1, 10 ** 40), Rx_u - F(1, 10 ** 40)
			dist_rn = max(F(0), rn_lo - g4_rn, g4_rn - rn_hi)
			dist_rx = max(F(0), rx_lo - g4_rx, g4_rx - rx_hi)
			iv_ok = (civ["R_min"][0] <= rn_hi and rn_lo <= civ["R_min"][1]
					 and civ["R_max"][0] <= rx_hi and rx_lo <= civ["R_max"][1] and civ["q_solapan"])
			exigir(iv_ok, f"{inst} {p}: el contraste decimal no solapa con el encierro racional")
			exigir(dist_rn < F(1, 10 ** 45) and dist_rx < F(1, 10 ** 45),
				   f"{inst} {p}: el valor de 60 cifras de G4 se aleja más de 1e-45 del encierro")
			res["tasas"][repr(p)] = {
				"canales": ley["canales"], "errores_dem": ley["errores_dem"], "silenciosos": ley["silenciosos"],
				"mecanismos": len(ley["mecanismos"]),
				"componentes": {g: [dec(lo), dec(hi)] for g, (lo, hi) in ley["componentes"].items()},
				"R_min_certificado": [str(rn_lo), str(rn_hi)], "R_max_certificado": [str(rx_lo), str(rx_hi)],
				"R_min_certificado_decimal": [dec(rn_lo), dec(rn_hi)],
				"R_max_certificado_decimal": [dec(rx_lo), dec(rx_hi)],
				"anchura_R_min": dec(rn_hi - rn_lo, 3), "anchura_R_max": dec(rx_hi - rx_lo, 3),
				"R_min_usado": str(Rn_u), "R_max_usado": str(Rx_u),
				"holgura_R_min": dec(rn_lo - Rn_u, 6), "holgura_R_max": dec(Rx_u - rx_hi, 6),
				"cubre": cubre,
				"error_de_las_60_cifras_de_G4": {"R_min": dec(dist_rn, 3), "R_max": dec(dist_rx, 3)},
				"contraste_decimal": {"R_min": [dec(civ["R_min"][0]), dec(civ["R_min"][1])],
							  "R_max": [dec(civ["R_max"][0]), dec(civ["R_max"][1])], "solapa": iv_ok},
				"desviacion_max_q_sobre_p": dec(fac["desviacion_max_q_sobre_p"], 3),
				"segundos": {"certificado": t_cert, "contraste_decimal": t_iv}}
			print(inst, p, "cubre" if cubre else "NO CUBRE", "holguras",
				  res["tasas"][repr(p)]["holgura_R_min"], res["tasas"][repr(p)]["holgura_R_max"],
				  f"{t_cert:.1f}+{t_iv:.1f} s", flush=True)
		out["instancias"][inst] = res
	out["cubre_todo"] = cubre_todo
	out["segundos"] = perf_counter() - t0
	texto = json.dumps(out, indent=1, ensure_ascii=False) + "\n"
	if args.prueba and args.salida is None:
		print(texto[:3000])
		return
	path = Path(args.salida) if args.salida else ROOT / "results" / "b2_factores_r.json"
	if path.exists():
		raise FileExistsError(f"No se sobrescribe {path}")
	path.write_text(texto, encoding="utf-8")
	print(f"Escrito {path}")
	if not cubre_todo:
		sys.exit(2)


if __name__ == "__main__":
	main()
