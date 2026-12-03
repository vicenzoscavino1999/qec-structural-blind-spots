"""V1. Certificado por órbitas. El máximo permitido para BB144 es k=7."""
from time import perf_counter

import g4_bb72_trios as tr
from b3_comun import PackedDFS, check, frozen_family, g, image, local, read, seal
from b3_dfs import Engine, library

REG = "results/b3_regresion.json"


def run():
	start = perf_counter()
	regression = read(REG)["payload"]
	check(len(regression["proof7"]) == 320 and len(regression["AF"]) == 4032, "falta regresión")
	cases = {}
	with library() as lib:
		for code, lattice, translations in [("BB72",tr.Red(),36), ("BB144",g.Lattice(first_tick_shortcut=False),72)]:
			an = local(lattice)
			native = Engine(lib, an)
			check(not an.model.silent_probs, "átomo lógico silencioso")
			rank = lattice.symmetry()
			reps = lattice.original[::translations]
			check(len(reps) == 32 and len(set(lattice.original)) == len(an.mm), "cobertura de órbitas")
			if code == "BB144":
				# Independent Python DFS on the regression observations.
				for row in regression["proof7"][::13]:
					s = int(row["s"])
					S = an.sindrome(s)
					for mode, expected in [("any",5),("ext",6),("fail",None)]:
						x, _, truncated = native.search(s, 6, mode, S["chat"], S["U"])
						check(not truncated and (len(x) if x is not None else None)==expected, "control cruzado DFS")
			scans, witness = [], None
			for k in ([5,6] if code=="BB72" else [5,7]):
				t = perf_counter()
				details = []
				for e in reps:
					x, nodes, cut = native.search(an.mm[e], k-1, "fail", an.mo[e], exclude=e)
					check(not cut, "recorte no permitido en V1")
					cycle = None if x is None else sorted([*x,e])
					if cycle:
						check(image(an,cycle)[0]==0 and image(an,cycle)[1]!=0, "ciclo V1")
						if witness is None or len(cycle)<len(witness):
							witness = cycle
					details.append(dict(anchor=e, nodes=nodes, logical_cycle=cycle))
				scans.append(dict(k=k, seconds=perf_counter()-t, representatives=details))
				print(code, k, round(scans[-1]["seconds"],2), "s", flush=True)
				if k==5 or code=="BB144":
					check(witness is None, f"distancia inesperada {code} k={k}")
			if code=="BB72":
				check(witness is not None and len(witness)==6, "BB72 debería tener un ciclo de peso 6")
			else:
				witness = list(frozen_family(lattice)[0])
				check(image(an,witness)[0]==0 and image(an,witness)[1]!=0, "testigo superior BB144")
			cases[code] = dict(lower=6 if code=="BB72" else 8, upper=len(witness), upper_witness=witness,
							   observable=image(an,witness)[1], orbit_size=translations,
							   joint_rank=rank, mechanisms=len(an.mm), scans=scans)
	seal("distancia_circuito", cases, start, [REG,"results/g4_bb144_t3.json"])


if __name__ == "__main__":
	run()
