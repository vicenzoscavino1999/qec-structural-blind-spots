"""Extensión independiente de V1 en BB144, con piloto previo en una órbita."""
from time import perf_counter

from b3_comun import check, g, image, local, mapped, seal
from b3_dfs import Engine, library
from b3_v5 import verify_file

DIST = "results/b3_distancia_circuito.json"
V5 = "results/b3_v5.json"
LIMIT_SECONDS = 600


def scan(engine, anchor):
	start = perf_counter()
	an = engine.an
	x, nodes, cut = engine.search(an.mm[anchor], 7, "fail", an.mo[anchor], exclude=anchor)
	check(not cut, "búsqueda incompleta")
	cycle = None if x is None else sorted([anchor, *x])
	if cycle is not None:
		s, label = image(an, cycle)
		check(len(set(cycle)) == len(cycle) == 8 and s == 0 and label != 0, "testigo de peso 8")
	return dict(anchor=anchor, nodes=nodes, seconds=perf_counter()-start, truncated=cut, logical_cycle=cycle)


def run():
	start = perf_counter()
	old = verify_file(DIST)["BB144"]
	v5 = verify_file(V5)
	lattice = g.Lattice(first_tick_shortcut=False)
	an = local(lattice)
	rank = lattice.symmetry()
	reps = list(lattice.original[::72])
	orbits = [{mapped(lattice, [e], t)[0] for t in range(72)} for e in reps]
	check(len(reps) == 32 and all(len(orbit)==72 for orbit in orbits) and
		  set.union(*orbits) == set(range(len(an.mm))) and len(an.mm) == 32*72, "cobertura de órbitas")
	check(rank == old["joint_rank"] and old["lower"] == 8 and not an.model.silent_probs, "dominio V1")
	k7 = next(row["representatives"] for row in old["scans"] if row["k"] == 7)
	check([r["anchor"] for r in k7] == reps and all(r["logical_cycle"] is None for r in k7), "referencia k=7")
	pilot = max(k7, key=lambda r: r["nodes"])["anchor"]
	with library() as lib:
		engine = Engine(lib, an)
		setup = perf_counter()-start
		first = scan(engine, pilot)
		projected = setup + len(reps)*first["seconds"]
		print(f"Piloto {pilot}: {first['seconds']:.3f} s; proyección con preparación: {projected:.2f} s", flush=True)
		if projected >= LIMIT_SECONDS:
			return
		details = [first] + [scan(engine,e) for e in reps if e != pilot]
	found = [row["logical_cycle"] for row in details if row["logical_cycle"] is not None]
	witness = found[0] if found else v5["shortest_cycle"]
	s, label = image(an,witness)
	check(s == 0 and label != 0 and len(set(witness)) == len(witness), "cota superior")
	seal("distancia_k8", dict(code="BB144", k=8, lower=8 if found else 9, upper=len(witness),
		upper_witness=witness, observable=label, orbit_size=72, joint_rank=rank, mechanisms=len(an.mm),
		setup_seconds=setup, pilot_anchor=pilot, pilot_rule="max_nodes_in_k7", pilot_seconds=first["seconds"],
		projected_seconds=projected, threshold_seconds=LIMIT_SECONDS, representatives=details), start, [DIST,V5])


if __name__ == "__main__":
	run()
