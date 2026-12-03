"""V5. Consolida todos los AF, verifica procedencia y documenta el máximo observado."""
import json
from collections import Counter
from itertools import product
from time import perf_counter

import numpy as np
import g4_bb72_trios as tr
import island_decoder as idc
from b3_comun import ROOT, bb, check, digest, g, image, local, m2, mapped, read, rows, seal
from b3_dfs import library, Engine

FILES = {k:"results/b3_"+k+".json" for k in ("regresion","distancia_circuito","v2","v3","v4","superficie")}
M2 = "results/m2_punto_ciego_bb72_historias.npz"


def verify_file(path):
	doc=read(path)
	meta=doc["provenance"]
	check(all(m2.huella(ROOT/k)==v for k,v in meta["SHA256"].items()), "fuentes alteradas: "+path)
	b=json.dumps(doc["payload"],ensure_ascii=False,sort_keys=True,separators=(",",":"),allow_nan=False).encode("utf8")
	check(digest(b)==meta["payload_canonical_utf8_SHA256"],"payload alterado")
	return doc["payload"]


def local_history(an,S):
	result=[]
	for island in S["islas"]:
		H,s,*_=idc._build_local_problem(an.model,island)
		x,N=idc._solve_gf2_particular_and_nullspace(H,s)
		check(x is not None and len(N)<=12,"isla aceptada")
		best=x.copy()
		for coef in product((0,1),repeat=len(N)):
			v=x.copy()
			for bit,col in zip(coef,N):
				if bit:
					v^=col
			if int(v.sum())<int(best.sum()):
				best=v
		result.extend(island.mechs[i] for i in np.flatnonzero(best))
	check(len(result)==S["w_loc"],"reconstrucción del mínimo local")
	return sorted(result)


def anatomy(an,s,x):
	S=an.sindrome(s)
	y=local_history(an,S)
	check(S["ciego"] and image(an,y)==(s,S["chat"]),"clase única local")
	def describe(es):
		return [dict(e=int(e),degree=an.sup[e],initially_lit=(an.mm[e]&s).bit_count(),inside=e in S["U"]) for e in es]
	return dict(s=str(s),X=describe(x),Y=describe(y),ticks=[i.ticks for i in S["islas"]],
				prediction=S["chat"],true_class=image(an,x)[1],w_loc=len(y))


def run():
	start=perf_counter()
	data={k:verify_file(v) for k,v in FILES.items()}
	reg,v2,v3,v4=[data[k] for k in ("regresion","v2","v3","v4")]
	lat=g.Lattice(first_tick_shortcut=False)
	an=local(lat)
	candidates={tuple(h):"V3" for h in v3["selected_extra_words"] if len(h)<12}
	for i,r in enumerate(v2["representatives"]):
		S=an.sindrome(int(r["s"]))
		correct=local_history(an,S)
		for x in (r["X"],r["fail_witness"]):
			h=tuple(sorted(set(x).symmetric_difference(correct)))
			check(image(an,h)[0]==0 and image(an,h)[1]!=0,"ciclo de V2")
			if len(h)<12:
				candidates.setdefault(h,f"V2 representante {i}")
	reduced_words={mapped(lat,h,t) for h in candidates for t in range(72)}
	shortest=min(candidates,key=lambda h:(len(h),h))
	check(all(image(an,h)[0]==0 and image(an,h)[1] for h in reduced_words),"ciclo lógico trasladado")
	# Combine each observed minimum interior with known nontrivial cycles, including translates.
	best_by_rep={}
	for i,rep in enumerate(v2["representatives"]):
		base=set(rep["any_witness"])
		sx,lc=image(an,base)
		pred=an.sindrome(sx)["chat"]
		best=rep["fail_witness"]
		for h in reduced_words:
			y=base.symmetric_difference(h)
			if len(y)<len(best) and image(an,y)[1]!=pred:
				best=sorted(y)
		check(rep["w_ext_fail"][0]<=len(best) and image(an,best)[0]==sx,"intervalo V2/V3")
		best_by_rep[i]=best
	link={line:(rep,t) for line,rep,t in v2["membership_AF_index_orbit_translation"]}
	proof7={tuple(p["X"]):p for p in reg["proof7"]}
	groups=Counter()
	all_rows=[]
	for i,af in enumerate(reg["AF"]):
		x=af["X"]
		if len(x)==7:
			r=proof7[tuple(x)]
			wg,we,lo,hi=r["w_global"],r["w_ext"],r["w_ext_fail"],r["w_ext_fail"]
		else:
			j,t=link[i]
			r=v2["representatives"][j]
			wg,we,lo,hi=r["w_global"],r["w_ext"],r["w_ext_fail"][0],len(best_by_rep[j])
		key=(len(x),af["w_loc"],wg,we,lo,hi,lo-wg,hi-wg,af["categories"])
		groups[key]+=1
		all_rows.append([i,*key])
	observed=[("catálogo",reg["W_witness"]),("V3",v3["new_decisions"]["W_witness"]),("V4",v4["W_witness"])]
	which,W=max(observed,key=lambda pair:pair[1]["w_loc"])
	s=int(W["s"])
	W_info=anatomy(an,s,W["X"])
	with library() as lib:
		engine=Engine(lib,an)
		wg,_,cut=engine.search(s,len(W["X"]))
		wrong,_,cut2=engine.search(s,len(wg),"fail",W_info["prediction"])
		check(not cut and not cut2,"certificado W")
	W_info.update(w_global=len(wg),global_witness=wg,has_failing_minimum=wrong is not None,source=which)
	red=tr.Red()
	a72=local(red)
	with np.load(ROOT/M2,allow_pickle=False) as z:
		for x in z["mecanismos"].tolist():
			s,c=image(a72,x)
			S=a72.sindrome(s)
			if max(i.ticks for i in S["islas"])==1 and any(e not in S["U"] and a72.sup[e]>=5 for e in x):
				example=anatomy(a72,s,x)
				break
		else:
			raise ValueError("ningún ejemplo BB72")
	kappa={}
	for name,make in [("BB72",bb.design),("BB144",g.design)]:
		circ,dem=make(0.002)
		kap,_,silent,_=m2.kappas(circ,dem,None,0.002)
		check(kap and min(kap.values())>0 and not silent,"escala homogénea")
		kappa[name]=dict(count=len(kap),min=str(min(kap.values())),max=str(max(kap.values())))
	seal("v5",dict(header=["peso","w_loc","w_global","w_ext","w_ext_fail_lo","w_ext_fail_hi","Delta_lo","Delta_hi","categorias"],
		 table=rows(groups), per_AF_catalog_index=all_rows, refined_fail_witness_by_V2_rep=list(best_by_rep.values()),
		 W_observed=W_info, W_by_source=observed, BB72_degree_example=example,kappa=kappa,
		 samples={k:dict(AF=d["failures"],discovered_zero=d["zero_syndromes"]) for k,d in
				  [("V3",v3["new_decisions"]),("V4",v4)]},
		 observed_circuit_upper=len(shortest),shortest_cycle=shortest,shortest_source=candidates[shortest],
		 cycles_before_translation=[[list(h),src] for h,src in sorted(candidates.items())]),start,[*FILES.values(),M2])


if __name__=="__main__":
	run()
