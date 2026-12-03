"""Conditional exterior bounds. Exact signed transform and a separate capped-count DP."""
from collections import Counter
from fractions import Fraction as F
from functools import reduce
from operator import xor
import math
import numpy as np
from hashlib import sha256

import island_decoder as idc
import m2_punto_ciego as m2
from .comun import canonical, check, read, graph
from .estructura import walsh


def local_solutions(model,island):
	H,s,_,_=idc._build_local_problem(model,island)
	first,basis=idc._solve_gf2_particular_and_nullspace(H,s)
	check(first is not None and len(basis)<=12,'accepted local solution')
	solutions=[]
	for pattern in range(1<<len(basis)):
		v=first.copy()
		for j,b in enumerate(basis):
			if pattern>>j&1:v^=b
		solutions.append(tuple(island.mechs[j] for j in np.flatnonzero(v)))
	return solutions


def syndrome_and_bit(g,edges):
	return reduce(xor,(g.mech[e] for e in edges),0),reduce(xor,(int(g.model.mech_obs[e]) for e in edges),0)


def projected_checks(g,s):
	lit=list(graph.bits(s))
	rest=sorted(set(range(g.n))-set(lit),
				key=lambda v:(-(g.near[v]&s).bit_count(),-g.near[v].bit_count(),v))
	return (lit+rest)[:12]


def direct(g,s,controls,U,j,pred):
	"""Positive DP on four detector rows, one logical bit and exterior degree capped at j."""
	coords={v:1<<i for i,v in enumerate(controls)}
	logical=1<<len(controls)
	target=sum(b for v,b in coords.items() if s>>v&1)
	dp=[[0]*(logical*2) for _ in range(j+1)];dp[0][0]=1
	den=1
	for e,o in enumerate(g.laws[.0005]['odds']):
		a,b=o.numerator,o.denominator
		col=sum(coords.get(v,0) for v in g.model.mech_dets[e])|(int(g.model.mech_obs[e])*logical)
		nxt=[[0]*(2*logical) for _ in dp]
		for k,row in enumerate(dp):
			take=nxt[min(j,k+int(e not in U))];omit=nxt[k]
			for z,val in enumerate(row):
				omit[z]+=b*val;take[z^col]+=a*val
		dp=nxt;den*=a+b
	check(sum(sum(row) for row in dp)==den,'positive projection normalization')
	return F(sum(v for row in dp[1:] for v in (row[target],row[target|logical])),den),F(dp[j][target|((1-pred)*logical)],den)


def exterior_bounds(g,s,U,L,pred,controls):
	"""Invert parity characters. Partition low exterior weight before taking the complement."""
	laws=g.laws[.0005];odds=laws['odds'];D=laws['den']
	width=len(controls);logical=1<<width;full=logical*2
	pos={v:1<<i for i,v in enumerate(controls)}
	target=sum(x for v,x in pos.items() if s>>v&1)
	classes={}
	den=outside_b=1
	for e,o in enumerate(odds):
		a,b=o.numerator,o.denominator;den*=a+b
		ext=e not in U
		if ext:outside_b*=b
		signature=sum(pos.get(v,0) for v in g.model.mech_dets[e])|(int(g.model.mech_obs[e])*logical)
		counter=classes.setdefault((ext,o),Counter())
		counter[signature]+=1
	transforms=[]
	for (ext,o),counts in classes.items():
		n=sum(counts.values());a,b=o.numerator,o.denominator
		signed=walsh([counts[t] for t in range(full)])
		neg=[(n-v)//2 for v in signed]
		# The same denominator for every character makes the inverse transform integral.
		vals={j:(b+a)**(n-j)*(b-a)**j for j in set(neg)}
		transforms.append((ext,int(o*D),n,neg,vals))
	degrees=[D**(L-1-i) for i in range(L)]
	accumulator={r:[0,0] for r in (0,4,8,12)}
	for char in range(full):
		all_prod=inside_prod=1
		power=[0]*L
		for ext,q,n,negative,factor in transforms:
			count=negative[char]
			all_prod*=factor[count]
			if ext:
				for h in range(1,L):
					power[h]+=(n-2*count if h%2 else n)*q**h
			else:
				inside_prod*=factor[count]
		es=[1]
		for h in range(1,L):
			val=sum((1 if t%2 else -1)*power[t]*es[h-t] for t in range(1,h+1))
			check(val%h==0,'signed Newton recurrence');es.append(val//h)
		zero_ext=inside_prod*outside_b
		ge_one=all_prod-zero_ext
		ge_L=all_prod*degrees[0]-zero_ext*sum(x*y for x,y in zip(es,degrees))
		i=char&(logical-1);lbit=bool(char&logical)
		for r,acc in accumulator.items():
			if i>=1<<r:continue
			sign=(-1)**((i&target).bit_count()%2)
			if not lbit:acc[0]+=sign*ge_one
			acc[1]+=(-sign if lbit and pred==0 else sign)*ge_L
	out={r:(F(a,den*2**r),F(b,den*degrees[0]*2**(r+1))) for r,(a,b) in accumulator.items()}
	exact_one=1-math.prod(F(o.denominator,o.numerator+o.denominator) for e,o in enumerate(odds) if e not in U)
	check(out[0][0]==exact_one,'unrestricted exterior probability')
	check(out[4]==direct(g,s,controls[:4],U,L,pred),'four-row direct DP vs signed transform')
	for r,t in ((0,4),(4,8),(8,12)):
		check(all(0<=b<=a<=1 for a,b in zip(out[r],out[t])),'nested controls')
	return out


def run(g):
	original=read('b3_superficie')
	check(sha256(canonical(original['payload'])).hexdigest()==original['provenance']['payload_canonical_utf8_SHA256'],'B3.1 scientific seal')
	sealed=next(x for x in original['payload']['counterexamples'] if x['distance']==7)
	bad=read('g4_superficie_d7_peso5')['capas']['4']['ejemplos_fallo_aceptado'][0]
	decoder=idc.IslandDecoder(g.model,inner='mlc')
	analysis=m2.Analizador(g.model,decoder,decoder.growth)
	rows={}
	for s in (int(sealed['s']),int(bad['sindrome'])):
		state=analysis.sindrome(s,0,con_busqueda=False)
		check(state['acepta'] and state['ciego'],'accepted blind syndrome')
		U=state['U']; pred=state['chat']
		L=m2.frontera_bfs(g.model,U);check(L==state['L_ext'] and L>=1,'exterior distance')
		local=[local_solutions(g.model,isl) for isl in state['islas']]
		classes=[{syndrome_and_bit(g,sol)[1] for sol in options} for options in local]
		check(all(len(c)==1 for c in classes) and reduce(xor,(next(iter(c)) for c in classes),0)==pred,'blind parity')
		odds=g.laws[.0005]['odds']
		a=g.laws[.0005]['base']*math.prod(sum(math.prod(odds[e] for e in sol) for sol in opts) for opts in local)
		controls=projected_checks(g,s)
		u=exterior_bounds(g,s,U,L,pred,controls)
		entry={'accepted':True,'structurally_blind':True,'predicted':pred,'local_support':sorted(U),'L_ext':L,
			   'local_solution_counts':[len(row) for row in local],'a_s':a,'controls_order':controls,
			   'four_row_positive_DP_matches':True,'comparisons':{}}
		for r in (4,8,12):
			x,f=u[r];entry['comparisons'][r]={'J':controls[:r],'u_J_1':x,'u_J_L_wrong':f,
				 'upper_delta':x/(a+x),'upper_conditional_failure':f/(a+f)}
		if s==int(sealed['s']):
			X=sealed['X'];Y=sorted(e for opts in local for e in opts[0])
			check(s==16778323 and sorted(U)==sealed['local_support'] and all(len(o)==1 for o in local)
				  and Y==[1,3,13,24,25] and len(X)==4 and L==3,'sealed surface witness')
			check(syndrome_and_bit(g,X)==syndrome_and_bit(g,Y)==(s,pred) and set(X)-U,'benign exterior witness')
			lower={}
			for p,minimum in ((.0005,F('0.999524760')),(.002,F('0.998100518'))):
				law=g.laws[p]['odds']
				ax=math.prod(law[e] for e in X);ay=math.prod(law[e] for e in Y)
				lower[str(p)]=ax/(ax+ay);check(lower[str(p)]>=minimum,'witness lower bound')
			check(lower['0.0005']<=entry['comparisons'][12]['upper_delta'],'delta bracket')
			circuit,model,sel=m2.instancia('d7t3',.002)
			kap,vis,silent,_=m2.kappas(circuit,model,sel,.002)
			prior_scale=read('m2_punto_ciego_escala')['instancias']['d7t3']
			check(vis==m2.claves(g.model) and not silent and 0<min(kap.values())==F(prior_scale['kappa_min']),'linear physical scale')
			coefficient={e:kap[key] for key,e in vis.items()}
			entry.update(X=X,Y=Y,witness_logical_bit=pred,lower_delta=lower,small_p_limit=1,
						 kappa_XY={e:coefficient[e] for e in sorted(set(X)|set(Y))})
		else:
			X=bad['mecanismos']
			check(syndrome_and_bit(g,X)==(s,1-pred) and len(set(X)-U)>=L,'published wrong-parity witness')
			entry.update(X_wrong=X,true_bit=1-pred,exterior_weight=len(set(X)-U))
		rows[str(s)]=entry
	# Illustrate the general family with a fixed logical triangle core and m neutral triangles.
	q=F(1,20);c=(1-q)**3/((1-q)**3+q**3)
	return {'rate_for_projections':'0.0005','syndromes':rows,
			'obstruction':{'core':'two detectors, one binary edge and two boundary unaries, one marked','syndrome':0,
			  'local_support':[],'L_ext':3,'max_detector_degree':2,'q':q,'single_triangle_empty_given_zero':c,
			  'delta_m_formula':'1-c^(m+1)','supremum':1,'examples':{m:1-c**(m+1) for m in (0,1,8)}}}
