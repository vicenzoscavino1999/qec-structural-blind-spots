"""Growth, required seed pairs, shortest-path transfer and open currents."""
from collections import Counter, defaultdict
from functools import lru_cache
from itertools import combinations
from fractions import Fraction as F
import ctypes as ct
import _ctypes
import math

from .comun import K, coefficients, graph, read, check


def structures(g):
	boundary,near=g.boundary,g.near
	sides=(g.marked,boundary^g.marked)
	catalog=set(graph.lema_r(g.n,near,boundary,g.marked,graph.distancias(g.n,near))[0])
	sealed=read('g4_cota_local')['instancias']['7']['lema_R']['uniones_hex']
	check(catalog=={int(v,16) for v in sealed} and len(catalog)==98,'Lemma R')
	good=sum(1<<v for v,b in enumerate(g.ball) if graph.nulidad(b,near,boundary)<=12)
	radius={v:graph.nulidad(g.halo(g.ball[v]),near,boundary) for v in graph.bits(good&~boundary)}
	check(len(radius)==30 and (min(radius.values()),max(radius.values()))==(15,88),'third tick')
	mixed=[r for r in catalog if all(r&side for side in sides)]
	motifs=set()
	for region in sorted(catalog):
		centers=[v for v,b in enumerate(g.ball) if not b&~region]
		for n in range(1,len(centers)+1):
			for subset in combinations(centers,n):
				z=sum(1<<v for v in subset)
				parts=graph.componentes(z,near)
				if n%2 and len(parts)==1:motifs.add(z)
				if region in mixed and g.halo(z)==region:
					check(not all(a.bit_count()%2 and a&boundary for a in parts),'mixed grown boundary island')
	check(len(mixed)==4 and all(not all(s&b for b in sides) for s in motifs),'mixed unions')
	counts=Counter(a.bit_count() for a in motifs)
	check(counts=={1:50,3:8},'odd centres')
	pairs=[]
	for a,b in combinations(sorted(motifs),2):
		if (a&boundary and b&boundary) or g.halo(a)&b:continue
		w=g.halo(a)|g.halo(b)
		if sum(graph.nulidad(z,near,boundary) for z in graph.componentes(w,near))>12:continue
		if (a|b)&boundary and not any(not w&~r for r in catalog):continue
		pairs.append((a,b,w))
	interior=sum(not ((a|b)&boundary) for a,b,w in pairs)
	check((interior,len(pairs)-interior)==(38,20),'companion pairs')
	info={'accepted_max_ticks':3,'good_interior_radius2_nullity':radius,'excluded_centres':g.n-good.bit_count(),
		  'lemma_R_count':len(catalog),'mixed_unions':sorted(mixed),'mixed_from_boundary_odds':0,
		  'odd_motifs':sorted(motifs),'pairs_interior_interior':interior,'pairs_interior_boundary':len(pairs)-interior,
		  'pairs_a_b_closed_neighbourhood':pairs,'max_pair_rows':max(w.bit_count() for a,b,w in pairs)}
	return good,sorted(motifs),pairs,info


def polyprod(a,b):
	return [sum(x*b[k-i] for i,x in enumerate(a[:k+1])) for k in range(K+1)]


def divide(a,b):
	check(b[0]==1,'unit polynomial')
	q=[]
	for k in range(K+1):
		q.append(a[k]-sum(b[j]*q[k-j] for j in range(1,k+1)))
	return q


def without_linear(z,w):
	p=[z[0]]
	for x in z[1:]:p.append(x-w*p[-1])
	return p


def walsh(values):
	step=1
	while step<len(values):
		for lo in range(0,len(values),2*step):
			for j in range(lo,lo+step):
				a,b=values[j],values[j+step]
				values[j],values[j+step]=a+b,a-b
		step*=2
	return values


def pair_coefficients(g,q,pairs):
	powers=[[x**j for x in q] for j in range(K+1)]
	totals=[sum(row) for row in powers]
	def marginal(on,area):
		sites=list(graph.bits(area)); size=1<<len(sites)
		mask={v:1<<j for j,v in enumerate(sites)}
		target=sum(mask[v] for v in graph.bits(on))
		cols=[sum(mask.get(v,0) for v in ds) for ds in g.model.mech_dets]
		signed={}
		for j in range(1,K+1,2):
			row=[0]*size
			for col,x in zip(cols,powers[j]):row[col]+=x
			signed[j]=walsh(row)
		acc=[0]*(K+1)
		for t in range(size):
			ps=[0]+[signed[j][t] if j%2 else totals[j] for j in range(1,K+1)]
			es=[1]
			for j in range(1,K+1):
				v=sum((1 if h%2 else -1)*ps[h]*es[j-h] for h in range(1,j+1))
				check(v%j==0,'Newton division');es.append(v//j)
			sign=(-1)**((t&target).bit_count()%2)
			for j,v in enumerate(es):acc[j]+=sign*v
		check(all(v>=0 and v%size==0 for v in acc),'Walsh inverse')
		return [v//size for v in acc]
	check(marginal(0,0)==coefficients(q),'unconditioned normalization')
	result=[0]*(K+1)
	for a,b,w in pairs:
		result=[v+x for v,x in zip(result,marginal(a|b,w))]
	return result


class Mask(ct.Structure):
	_fields_=[('lo',ct.c_uint64),('hi',ct.c_uint64)]
	@classmethod
	def make(cls,s):
		return cls(s%2**64,s>>64)


def open_currents(g,good,motifs,work):
	lib=ct.CDLL(str(work/'corriente.dll'))
	try:
		return _current_profiles(g,good,motifs,lib)
	finally:
		_ctypes.FreeLibrary(lib._handle)


def _current_profiles(g,good,motifs,dll):
	ptr=ct.POINTER(Mask); word=ct.c_uint64; mk=Mask.make
	dll.config_collar.argtypes=[ptr,Mask,Mask,Mask,Mask,ptr,ct.c_int]
	dll.label_seeds.argtypes=[Mask];dll.current_reset.argtypes=[]
	dll.add_edge.argtypes=[Mask,ct.c_uint,ct.c_int];dll.current_edge.argtypes=[Mask]
	dll.current_masses.argtypes=[ct.c_int,ct.POINTER(word)]
	q=[math.ceil(o*2**16) for o in g.laws[.0005]['odds']]
	profiles={};domains=[];totals=[]
	for sign,side in enumerate((g.marked,g.boundary^g.marked)):
		layer=[5-j if sign else j for j in g.layer]
		scope=[e for e,t in enumerate(g.model.mech_dets) if min(layer[d] for d in t)<2]
		domains.append(set(scope));totals.append(coefficients([q[e] for e in scope]))
		for width in (2,3):
			area=sum(1<<v for v in range(g.n) if layer[v]<width)
			dll.config_collar((Mask*g.n)(*map(mk,g.near)),mk((1<<g.n)-1),mk(area),mk(side),mk(good),
							  (Mask*len(motifs))(*map(mk,motifs)),len(motifs))
			dll.label_seeds(mk(g.boundary));dll.current_reset()
			for e in scope:
				z=g.mech[e];dll.add_edge(mk(z),q[e],bool(z&side and z.bit_count()==1));dll.current_edge(mk(z))
			keep=[0]*(K+1)
			for skip in range(1<<width):
				pp=coefficients([q[e] for e in scope if all(not(skip>>layer[v]&1) for v in g.model.mech_dets[e])])
				for k,x in enumerate(pp):keep[k]+=(-1)**(skip.bit_count()%2)*x
			for k in range(5):
				check(totals[sign][k]<1<<64,'current accumulator capacity')
				out=(word*2)();dll.current_masses(k,out)
				check(sum(out)==totals[sign][k],'current normalization');keep[k]=out[1]
			profiles[sign,width]=keep
	check(not(domains[0]&domains[1]) and [len(s) for s in domains]==[156,156],'two disjoint ends')
	mid=coefficients([w for e,w in enumerate(q) if e not in domains[0]|domains[1]])
	check(polyprod(polyprod(*totals),mid)==coefficients(q),'three-piece normalization')
	ans={}
	for k in range(6,K+1):
		bins=0
		for i in range(k+1):
			for j in range(k-i+1):
				h=k-i-j;width=2 if h else 3
				bins+=profiles[0,width][i]*profiles[1,width][j]*mid[h]
		ans[k]=bins
	return ans,{'scale':2**16,'domains':[156,91,156],'central_polynomial':mid,
				'retained':{f'{s}_{w}':v for (s,w),v in profiles.items()},'end_polynomials':totals}


def path_coefficients(g,q):
	m,n,near,M,dm=g.model,g.n,g.near,g.marked,g.layer
	U=g.boundary^M
	poly=coefficients(q)
	edge_index={}
	for i,ds in enumerate(m.mech_dets):
		edge_index[tuple(ds)]=edge_index[tuple(reversed(ds))]=i
	priors=[F(float(p))/(1-F(float(p))) for p in m.probs]
	# Positive witness bound on non-geodesic chordless all-lit paths.
	edges={}; local=[[] for _ in range(n)]
	for i,t in enumerate(m.mech_dets):
		for v in t:local[v].append(q[i])
		if len(t)==2:edges[t]=q[i];edges[t[::-1]]=q[i]
	inc=[sum(x) for x in local];expected=[coefficients(x,K) for x in local]
	adj=[list(graph.bits(z)) for z in near]
	d={((v,),0,0):1 for v in graph.bits(M)}
	walks=[[0]*(K+1) for _ in range(2*K+1)]
	for length in range(1,2*K+1):
		nxt=defaultdict(int)
		for (path,lflag,used),wt in d.items():
			v=path[-1];prev=edges[path[-2],v] if len(path)>1 else 0
			if (1<<v)&U:
				r=used+(lflag==0)
				if length!=6:
					for k in range(max(r,(length+1)//2),K+1):
						walks[length][k]+=wt*(inc[v]-prev if not lflag else 1)*poly[k-r]
				continue
			if length==2*K:continue
			for w in adj[v]:
				if M>>w&1 or w in path or any(near[w]>>a&1 for a in path[:-1]):continue
				if length+1+5-dm[w]>2*K:continue
				z=edges[v,w];suf=(*path[-2:],w)
				for rflag in (0,1):
					private=lflag==rflag
					k=used+rflag+private
					if k<=K:nxt[suf,rflag,k]+=wt*(z if rflag else 1)*(inc[v]-prev-z if private else 1)
		d=nxt
	# Exact path parities via a two-state transfer and the polynomial of all exterior completions.
	@lru_cache(None)
	def private_poly(v,left,right):
		a=without_linear(without_linear(expected[v],left),right)
		assert all(x>=0 for x in a)
		return a
	geos=[0]*(K+1);count=0
	def geodesic(path):
		nonlocal count
		v=path[-1]
		if len(path)<6:
			for w in adj[v]:
				if dm[w]==dm[v]+1:geodesic(path+[w])
			return
		count+=1;links=[edges[a,b] for a,b in zip(path,path[1:])]
		cover=[1]+[0]*K;state=[[1]+[0]*K,[0]*(K+1)]
		for i,v in enumerate(path):
			right=links[i] if i<5 else 0
			pv=private_poly(v,links[i-1] if i else 0,right);cover=polyprod(cover,pv)
			if right:cover=[x+(right*cover[k-1] if k else 0) for k,x in enumerate(cover)]
			step=[[0]*(K+1),[0]*(K+1)]
			for lflag in (0,1):
				for rflag in range(2 if right else 1):
					for h,x in enumerate(state[lflag]):
						if not x:continue
						for j in range(int(lflag==rflag),K+1-h-rflag,2):
							step[rflag][h+j+rflag]+=x*pv[j]*(right if rflag else 1)
			state=step
		out=divide(poly,cover);assert all(x>=0 for x in out) and polyprod(out,cover)==poly
		val=polyprod(out,state[0])
		# The only two affine solutions on the induced six-vertex path.
		zeros=math.prod(priors[edge_index[a,b]] for a,b in zip(path[::2],path[1::2]))
		ones=priors[edge_index[path[0],]]*priors[edge_index[path[-1],]]
		ones*=math.prod(priors[edge_index[a,b]] for a,b in zip(path[1:5:2],path[2:5:2]))
		check(ones<999*zeros,'isolated mixed path accepts class one')
		for k in range(3,K+1):geos[k]+=val[k]
	for v in graph.bits(M):geodesic([v])
	check(count==6301,'geodesic count')
	return geos,[sum(row[k] for row in walks) for k in range(K+1)]
