"""Independent XOR algebra for the real 403-column DEM and exact local MLC checks."""
from collections import Counter, defaultdict
from fractions import Fraction as F
from functools import lru_cache
from itertools import chain
import math
import subprocess

import g4_bb72 as bb
from island_decoder import IslandDecoder
from .comun import check, graph, read, union


def exact_ratio(s, g):
	vertices=list(graph.bits(s))
	dp={0:1}
	for i,e in enumerate(g.mech):
		if e&~s:continue
		col=sum(1<<j for j,u in enumerate(vertices) if e>>u&1)
		col|=(int(g.model.mech_obs[i])&1)<<len(vertices)
		p=F(float(g.model.probs[i]))
		a,b=p.numerator,p.denominator-p.numerator
		step=defaultdict(int)
		for z,w in dp.items():
			step[z]+=b*w
			step[z^col]+=a*w
		dp=step
	target=(1<<len(vertices))-1
	return F(dp[target^(1<<len(vertices))],dp[target])


def independent(q,cols,target):
	"""Permutation cycle index of the elementary symmetric function in the XOR group algebra."""
	@lru_cache(None)
	def convolution(powers):
		if not powers:return {0:1}
		tab=defaultdict(int)
		for w,c in zip(q,cols):tab[c]+=w**powers[-1]
		out=defaultdict(int)
		for z,v in convolution(powers[:-1]).items():
			for c,w in tab.items():out[z^c]+=v*w
		return out
	def partitions(n,least=1):
		if n==0:yield ()
		for j in range(least,n+1):
			for tail in partitions(n-j,j):yield (j,)+tail
	out=[]
	for k in range(7):
		value=F(0)
		for parts in partitions(k):
			odd=tuple(j for j in parts if j%2)
			a=convolution(odd[:len(odd)//2]);b=convolution(odd[len(odd)//2:])
			if len(a)>len(b):a,b=b,a
			term=sum(t*b.get(z^target,0) for z,t in a.items())
			for j in parts:
				if j%2==0:term*=sum(x**j for x in q)
			divisor=math.prod(j**n*math.factorial(n) for j,n in Counter(parts).items())
			value+=F((-1)**(k-len(parts))*term,divisor)
		check(value.denominator==1 and value>=0,'independent XOR coefficient')
		out.append(int(value))
	return out


def verify(g,rows,screen,work):
	candidate=[s for s,(size,_,r) in rows.items() if size==8]
	below=[s for s in candidate if rows[s][2]<999]
	lo=max(below,key=lambda s:rows[s][2])
	hi=min((s for s in candidate if rows[s][2]>=999),key=lambda s:rows[s][2])
	maximum=max(candidate,key=lambda s:rows[s][2])
	low,high=screen['computed_over_true_ratio']
	check(F(rows[hi][2])/high>=999 and F(rows[lo][2])/low<999,'threshold margins')
	decoder=IslandDecoder(g.model,inner='mlc')
	ratios={s:exact_ratio(s,g) for s in [*below,hi,maximum]}
	for s,r in ratios.items():
		check((r>=999)==(rows[s][2]>=999) and low*r<=F(rows[s][2])<=high*r,'exact class sum')
	for s in (lo,hi,maximum):
		pred,acc=bb.output(decoder.decode_shot(bb.bits(s,g.n)))
		check(bool(pred and acc)==(ratios[s]>=999),'production MLC threshold')
	nu=max(graph.nulidad(s,g.near,g.boundary) for s in candidate)
	check(nu<=12 and len(below)==1080,'retained MLC nullity')
	witness=[55,78,172,211,214,308]
	syn=bb.xor(g.mech[i] for i in witness);bit=bb.xor(int(g.model.mech_obs[i]) for i in witness)
	check(syn==maximum and bit==0 and union(g.mech[i] for i in witness)==maximum,'physical eight-site witness')
	six=min(s for s,r in rows.items() if r[0]==6)
	selected=[six,lo,hi,maximum]
	small=work/'xor_cases.tsv'
	small.write_text(''.join(f'{rows[s][0]} {s%2**64} {s>>64} {rows[s][1]} {rows[s][2]}\n' for s in selected))
	q=[math.ceil(x*(1<<18)) for x in g.laws[.0005]['odds']]
	reference={s:independent(q,[e&g.halo(s) for e in g.mech],s) for s in selected}
	for order in ([],['0','reverse']):
		seen=set()
		for size in (6,8):
			out=work/'xor_output.tsv'
			subprocess.run([str(work/'masas.exe'),str(work/'dem.in'),str(small),str(out),'6',str(size),*order],check=True)
			for line in out.read_text().splitlines():
				a,b,*values=map(int,line.split());s=a+(b<<64)
				check(reference[s]==[values[4*k]+(values[4*k+1]<<64) for k in range(7)],'XOR/Newton and traversal order')
				seen.add(s)
		check(seen==set(selected),'all XOR controls')
	examples=list(chain.from_iterable(c['ejemplos_fallo_aceptado'] for c in read('g4_superficie_d7_peso5')['capas'].values()))
	ticks=[]
	for ex in examples:
		output=decoder.decode_shot(bb.bits(int(ex['sindrome']),g.n));pred,ac=bb.output(output)
		check(ac and pred!=ex['verdadero'] and int(output.ticks)<=3,'published AF regression')
		ticks.append(int(output.ticks))
	check(len(ticks)==24,'published examples')
	return {'rational_900_to_999':len(below),'ratios_exact_in_band':{str(s):ratios[s] for s in sorted(below)},
			'threshold_neighbours_and_witness':{k:{'syndrome':str(s),'ratio':ratios[s]} for k,s in zip(
				('below','above','physical_witness'),(lo,hi,maximum))},'max_screened_nullity':nu,
			'physical_witness':witness,'physical_bit':bit,'accepted_prediction':1,
			'published_AF_ticks':dict(Counter(ticks)),'independent_coefficients':reference,
			'number_independent':28,'normal_and_reverse_agree':True}
