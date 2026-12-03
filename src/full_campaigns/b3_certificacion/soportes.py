"""Exact positive coefficients on the closed neighbourhood of each possible component."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction as F
from pathlib import Path
import math
import subprocess

from .comun import check, coefficients, graph, union


def write_input(g,path,bits,rounding):
	q=[rounding(o*(1<<bits)) for o in g.laws[.0005]['odds']]
	with path.open('w',encoding='ascii') as f:
		print(*g.layer,file=f)
		for i,ds in enumerate(g.model.mech_dets):
			p=F(float(g.model.probs[i]))
			# Correctly rounded positive binary64 input, losslessly round-tripped by the C++ reader.
			print(ds[0],ds[-1] if len(ds)==2 else -1,q[i],format(float(p/(1-p)),'.17g'),file=f)
	return q


def cases(path):
	rows={}
	for line in path.read_text().splitlines():
		size,lo,hi,count,r=line.split()
		rows[int(lo)+(int(hi)<<64)]=(int(size),int(count),float(r))
	return rows


def run_jobs(work, g, processes):
	data=work/'dem.in'
	q=write_input(g,data,18,math.ceil)
	# A history at weight k has at most 2k lit vertices. AM-GM bounds its geodesic multiplicity.
	for k in range(6,9):
		a,b=divmod(2*k,6)
		check(coefficients(q,k)[k]*a**(6-b)*(a+1)**b<2**128,'128-bit census bound')
	check(coefficients(q,3)[3]<2**64,'64-bit elementary sums')
	meta=subprocess.check_output([str(work/'censo.exe'),str(data)],cwd=work,text=True).split()
	rows=cases(work/'casos.tsv')
	file=work/'soportes.bin'
	length,rem=divmod(file.stat().st_size,24)
	check(rem==0,'native catalogue layout')
	def chunk(j):
		lo,hi=j*length//processes,(j+1)*length//processes
		out=work/f'chunk_{j}'
		subprocess.run([str(work/'masas.exe'),str(data),str(file),str(out),'6','0',str(lo),str(hi-lo)],check=True)
		return out
	with ThreadPoolExecutor(processes) as pool:
		parts=list(pool.map(chunk,range(processes)))
	one=Counter();many=Counter();counts=Counter();pairs=Counter()
	for part in parts:
		for line in part.read_text().splitlines():
			cat,k,num,mult,lo,hi,ml,mh=map(int,line.split())
			if k==6:counts[cat]+=num;pairs[cat]+=mult
			one[cat,k]+=lo+(hi<<64);many[cat,k]+=ml+(mh<<64)
	check(dict(counts)=={6:6301,7:129172,8:1655991,9:1080,10:35029},'component counts')
	check(sum(pairs[t] for t in (8,9,10))==2497457 and pairs[9]+pairs[10]==45971,'path multiplicity')
	u=F(1,2**53)
	terms,factors=map(int,meta[:2])
	pr=[F(float(p))/(1-F(float(p))) for p in g.model.probs]
	check(max(pr)<1 and (min(pr)*(1-u))**20*(1-u)**20>F(1,2**1022),'normal-range products')
	check(terms<=128 and factors<=20,'positive expression length')
	# Input roundings, multiplications, positive sum, then one division.
	low=(1-u)**169/(1+u)**168
	high=(1+u)**169/(1-u)**168
	screen=F(float(meta[2]));first=F(float(meta[3]))
	check(screen/low<900 and first/high>=900 and 900/low<999,'ratio screening margin')
	report={'counts':dict(counts),'path_support_pairs':dict(pairs),'kind':{
		6:'six',7:'seven',8:'eight below 900',9:'eight in [900,999)',10:'eight at or above 999'},
		'scale':2**18,'integer_coefficients':{t:{k:[one[t,k],many[t,k]] for k in (6,7,8)} for t in counts},
		'coefficient_order':['single occurrence','with path multiplicity'],
		'screen':{'unit_roundoff':u,'max_observed_terms_per_class':terms,'max_internal_factors':factors,
				  'computed_over_true_ratio':[low,high],'relative_error_upper':max(1-low,high-1),
				  'max_below_900_binary64_as_rational':screen,'min_above_900_binary64_as_rational':first,
				  'upper_true_ratio_if_computed_below_900':900/low}}
	return rows,one,many,report


def physical_intervals(g,rows,work):
	# Each integer endpoint below is multiplied by the common exact B0 / 2**(bits*k).
	retained=sorted(s for s,(n,_,r) in rows.items() if n==8 and r>=999)
	ledger={s:[] for s in retained};rates={};factors={}
	for k,bits in ((6,23),(7,21)):
		unit=g.laws[.0005]['base']/2**(bits*k)
		factors[k]=unit
		ends=[]
		for side,rounding in [('low',math.floor),('high',math.ceil)]:
			data=work/f'physical_{k}_{side}.in'
			q=write_input(g,data,bits,rounding)
			check(min(q)>0 and coefficients(q,k)[k]<2**128 and coefficients(q,3)[3]<2**64,'physical accumulator capacity')
			output=work/'physical.tsv'
			subprocess.run([str(work/'masas.exe'),str(data),str(work/'casos.tsv'),str(output),str(k),'8'],check=True)
			seen=set();total=0
			with output.open() as stream:
				for line in stream:
					a,b,*values=map(int,line.split());s=a+(b<<64)
					if s in ledger:
						value=values[4*k]+(values[4*k+1]<<64)
						check(s not in seen,'duplicate component')
						total+=value;ledger[s].append(value);seen.add(s)
			check(seen==ledger.keys(),'missing component')
			ends.append(unit*total)
		rates[k]=ends
	check(all(a<=b and c<=d for a,b,c,d in ledger.values()),'directed per-component brackets')
	return {'union_probability_by_weight':rates,'exact_unit_by_weight':factors,
			'columns':['support decimal mask','number of geodesics','lo6','hi6','lo7','hi7'],
			'rows':[[str(s),rows[s][1],*ledger[s]] for s in retained]}
