"""Exact arithmetic, geometry and temporary native builds for the two surface certificates."""
from dataclasses import dataclass
from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR, localcontext
from fractions import Fraction as F
from hashlib import sha256
from pathlib import Path
import json
import math
import os
import shutil
import subprocess

import g4_cota_local as graph
import g4_superficie_d7_peso5 as surface

ROOT = Path(__file__).resolve().parents[1]
SRC = Path(__file__).resolve().parent
K = 8
RATE = '0.0005'


def read(name):
	return json.loads((ROOT / 'results' / (name + '.json')).read_bytes(), parse_float=Decimal)


def check(condition, message):
	if not condition:
		raise ArithmeticError(message)


def directed(x, up, digits=15):
	with localcontext() as ctx:
		ctx.prec = digits
		ctx.rounding = ROUND_CEILING if up else ROUND_FLOOR
		return str(Decimal(x.numerator) / Decimal(x.denominator))


def serialize(obj):
	if isinstance(obj, F):
		return {'n': str(obj.numerator), 'd': str(obj.denominator),
				'decimal': [directed(obj, False), directed(obj, True)]}
	if isinstance(obj, dict):
		return {str(k): serialize(v) for k,v in obj.items()}
	if isinstance(obj, (list, tuple)):
		return [serialize(v) for v in obj]
	return obj


def canonical(obj):
	return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def digest(path):
	return sha256(path.read_bytes()).hexdigest()


def coefficients(weights, degree=K):
	result = [1] + [0]*degree
	for w in weights:
		for k in range(degree, 0, -1):
			result[k] += w * result[k-1]
	return result


def weight_law(law):
	den = law['den']
	q = [int(den*x) for x in law['odds']]
	check(all(F(v,den)==x for v,x in zip(q,law['odds'])), 'weight denominator')
	p = [law['base']*F(x,den**k) for k,x in enumerate(coefficients(q))]
	check(1-sum(p[:6])==law['cola6'], 'sealed weight tail')
	return p


def union(masks):
	out=0
	for mask in masks:
		out |= mask
	return out


@dataclass
class Geometry:
	model: object
	laws: dict
	n: int
	near: list
	boundary: int
	marked: int
	layer: list
	ball: list
	mech: list

	def halo(self, mask):
		return union(self.ball[v] for v in graph.bits(mask))


def geometry():
	model,laws,*_ = surface.ley()
	n,near,boundary,marked = graph.grafo(model)
	distances = graph.distancias(n,near)
	layer = [min(row[i] for i in graph.bits(marked)) for row in distances]
	opposite = [min(row[i] for i in graph.bits(boundary^marked)) for row in distances]
	mech = [sum(1<<v for v in e) for e in model.mech_dets]
	check(n==96 and len(mech)==403 and len(set(mech))==403, 'frozen surface DEM')
	check(all(a+b==5 for a,b in zip(layer,opposite)) and [layer.count(j) for j in range(6)]==[16]*6, 'layers')
	check(all(max(layer[v] for v in e)-min(layer[v] for v in e)<=1 for e in model.mech_dets), 'adjacent layers')
	check(all(bool(int(model.mech_obs[i]))==(e.bit_count()==1 and bool(e&marked)) for i,e in enumerate(mech)), 'boundary labels')
	return Geometry(model,laws,n,near,boundary,marked,layer,[v|(1<<i) for i,v in enumerate(near)],mech)


def compile_native(work):
	"""MSVC x64. All intermediates and products stay in a new temporary directory."""
	vswhere=Path(os.environ['ProgramFiles(x86)'])/'Microsoft Visual Studio/Installer/vswhere.exe'
	vs=Path(subprocess.check_output([str(vswhere),'-latest','-products','*','-requires',
		'Microsoft.VisualStudio.Component.VC.Tools.x86.x64','-property','installationPath'],text=True).strip())
	setup=vs/'VC/Auxiliary/Build/vcvars64.bat'
	env_raw=subprocess.check_output(f'call "{setup}" >nul && set',shell=True,encoding='mbcs')
	env=dict(line.split('=',1) for line in env_raw.splitlines() if '=' in line and not line.startswith('='))
	cl=shutil.which('cl',path=next(v for k,v in env.items() if k.upper()=='PATH'))
	if not cl: raise FileNotFoundError('MSVC x64 cl.exe')
	for stem in ('censo','masas','corriente'):
		lib=stem=='corriente'
		flags=['/LD'] if lib else []
		dest=work/(stem+('.dll' if lib else '.exe'))
		subprocess.run([cl,'/nologo','/O2','/fp:strict','/EHsc','/std:c++20',*flags,'/I'+str(ROOT),
						str(SRC/(stem+'.cpp')),'/Fe:'+str(dest)],cwd=work,env=env,check=True)
	return Path(cl).parents[3].name
