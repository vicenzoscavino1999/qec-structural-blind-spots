"""Deterministic heavy residual and conditional comparisons at equal acceptance."""
from fractions import Fraction as F
import math
import g4_d5_igual_aceptacion as equal
from .comun import RATE, check, coefficients, read, weight_law
from .estructura import structures, pair_coefficients, path_coefficients, open_currents
from .soportes import run_jobs, physical_intervals
from .controles import verify


def g4_mass(layers,k,kind):
	layer=layers[str(k)]
	return tuple(F(int(v),2**layer['unidades_masa_bits']) for v in layer['masas_exactas'][RATE][kind])


def equal_risk(law,heavy,light,tail,d7):
	d5=read('g4_d5_igual_aceptacion');factors=read('b2_factores_r')
	d5accept=read('g4_d5_igual_aceptacion_aceptacion');d5fail=read('g4_d5_igual_aceptacion_fallo')
	check(d5['completo'] and d5fail['id_corrida']==d5['id_corrida']==d5accept['id_corrida'],'frozen d5 campaign')
	d5law=d5accept['ley']['por_tasa'][RATE]
	base5,den5=F(d5law['base']),int(d5law['den'])
	cal=d5['calibracion'][RATE];T5=F(cal['cola']);K5=F(cal['K0_aceptacion_enumerada'])
	check(T5==F(d5law['cola6']),'d5 tail')
	def fail5(label,idx=None):
		total=F(0)
		for k in range(1,6):
			item=d5fail['capas'][str(k)]['masas_enteras'][RATE][label]
			total+=base5*F(int(item if idx is None else item[idx]),den5**k)
		return total
	F5=fail5('aceptado_fallido')
	by_score=[fail5('R1_fallidas',j) for j in range(len(cal['vertices']['R1'])-1)]
	by_size=[fail5('R2_fallidas',j) for j in range(len(cal['vertices']['R2'])-1)]
	check(sum(by_score)==sum(by_size)==F5,'d5 disjoint levels')
	vfail={'R0':[F5,F(0)],'R1':equal.curva(F5,by_score),'R2':equal.curva(F5,by_size[::-1])}
	vkeep={k:[F(v) for v in vs] for k,vs in cal['vertices'].items()}
	layers=d7['capas']
	def mass(label,side):
		return sum(g4_mass(layers,k,label)[side] for k in range(1,6))
	fl,fu=(mass('aceptado_fallido',i) for i in range(2))
	cl,cu=(law['base']+mass('aceptado_correcto',i) for i in range(2))
	scales={}
	for name in ('d5','d7'):
		rec=factors['instancias'][name]['tasas'][RATE]
		rn,rx=F(rec['R_min_usado']),F(rec['R_max_usado'])
		check(rec['cubre'] and 0<rn<=F(rec['R_min_certificado'][0])<=1<=F(rec['R_max_certificado'][1])<=rx,'B2 transport')
		target=cal if name=='d5' else d7['ley']['frente_a_ley_del_circuito'][RATE]
		check((rn,rx)==(F(target['R_min']),F(target['R_max'])),'same G4 transport')
		scales[name]=[rn,rx]
	out={'G4_mass_le5':{'correct':[cl,cu],'wrong':[fl,fu]},'transport_B2':scales,'laws':{}}
	for key in ('ley_dem','ley_circuito'):
		s5,s7=(scales['d5'],scales['d7']) if key=='ley_circuito' else ((F(1),F(1)),(F(1),F(1)))
		lo=s7[0]*(cl+fl);hi=min(F(1),s7[1]*(cu+fu+tail))
		joint=[s7[0]*fl,s7[1]*(fu+light+heavy)]
		risk=[joint[0]/hi,joint[1]/lo]
		old=d5['evaluacion'][RATE]['comparaciones'][key]
		bounds=list(map(F,old['aceptacion_d7']))
		check(bounds[0]<=lo<=hi<=bounds[1] and s5[0]*K5>=hi and old['d5_alcanza'],'equal acceptance reachable')
		outrow={'acceptance_d7':[lo,hi],'joint_failure_d7':joint,'risk_d7':risk,'rules':{}}
		for rule,curve in vkeep.items():
			check(curve[-1]==0 and curve[0]==K5,'d5 curve endpoints')
			xs=equal.candidatos(curve,lo,hi,T5,*s5)
			v=[equal.banda_riesgo(curve,vfail[rule],x,T5,*s5) for x in xs]
			left=min(y[0] for y in v)
			right=min(max(y[1] for y in v),max(y[2] for y in v))
			oldleft,oldright=map(F,old['reglas'][rule]['riesgo_d5_en_todo_el_rango_compatible'])
			check(oldleft<=left<=right<=oldright,'d5 certified band')
			check(left>risk[1] and left/risk[1]>=F('2.90'),'equal-risk separation')
			outrow['rules'][rule]={'risk_d5':[left,right],'factor_lower':left/risk[1],
								  'gap_lower':left-risk[1],'extremal_acceptance_candidates':xs}
		out['laws'][key]=outrow
	return out


def run(g,work,processes):
	law=g.laws[.0005];base=law['base'];q=[math.ceil(x*2**18) for x in law['odds']]
	size=weight_law(law)
	good,motifs,pairs,structure=structures(g)
	pair=pair_coefficients(g,q,pairs)
	geo,longer=path_coefficients(g,q)
	current,profiles=open_currents(g,good,motifs,work)
	rows,one,many,census=run_jobs(work,g,processes)
	controls=verify(g,rows,census['screen'],work)
	intervals=physical_intervals(g,rows,work)
	d7=read('g4_superficie_d7_peso5')
	light=F(read('g4_cota_local')['instancias']['7']['termino_ligero'][RATE]['U_ligera_DEM_exacta'])
	b={j:(size[j]-g4_mass(d7['capas'],j,'aceptado_correcto')[0])/base for j in (1,2)}
	terms={};f={};cut={}
	for k in (6,7,8):
		unit=base/2**(18*k)
		higher=geo[k]-sum(many[cat,k] for cat in range(6,11))
		check(higher>=0,'nonnegative unclassified incidence')
		shortest=(higher+one[10,k])*unit
		components={'interior_pair':pair[k]*unit,'open_current':base*F(current[k],2**(16*k)),
					'longer_paths':longer[k]*unit,'geodesic':shortest}
		f[k]=sum(components.values())
		terms[k]={**components,'accepted_failure_upper':f[k],'raw_geodesic':geo[k]*unit,
				  'uncovered_geodesic':higher*unit,'retained_tracked_eight':one[10,k]*unit}
		nonneutral=sum(f[w]*sum(b[j] for j in range(1,k-w+1)) for w in f)
		tail=1-sum(size[:k+1])
		cut[k]={'accepted_failure_sum':sum(f.values()),'non_neutral_background':nonneutral,'tail':tail,
				'upper':sum(f.values())+nonneutral+tail}
	heavy=cut[8]['upper'];T6=1-sum(size[:6])
	check(heavy==min(r['upper'] for r in cut.values()) and heavy<=F('7.22057e-8'),'audited ceiling')
	high_tail=1-sum(weight_law(g.laws[.002]))
	check(high_tail>F('9.8e-6'),'T9 barrier at higher rate')
	return {'distance':7,'rounds':3,'sector':'Z','physical_rate':RATE,'MLC_prior':'0.002','threshold':'1/1000','nullity_cap':12,
			'exact_DEM_base':base,'weight_probabilities_0_to_8':size,'structure':structure,'currents':profiles,
			'census':census,'controls':controls,'physical_intervals':intervals,'layers':terms,'non_neutral_normalized':b,
			'cutoffs':cut,'U_heavy_upper':heavy,'U_light_upper':light,'T6':T6,'T6_over_upper':T6/heavy,
			'equal_acceptance':equal_risk(law,heavy,light,T6,d7),'T9_at_0.002_only':high_tail}
