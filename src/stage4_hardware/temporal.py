"""Temporal robustness of sealed Block 4 checkpoints. This program only reads predictions."""
from __future__ import annotations

from fractions import Fraction
from functools import lru_cache
import hashlib
import json

import numpy as np
from scipy.stats import beta

SEED, REPS = 420261, 10000
BLOCKS = (1000, 500)
METHODS = ('islas', 'comparador')
NAMES = {
    'w3Z10':'Willow d=3 Z T=10', 'w3X10':'Willow d=3 X T=10',
    'w5Z10':'Willow d=5 Z T=10', 'w5X10':'Willow d=5 X T=10',
    'w7Z1':'Willow d=7 Z T=1', 'w7X1':'Willow d=7 X T=1', 'w7Z10':'Willow d=7 Z T=10',
    'k4Z1':'Kunlun [[18,4,4]] Z T=1', 'k4X1':'Kunlun [[18,4,4]] X T=1',
    'k6Z1':'Kunlun [[18,6,3]] Z T=1', 'k6X1':'Kunlun [[18,6,3]] X T=1', 'k4Z2':'Kunlun [[18,4,4]] Z T=2',
}

def require(test, message):
    if not test:
        raise ValueError(message)

def digest(data):
    return hashlib.sha256(data).hexdigest()

def count(mask):
    return int(np.count_nonzero(mask))

def verify_totals(rows, ref, label):
    def rate(record, k, n):
        require((record['k'], record['n'], record['tasa']) ==
                (int(k), int(n), k / n if n else None), label + ' k/n')
    n = len(rows)
    accepted = rows['acc'].astype(bool)
    a = rows[accepted]
    require(n == ref['n'], label + ' N')
    rate(ref['aceptacion'], len(a), n)
    for name, r in (('sin_postseleccion',rows), ('aceptados',a)):
        i, c = r['pred'] != r['y'], r['comp'] != r['y']
        table = [[count(~i & ~c), count(~i & c)], [count(i & ~c), count(i & c)]]
        saved = ref[name]
        require(table == saved['tabla_2x2'] and len(r) == saved['n'] and
                count(r['pred'] != r['comp']) == saved['prediccion_logica_distinta'] and
                [saved['solo_falla_islas'], saved['solo_falla_comparador']] == [table[1][0],table[0][1]],
                label + ' concordancia ' + name)
        rate(saved['islas'], count(i), len(r))
        rate(saved['comparador'], count(c), len(r))
    reject = rows[~accepted]
    nu, fb, high = reject['nu'] > 12, reject['fb'] != 0, reject['high'] != 0
    reasons = dict(total=len(reject), nulidad_mayor_12=count(nu), solo_pfail_mayor_1e_3=count(~nu & ~fb & high),
                   otro_fallback=count(~nu & fb), fallback_total=count(fb), nulidad_y_otra_isla_con_pfail_alta=count(nu & high))
    require(reasons == ref['rechazos'], label + ' rechazos')
    require(np.array_equal(accepted,(rows['nu'] <= 12) & (rows['fb'] == 0) & (rows['high'] == 0)), label + ' máscara G4')
    require(np.array_equal(rows['size'] == 0,rows['nz'] == 0), label + ' síndrome e isla vacíos')
    zero, blind, err, nonempty = a['zero'] != 0, a['blind'] != 0, a['pred'] != a['y'], a['nz'] != 0
    pc = ref['punto_ciego']
    for field, mask in (('pfail_cero_entre_aceptados',zero),('pfail_positivo_entre_aceptados',~zero),('estructural_entre_aceptados',blind)):
        rate(pc[field], count(mask), len(a))
    for field, mask in (('fallos_cero_entre_fallos_aceptados',zero),('fallos_estructurales_entre_fallos_aceptados',blind)):
        rate(pc[field],count(mask & err),count(err))
    rate(pc['riesgo_islas_pfail_cero'],count(zero & err),count(zero))
    rate(pc['riesgo_islas_pfail_positivo'],count(~zero & err),count(~zero))
    for field, value in [('rango_cotejado',len(a)),('cero_no_estructural',count(zero & ~blind)),
                         ('estructural_no_cero',count(blind & ~zero)),('fallos_cero_con_sindrome_no_nulo',count(zero & err & nonempty)),
                         ('fallos_estructurales_con_sindrome_no_nulo',count(blind & err & nonempty))]:
        require(pc[field] == value, label + ' ' + field)
    by_size = ref['tamano_max_isla_detectores']
    require(set(by_size) == {str(int(i)) for i in np.unique(rows['size'])}, label + ' tamaños')
    for s, entry in by_size.items():
        group = a[a['size'] == int(s)]
        require(entry['filas'] == count(rows['size'] == int(s)) and entry['aceptados'] == len(group), label + ' denominadores por tamaño')
        for method, field in zip(METHODS,('pred','comp')):
            rate(entry[method],count(group[field] != group['y']),len(group))

# Rates are fractions in the JSON. Results with no observations are explicitly null.
@lru_cache(maxsize=None)
def cp(k,n,alpha=.05):
    if not n:
        return None
    return [0. if k == 0 else float(beta.ppf(alpha/2,k,n-k+1)),
            1. if k == n else float(beta.isf(alpha/2,k+1,n-k))]

def rate(k,n):
    k,n = int(k),int(n)
    return {'k':k,'n':n,'tasa':k/n if n else None,'IC95_CP':cp(k,n)}

def relative(k,n,kref,nref):
    if not n or not nref:
        return {'valor':None,'estado':'estrato_vacio'}
    if kref == 0:
        return {'valor':'+inf' if k else None,'estado':'infinita' if k else 'ambos_riesgos_cero'}
    exact = Fraction(int(k)*int(nref),int(n)*int(kref))
    return {'valor':float(exact),'fraccion':str(exact),'estado':'finita'}

def counts(rows,selected):
    r = rows[selected]
    i,c = r['pred'] != r['y'], r['comp'] != r['y']
    b,other = count(i & ~c), count(~i & c)
    n = len(r)
    return {'n':n,'islas':rate(count(i),n),'comparador':rate(count(c),n),'b':b,'c':other,
            'delta_R':(b-other)/n if n else None}

# Each acquisition index contributes a triple (rows, Island errors, comparator errors)
# for each population. Prefix differences give an entire contiguous window in O(1).
GROUPS = ('todos','aceptados','cero','positivo_aceptado','positivo_definido')
def prefix_counts(rows,population):
    idx = rows['idx'].astype(np.int64)
    require(len(idx) == 0 or np.all(idx[1:] > idx[:-1]), 'Orden de adquisición')
    accepted,zero,defined = rows['acc'] != 0, rows['zero'] != 0, rows['fb'] == 0
    require(not np.any(zero & ~accepted), 'Score cero fuera de la máscara G4')
    masks = (np.ones(len(rows),bool),accepted,accepted & zero,accepted & ~zero,defined & ~zero)
    pref = np.zeros((population+1,len(GROUPS),3),dtype=np.int32)
    i,c = rows['pred'] != rows['y'], rows['comp'] != rows['y']
    for g,mask in enumerate(masks):
        pref[idx+1,g,:] = np.column_stack((mask, mask & i, mask & c))
    np.cumsum(pref,axis=0,dtype=np.int32,out=pref)
    return pref

def block_draws(population,size,cell_number):
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence(SEED,spawn_key=(cell_number,size))))
    full,remainder = divmod(population,size)
    starts = rng.integers(0,population-size+1,size=(REPS,full),dtype=np.int32)
    tail = rng.integers(0,population-remainder+1,size=REPS,dtype=np.int32) if remainder else None
    return starts,tail

def bootstrap_totals(pref,size,draw):
    population = len(pref)-1
    starts,tail = draw
    remainder = population % size
    boot = np.empty((REPS,len(GROUPS),3),np.int32)
    # At most 128 replicates of windows in memory at once; every rate uses the same draws.
    for a in range(0,REPS,128):
        sl = slice(a,min(a+128,REPS))
        ix = starts[sl]
        summed = (pref[ix+size]-pref[ix]).sum(axis=1,dtype=np.int32)
        if remainder:
            ix_tail = tail[sl]
            summed += pref[ix_tail+remainder]-pref[ix_tail]
        boot[sl] = summed
    return boot

def divide(a,b):
    a,b = np.asarray(a),np.asarray(b)
    return np.divide(a,b,out=np.full(a.shape,np.nan),where=b!=0)

def extended_number(value):
    return '+inf' if np.isposinf(value) else float(value)

def boot_ci(x):
    vals = np.sort(x[~np.isnan(x)])
    n = len(vals)
    # Inverse empirical CDF, no interpolation; +infinity is a legitimate RR endpoint.
    limits = [extended_number(vals[(p*n+39)//40-1]) for p in (1,39)] if n else None
    return {'IC95':limits,'validas':n,'indefinidas':len(x)-n,'infinitas':count(np.isposinf(vals))}

def drift(pref):
    population = len(pref)-1
    cut = population//2
    def segment(lo,hi):
        a = pref[hi]-pref[lo]
        item = {'idx_inicio':lo,'idx_fin_exclusivo':hi}
        for g,name in enumerate(GROUPS[:2]):
            n,i,c = map(int,a[g])
            item[name] = {'n':n,'k_islas':i,'k_comparador':c,'riesgo_islas':i/n if n else None,
                          'riesgo_comparador':c/n if n else None,'delta_R':(i-c)/n if n else None}
        item['retencion'] = a[1,0].item()/a[0,0].item() if a[0,0] else None
        return item
    complete = [segment(lo,lo+1000) for lo in range(0,population-999,1000)]
    partial = segment(population//1000*1000,population) if population%1000 else None
    sd = {}
    for name in GROUPS[:2]:
        stats = {}
        for field in ('riesgo_islas','riesgo_comparador','delta_R'):
            vals = [b[name][field] for b in complete if b[name][field] is not None]
            stats[field] = {'bloques_validos':len(vals),'sd':float(np.std(vals,ddof=1)) if len(vals)>1 else None}
        sd[name] = stats
    return {'primera_mitad':segment(0,cut),'segunda_mitad':segment(cut,population),'sd_entre_bloques_B1000':sd,
            'bloques_completos_B1000':complete,'cola_incompleta_B1000':partial}

def build_temporal(rows,pref,draws):
    acc = rows['acc'] != 0
    a1 = {'todos':counts(rows,np.ones(len(rows),bool)),'aceptados':counts(rows,acc),'deriva':drift(pref)}
    a2 = {}
    for population,group in [('aceptados',3),('con_pfail_definido',4)]:
        result = {}
        for j,method in enumerate(METHODS,1):
            n0,k0 = int(pref[-1,2,0]),int(pref[-1,2,j])
            n1,k1 = int(pref[-1,group,0]),int(pref[-1,group,j])
            zero,positive = rate(k0,n0),rate(k1,n1)
            rr = relative(k0,n0,k1,n1)
            if n0 and n1:
                # Bonferroni joint rectangle from two 97.5% CP intervals for at least 95% coverage.
                l0,u0 = cp(k0,n0,.025)
                l1,u1 = cp(k1,n1,.025)
                rr['IC95_conservador_CP_Bonferroni'] = [l0/u1,u0/l1 if l1 else '+inf']
            else:
                rr['IC95_conservador_CP_Bonferroni'] = None
            result[method] = {'pfail_cero':zero,'pfail_positivo':positive,'RR_cero_sobre_positivo':rr}
        a2[population] = result
    zero_islas = a2['aceptados']['islas']['pfail_cero']
    a2['referencias_islas'] = {'nominal_local_cero':0.,'umbral_G4':.001,
        'riesgo_menos_nominal':zero_islas['tasa'],'riesgo_menos_umbral':zero_islas['tasa']-.001 if zero_islas['n'] else None,
        'riesgo_dividido_por_umbral':zero_islas['tasa']/.001 if zero_islas['n'] else None}
    a2['sin_pfail_por_fallback'] = count(rows['fb'])
    for size,draw in draws.items():
        boot = bootstrap_totals(pref,size,draw)
        key = f'B{size}'
        for g,label in enumerate(GROUPS[:2]):
            a1[label][key] = boot_ci(divide(boot[:,g,1]-boot[:,g,2],boot[:,g,0]))
        for label,g in [('aceptados',3),('con_pfail_definido',4)]:
            for j,method in enumerate(METHODS,1):
                zrate = divide(boot[:,2,j],boot[:,2,0])
                prate = divide(boot[:,g,j],boot[:,g,0])
                vals = divide(zrate,prate)
                vals[(prate==0) & (zrate>0)] = np.inf
                entry = a2[label][method]
                entry['pfail_cero'][key] = boot_ci(zrate)
                entry['pfail_positivo'][key] = boot_ci(prate)
                entry['RR_cero_sobre_positivo'][key] = boot_ci(vals)
    return a1,a2

def size_hist(rows,mask,largest):
    v = rows[mask]
    return np.column_stack([np.bincount(v['size'].astype(int),minlength=largest+1),
            *[np.bincount(v['size'][v[field]!=v['y']].astype(int),minlength=largest+1) for field in ('pred','comp')]])

def operating_point(n,i,c,total):
    return {'retencion':rate(n,total),'islas':rate(i,n),'comparador':rate(c,n)}

def size_and_curves(rows):
    n = len(rows)
    acc = rows['acc'] != 0
    largest = int(rows['size'].max())
    all_rows = np.ones(n,bool)
    exact = size_hist(rows,acc,largest)
    at_zero,up_to_four = exact[0],exact[:5].sum(axis=0)
    a3 = {'referencias':{},'por_entero':[]}
    for name,ref in [('igual_0',at_zero),('hasta_4',up_to_four)]:
        a3['referencias'][name] = {method:rate(ref[j],ref[0]) for j,method in enumerate(METHODS,1)}
    for s,entry in enumerate(exact):
        row = {'tamano':s}
        for j,method in enumerate(METHODS,1):
            row[method] = rate(entry[j],entry[0])
            row[method]['lift_vs_0'] = relative(entry[j],entry[0],at_zero[j],at_zero[0])
            row[method]['lift_vs_hasta_4'] = relative(entry[j],entry[0],up_to_four[j],up_to_four[0])
        a3['por_entero'].append(row)
    def point(mask):
        g = rows[mask]
        return operating_point(len(g),count(g['pred']!=g['y']),count(g['comp']!=g['y']),n)
    a4 = {'A_nulidad':[],'sin_postseleccion':point(all_rows),'B_tamano':{}}
    for nu in (0,2,4,6,8,10,12):
        a4['A_nulidad'].append({'nu_max':nu,**point(acc & (rows['nu']<=nu))})
    # Separate removing the posterior cut alone from applying size as the sole gate.
    histograms = {'dentro_de_aceptados':exact,
                  'sin_corte_pfail_con_MLC':size_hist(rows,(rows['fb']==0)&(rows['nu']<=12),largest),
                  'solo_tamano_incluye_fallback':size_hist(rows,all_rows,largest)}
    for name,table in histograms.items():
        a4['B_tamano'][name] = [{'s':s,**operating_point(*vals,n)} for s,vals in enumerate(np.cumsum(table,axis=0))]
    end_accepted = a4['B_tamano']['dentro_de_aceptados'][-1]
    for name in ('retencion',*METHODS):
        require(a4['A_nulidad'][-1][name] == end_accepted[name] and
                a4['B_tamano']['solo_tamano_incluye_fallback'][-1][name] == a4['sin_postseleccion'][name],
                'Los extremos de las curvas no coinciden con las políticas selladas')
    return a3,a4


def analyze(cells,source):
    result = {}
    for ordinal,code in enumerate(sorted(cells)):
        meta = source['instancias'][code]
        population = meta['poblacion_publicada']
        draws = {b:block_draws(population,b,ordinal) for b in BLOCKS}
        hashes = {f'B{b}':digest(a.astype('<i4').tobytes() + (tail.astype('<i4').tobytes() if tail is not None else b''))
                  for b,(a,tail) in draws.items()}
        groups = {}
        for label,original in cells[code].items():
            rows = original[np.argsort(original['idx'],kind='stable')]
            pref = prefix_counts(rows,population)
            a1,a2 = build_temporal(rows,pref,draws)
            a3,a4 = size_and_curves(rows)
            ref = meta[label]
            for g,name in enumerate(('todos','aceptados')):
                saved = ref[('sin_postseleccion','aceptados')[g]]
                require((a1[name]['b'],a1[name]['c']) == (saved['solo_falla_islas'],saved['solo_falla_comparador']) and
                        all(a1[name][m] == saved[m] for m in METHODS), code + ' riesgos y discordancias')
            require(a2['aceptados']['islas']['pfail_cero']['k'] == ref['punto_ciego']['riesgo_islas_pfail_cero']['k'], 'Estratos')
            for s,old in ref['tamano_max_isla_detectores'].items():
                current=a3['por_entero'][int(s)]
                require(all(all(current[m][k]==old[m][k] for k in ('k','n','tasa','IC95_CP')) for m in METHODS),
                        code+' estratos por tamaño y Clopper–Pearson')
            groups[label] = {'n':len(rows),'n_excluido_del_piloto':meta['filas_procesadas']-len(rows),
                             '1_dependencia_temporal':a1,'2_punto_ciego':a2,'3_tamano_exacto':a3,'4_curvas':a4}
        result[code] = {'nombre':NAMES[code],'poblacion_archivo':population,'es_censo_principal':meta['es_censo'],
                        'ordinal_semilla':ordinal,'sha256_sorteos':hashes,'lecturas':groups}

    return result
