"""Audit the arXiv source, its numerical tables, original files and compiled citations."""
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
from fractions import Fraction
from math import ceil, exp, floor, log

sys.dont_write_bytecode = True
sys.set_int_max_str_digits(0)
from . import generar_figuras as plots
from ..core.extracts import extract
from ..core.finite_model import ROOT

HERE = ROOT / "manuscript"
BASE = "fb3178f8160f30797fd1a074a4163af11d3b0adfebf6490a9f5546fe95854cf9"
FIGS = "f90abf8ac20c552376f6f1979cd8e81f7263a65a942caa0768755e2c3ba95f75"
MARK = re.compile(r"^%<data:(\w+)>\n(.*?)^%</data>$", re.M | re.S)
SEALED_BLOCKS = "c4ef59ef315b8061284a161262f004e4110fbef9f31164e9d40062e6ce0c5aaa"
NUMERICAL_PROSE = "68b4ce3b423a2b5458355e2d32f0169e9dddf19008f7a7823f78a1a1c3910a76"
CELLS = "w3Z10 w3X10 w5Z10 w5X10 w7Z1 w7X1 w7Z10 k4Z1 k4X1 k4Z2 k6Z1 k6X1".split()
LABELS = "W3Z10 W3X10 W5Z10 W5X10 W7Z1 W7X1 W7Z10 K4Z1 K4X1 K4Z2 K6Z1 K6X1".split()
ROWS = list(zip(CELLS, LABELS))


def digest(content):
    return hashlib.sha256(content).hexdigest()


def row(*fields):
    return " & ".join(map(str, fields)) + r" \\"


def percent(value, places=3):
    return "--" if value is None else f"{100 * value:.{places}f}"


def ci(pair):
    return "--" if pair is None else "[" + ", ".join(percent(x) for x in pair) + "]"


def ratio(k, n, k0, n0):
    return f"{k*n0/(n*k0):.2f}" if n and n0 and k0 else "--"


def upper(x, digits):
    whole, frac = divmod(ceil(x * 10**digits), 10**digits)
    return f"{whole}.{frac:0{digits}d}"


def verify_result_context(source):
    """Check the additional numerical comparisons and the population used for each one."""
    def result(name):
        paper = extract("paper_inputs")
        return paper["context"][name] if name in paper["context"] else plots.Sources().read(name)

    costs = result("b2_varios_solvers_vectorial_resumen")["costes"]
    minutes = [costs[k]["total"] / 60 for k in ("vectorial", "g4")]
    assert f"{minutes[0]:.1f} minutes, down from {minutes[1]:.1f}" in source
    surface = result("m2_punto_ciego_d5")["fallos_aceptados"]["4"]
    assert surface["por_Delta"]["0"]["historias"] == 3006
    histories = result("b3_regresion")["payload"]["AF"]
    assert len(histories) == 4032 and len({x["s"] for x in histories}) == 3533

    equal_acceptance = result("g4_d5_igual_aceptacion")
    assert set(equal_acceptance["calibracion"]) == {"0.002", "0.0005", "0.0001", "1e-05"}
    for rate in equal_acceptance["calibracion"].values():
        for law in ("ley_dem", "ley_circuito"):
            selection = rate["por_ley"][law]["reglas"]["R1"]
            assert selection["rango_compatible_dentro_del_nivel_cero"]
            assert [v["nivel"] for v in selection["parametro_en_los_extremos_compatibles"]] == [23, 23]
    factors = equal_acceptance["evaluacion"]
    def verdict(rate, law):
        rules = factors[rate]["comparaciones"][law]["reglas"]
        return [rules[key]["relacion"] for key in ("R0", "R1", "R2")]
    for law in ("ley_dem", "ley_circuito"):
        for rate in ("0.0001", "1e-05"):
            assert verdict(rate, law) == ["d7_menor"] * 3
        assert verdict("0.002", law) == ["sin_resolver"] * 3
    assert verdict("0.002", "ley_circuito_con_mc_de_d7") == ["d7_menor", "d7_menor", "sin_resolver"]

    phase_counts = []
    for phase in ("evaluation", "validation"):
        opened = result("g3_tanda1_analisis/abierto_" + phase)
        primary = opened["confirmatorios"]
        assert opened["bloques"] == 2000000 and opened["margen"] == 1e-4
        lee, xie = [primary["O09_" + method] for method in ("lee", "xie")]
        for comparison in (lee, xie):
            assert comparison["aceptados_por_metodo"] == 1800000
            assert comparison["fallos_aceptados_rival"] == 0 and comparison["superior"] < opened["margen"]
        assert lee["fallos_aceptados_islas"] == xie["fallos_aceptados_islas"]
        # The BB144 text expresses the absolute margin in retained-block counts.
        assert Fraction(str(opened["margen"])) * lee["aceptados_por_metodo"] == 180
        bound = Fraction(474 if phase == "evaluation" else 444, 10**7)
        assert all(Fraction(str(x["superior"])) < bound for x in (lee, xie))
        native = opened["exploratorios"]["descarte_nativo_xie"]
        assert native["xie"]["fallos_aceptados"] == 0 and native["mlc"]["aceptados"] == native["xie"]["aceptados"]
        relay = primary["O08_relay"]
        assert primary["O08_uf"]["superior"] < 0 and relay["inferior"] > opened["margen"]
        assert (primary["O08_global_bp"]["inferior"] > opened["margen"]) == (phase == "validation")
        phase_counts.append((lee["fallos_aceptados_islas"], native["mlc"]["fallos_aceptados"],
                             native["mlc"]["aceptados"], relay["fallos_a"], relay["fallos_b"]))
    assert phase_counts == [(28, 589, 1988567, 710, 13), (24, 603, 1988199, 724, 21)]

    hardware = result("b4_hardware_validacion")
    hw = hardware["instancias"]
    sizes = extract("paper_inputs")["class_sizes"]
    assert sizes == [31741, 32017] and sum(sizes) == hw["k4Z1"]["principal"]["n"]
    assert sum(sizes)//2 - sizes[0] == 138

    for key, n, joint_errors, displayed_pp in (("k6Z1", 26584, 258, "0.01127"),
                                               ("w7Z10", 102, 0, "2.8943")):
        paired = hw[key]["principal"]["aceptados"]
        assert paired["n"] == n and paired["tabla_2x2"] == [[n-joint_errors, 0], [0, joint_errors]]
        # The upper endpoint is rounded upwards in percentage points.
        bound = Fraction(displayed_pp) / 100
        unit = Fraction(1, 100 * 10**len(displayed_pp.split(".")[1]))
        assert (1-bound)**n <= Fraction(1, 20) < (1-bound+unit)**n
        assert displayed_pp in source
    for prefix, expected in (("w", (543, 544)), ("k", (4175, 4225))):
        groups = [v["principal"]["punto_ciego"] for k, v in hw.items() if k.startswith(prefix)]
        assert (sum(g["fallos_cero_con_sindrome_no_nulo"] for g in groups),
                sum(g["fallos_cero_entre_fallos_aceptados"]["k"] for g in groups)) == expected
    subgroup = hw["k6Z1"]["principal"]["punto_ciego"]["fallos_cero_entre_fallos_aceptados"]
    assert (subgroup["k"], subgroup["n"]) == (125, 258)
    zero = hw["w7Z10"]["principal"]["aceptados"]["islas"]
    assert (zero["k"], zero["n"]) == (0, 102) and f"{100 * zero['IC95_CP'][1]:.3f}" == "3.552"
    robust = result("b4_hardware_robustez")["instancias"]
    # This hardware example uses the same failed shots with two denominators.
    reading = "confirmatorio_sin_piloto"
    zero_risk = robust["k4Z1"]["lecturas"][reading]["2_punto_ciego"]["aceptados"]["islas"]["pfail_cero"]
    failure_share = hw["k4Z1"][reading]["punto_ciego"]["fallos_cero_entre_fallos_aceptados"]
    assert zero_risk["k"] == failure_share["k"]
    for group in (zero_risk, failure_share):
        observed = f"{group['k']:,}/{group['n']:,}".replace(",", "{,}")
        assert observed in source and percent(group["k"] / group["n"], 2) + r"\%" in source
    lo, hi = zero_risk["B1000"]["IC95"]
    assert rf"\({percent(lo, 2)}\%\)--\({percent(hi, 2)}\%\)" in source

    double = robust["w3Z10"]["lecturas"][reading]
    rr = double["2_punto_ciego"]["aceptados"]["islas"]["RR_cero_sobre_positivo"]
    lo, hi = rr["B1000"]["IC95"]
    assert (f"{rr['valor']:.3f}", f"{lo:.2f}", f"{hi:.2f}") == ("1.350", "0.72", "3.57")


def curve(label, published):
    """Paired vector traces on linear axes. Collapse only identical successive coordinates."""
    styles = [("[] 0 d", published["A_nulidad"])]
    variants = published["B_tamano"]
    styles.extend(zip(("[4 2] 0 d", "[1 1.4] 0 d", "[4 1 1 1] 0 d"), variants.values()))
    assert list(variants)==["dentro_de_aceptados","sin_corte_pfail_con_MLC","solo_tamano_incluye_fallback"]
    full=published["sin_postseleccion"]
    ymax=max(row[d]["tasa"] or 0 for series in [r for _,r in styles]+[[full]]
             for row in series for d in ("islas","comparador"))
    top=max(1,ceil(100*ymax)) if ymax>=.01 else max(.01,ceil(10000*ymax)/100)
    draw=["0.82 G 0.35 w 0 0 m 0 70 l 180 70 l S 0 0 m 180 0 l S 90 0 m 90 -2 l S"]
    for d,color in (("islas","0.09 0.35 0.57"),("comparador","0.71 0.22 0.18")):
        draw.append(color+" RG 0.75 w")
        for dash,series in styles:
            points=[]
            for r in series:
                if r[d]["n"]:
                    xy=f"{180*r['retencion']['tasa']:.4f} {7000*r[d]['tasa']/top:.4f}"
                    if not points or xy!=points[-1]:
                        points.append(xy)
            if points:
                draw.append(dash+" "+points[0]+" m "+" ".join(x+" l" for x in points[1:])+" S")
                if series is published["A_nulidad"]:
                    for xy in points:
                        x,y=map(float,xy.split())
                        draw.append(f"{x-.60:.4f} {y-.60:.4f} 1.2 1.2 re S")
        y=7000*full[d]["tasa"]/top
        draw.append(f"[] 0 d 178.3 {y-1.4:.4f} m 181.7 {y+1.4:.4f} l 178.3 {y+1.4:.4f} m 181.7 {y-1.4:.4f} l S")
    return r"\curvepanel{"+label+"}{"+f"{top:g}"+ "}{"+ "\n".join(draw)+"}"


def expected():
    db = plots.Sources()
    manifest = extract("paper_inputs")
    data, tables = [], {}
    for entry, build in zip(manifest["figures"], (plots.fig1, plots.fig2, plots.fig3, plots.fig4, plots.fig5), strict=True):
        db.used.clear()
        fig, values = build(db)
        plots.plt.close(fig)
        assert json.loads(json.dumps(values)) == entry["plotted_data"], entry["name"]
        assert {f"results/{k}.json": db.hashes[k] for k in db.used} == entry["inputs"]
        data.append(entry["plotted_data"])
    assert len(db.cache) == 19
    a, b, _, d, e = data
    h = db.read("b3_residuo_pesado")["payload"]
    ext = db.read("b3_exterior_l_ext")["payload"]["syndromes"]
    validation=db.read("b4_hardware_validacion")
    temporal=db.read("b4_hardware_robustez")
    v,rb=validation["instancias"],temporal["instancias"]
    checked = db.read("b2_varios_solvers_vectorial_resumen")["hgp10"]["contencion_exacta"]
    pay = db.read("b3_distancia_k8")["payload"]
    assert checked["fallos"] == 0 and pay["lower"] == 9 and pay["upper"] == 11
    nulls = h["structure"]["good_interior_radius2_nullity"].values()
    screen = h["census"]["screen"]
    assert plots.rat(screen["relative_error_upper"]) < Fraction("3.742e-14")
    assert all(x["four_row_positive_DP_matches"] for x in ext.values())
    control_rows = h["controls"]["independent_coefficients"].values()
    assert len(control_rows) == 4 and all(len(weights) == 7 for weights in control_rows)
    assert h["controls"]["normal_and_reverse_agree"] and h["controls"]["number_independent"] == 28

    comparison = h["equal_acceptance"]
    through_five = plots.rat(comparison["G4_mass_le5"]["wrong"][1])
    joint_dem = through_five + plots.rat(h["U_light_upper"]) + plots.rat(h["U_heavy_upper"])
    assert upper(through_five * 10**9, 6) == "5.749913"
    assert upper(joint_dem * 10**8, 8) == "7.88701119"
    for law, values in comparison["laws"].items():
        transport = plots.rat(comparison["transport_B2"]["d7"][1]) if law == "ley_circuito" else 1
        joint = plots.rat(values["joint_failure_d7"][1])
        assert joint == transport * joint_dem
        assert plots.rat(values["risk_d7"][1]) == joint / plots.rat(values["acceptance_d7"][0])
    rr = [rb[k]["lecturas"][d["readings"][k]["source_reading"]]["2_punto_ciego"]["con_pfail_definido"]["islas"]
          for k in CELLS]
    rr = [x["RR_cero_sobre_positivo"]["valor"] for x in rr if x["pfail_positivo"]["k"] and x["pfail_cero"]["k"]]
    claims = dict(speed=f"{100*a['recurrence_fraction_saved']:.1f}", old=f"{a['recurrence_seconds'][0]/60:.1f}",
                  new=f"{a['recurrence_seconds'][1]/60:.1f}", exact=checked["comprobados"],
                  calls=f"{e['evaluations']:,}", straddle=e["threshold_straddling"],
                  margin=f"{min(min(z.values()) for z in e['minimum_relative_margins'].values())*1e7:.2f}",
                  sizehi=f"{100*b['mass_fraction_by_size']['6'][0]:.1f}", sizelo=f"{100*b['mass_fraction_by_size']['6'][1]:.1f}",
                  gainhi=f"{b['exterior_bound_gain']['0.002']:.2f}", gainlo=f"{b['exterior_bound_gain']['1e-05']:.1f}",
                  small=f"{b['bb72_gap_counts'][0]:,}", large=f"{sum(t[-1] for t in b['bb144_gap_intervals']):,}",
                  local=sum(b["witness_local_weights"]), low=pay["lower"], high=pay["upper"],
                  deltaA=plots.outward_floor(plots.rat(ext["16778323"]["lower_delta"]["0.0005"]),9),
                  deltaB=plots.outward_floor(plots.rat(ext["16778323"]["lower_delta"]["0.002"]),9),
                  projA=upper(plots.rat(ext["14"]["comparisons"]["4"]["upper_conditional_failure"]),6),
                  projB=upper(plots.rat(ext["14"]["comparisons"]["12"]["upper_conditional_failure"]),6),
                  factor=f"{float(plots.rat(h['T6_over_upper'])):.2f}", tail=f"{float(plots.rat(h['T6']))*1e6:.5f}",
                  heavy=upper(plots.rat(h["U_heavy_upper"])*10**8,6),
                  risk=upper(max(plots.rat(z["risk_d7"][1]) for z in h["equal_acceptance"]["laws"].values())*10**8,6),
                  tailnine=f"{float(plots.rat(h['T9_at_0.002_only']))*1e5:.3f}",
                  centers=len(nulls), minnu=min(nulls), maxnu=max(nulls), pairs=len(h["structure"]["odd_motifs"]),
                  census=f"{sum(h['census']['counts'].values()):,}", retained=f"{h['physical_intervals']['row_count']:,}",
                  controls=h["controls"]["number_independent"], 
                  willow=f"{sum(v[k]['principal']['n'] for k in CELLS if k.startswith('w')):,}",
                  kunlun=f"{sum(v[k]['principal']['n'] for k in CELLS if k.startswith('k')):,}",
                  total=f"{sum(z['principal']['n'] for z in v.values()):,}", pilot=sum(z['piloto']['n'] for z in v.values() if z.get('piloto')),
                  ranks=f"{sum(z['principal']['punto_ciego']['rango_cotejado'] for z in v.values()):,}",
                  above=d['cells_above_threshold'], rrmin=f"{min(rr):.3f}", rrmax=f"{max(rr):.3f}",
                  exlo=f"{d['zero_score_exceedance_factors'][0]*0.1:.3f}", exhi=f"{d['zero_score_exceedance_factors'][1]*0.1:.3f}")
    assert len(rr) == 9 and sum(z["principal"]["punto_ciego"]["cero_no_estructural"] +
                                z["principal"]["punto_ciego"]["estructural_no_cero"] for z in v.values()) == 0
    for key in ("w","k"):
        s = [v[k]["principal"]["punto_ciego"]["fallos_cero_entre_fallos_aceptados"] for k in CELLS if k.startswith(key)]
        claims[key+"share"] = percent(sum(x["k"] for x in s)/sum(x["n"] for x in s),2)
    for rule in ("R0","R1","R2"):
        x=min(plots.rat(law["rules"][rule]["factor_lower"]) for law in h["equal_acceptance"]["laws"].values())
        claims["sep"+rule[-1]] = f"{plots.outward_floor(x,5):.5f}"
    # Construct printed physical witnesses, policy and sampling parameters from the archives.
    structure=h["structure"]
    bb=db.read("b3_distancia_circuito")["payload"]["BB72"]
    assert bb["lower"]==bb["upper"] and h["controls"]["physical_bit"]==0 and h["controls"]["accepted_prediction"]==1
    assert ext["14"]["predicted"]==1 and ext["14"]["true_bit"]==0
    def labels(values):
        return ",".join(map(str,values))
    claims.update(ticks=structure["accepted_max_ticks"],excluded=structure["excluded_centres"],
                  outer=h["currents"]["domains"][0],middle=h["currents"]["domains"][1],
                  ii=structure["pairs_interior_interior"],ib=structure["pairs_interior_boundary"],
                  band=f"{h['controls']['rational_900_to_999']:,}", physical=labels(h["controls"]["physical_witness"]),
                  inside=labels(ext["16778323"]["Y"]),outside=labels(ext["16778323"]["X"]),wrong=labels(ext["14"]["X_wrong"]),
                  bbsmall=bb["lower"],pilotWthree=v["w3Z10"]["piloto"]["n"],pilotWfive=v["w5Z10"]["piloto"]["n"],
                  pilotKfour=v["k4Z1"]["piloto"]["n"],probeseed=validation["semilla"],bootseed=temporal["metodo"]["semilla"],
                  nprobe=f"{v['w7Z10']['principal']['n']:,}",globalmin=db.read("b3_v5")["payload"]["W_observed"]["w_global"],
                  cap=validation["politica"]["cap_nulidad"],reps=f"{temporal['metodo']['replicas']:,}")
    assert h["currents"]["domains"][-1]==h["currents"]["domains"][0]
    for k in ("w3Z10","w5Z10","w7Z10"):
        claims[k+"coverage"]=percent(v[k]["principal"]["aceptacion"]["tasa"],2)
    pair=v['k4Z1']['confirmatorio_sin_piloto']['aceptados']
    k4=rb['k4Z1']['lecturas']['confirmatorio_sin_piloto']
    kr=k4['1_dependencia_temporal']['aceptados']
    claims.update(kb=kr['b'],kc=kr['c'],kd=percent(kr['delta_R']),ki=ci(kr['B1000']['IC95']),
                  kp=f"{float(pair['mcnemar_exacto']['p_bilateral'])*1e30:.2f}",
                  multiple=f"{1000*k4['2_punto_ciego']['aceptados']['islas']['pfail_cero']['tasa']:.1f}",
                  rejected=f"{v['w7Z10']['principal']['rechazos']['nulidad_mayor_12']:,}")
    for code in ('k4Z1','k6X1'):
        audit=v[code]['control_autores']
        claims[code+'diff']=abs(audit['BP_fallos']-audit['publicado_fallos_archivo'])
    classes=rb['w7X1']['lecturas']['principal']['3_tamano_exacto']['por_entero']
    failures=sum(i['islas']['k'] for i in classes)
    assert failures == sum(i['islas']['k'] for i in classes if 5<=i['tamano']<=8)==4
    claims['fourcp']=f"{100*.025**(1/failures):.1f}"
    tables['claims']=[r"\expandafter\def\csname q:"+k+r"\endcsname{"+str(x)+"}" for k,x in sorted(claims.items())]
    tables['gap']=[row(lo,hi,f"{n:,}") for lo,hi,n in b['bb144_gap_intervals']]
    tables['projection']=[row(s,z['L_ext'],k,upper(plots.rat(ext[s]['comparisons'][str(k)]['upper_delta']),6),
                              upper(plots.rat(ext[s]['comparisons'][str(k)]['upper_conditional_failure']),6))
                          for s,z in b['projected_bounds'].items() for k,_ in z['delta']]
    tables['supports']=[row(label,f"{h['census']['counts'][key]:,}",f"{h['census']['path_support_pairs'][key]:,}")
                        for key,label in zip("6 7 8 9 10".split(),("6","7",r"8, screen below 900",r"8, exact review",r"8, retained"))]
    tables['cutoffs']=[row(k,*[upper(plots.rat(x[f])*10**8,6) for f in
                ('accepted_failure_sum','non_neutral_background','tail','upper')]) for k,x in h['cutoffs'].items()]
    tables['accept']=[row(label,x['acceptance_d7'][0]['decimal'][0],x['acceptance_d7'][1]['decimal'][1])
                      for key,label in [('ley_dem','DEM'),('ley_circuito','Circuit')] for x in [h['equal_acceptance']['laws'][key]]]
    tables['bridge']=[]
    for distance,inst in db.read('b2_factores_r')['instancias'].items():
        for rate,x in inst['tasas'].items():
            lo=Fraction(x['R_min_certificado'][0]); hi=Fraction(x['R_max_certificado'][1])
            tables['bridge'].append(row(distance[1:],rate,upper((1-lo)*10**12,6),upper((hi-1)*10**12,6)))
    tables['bench']=[]
    # Use short outward enclosures for the printed benchmark, preserving both endpoints.
    for name,cutoffs in a['certified_intervals'].items():
        cols=[]
        for cut in ('4','6'):
            lo,hi=map(Fraction,cutoffs[cut])
            cols.append("["+f"{plots.outward_floor(lo*10**11,3):.3f}"+", "+upper(hi*10**11,3)+"]")
        tables['bench'].append(row(name,*cols))
    for code,label in ROWS + [(x,y+r"$^*$") for x,y in ROWS if v[x].get("piloto")]:
        name="confirmatorio_sin_piloto" if "*" in label else "principal"
        reading=rb[code]["lecturas"][name]
        t=reading["1_dependencia_temporal"]
        for group in ("todos","aceptados"):
            x=t[group]
            paired=v[code][name]["sin_postseleccion" if group=="todos" else "aceptados"]
            assert (x["n"],x["b"],x["c"])==(paired["n"],paired["solo_falla_islas"],paired["solo_falla_comparador"])
            assert x["islas"]["k"]-x["comparador"]["k"]==x["b"]-x["c"]
            tables.setdefault("delta"+group,[]).append(row(label,x["n"],x["islas"]["k"],x["comparador"]["k"],
                    x["b"],x["c"],percent(x["delta_R"]),ci(x["B1000"]["IC95"]),ci(x["B500"]["IC95"])))
            drift=t["deriva"]
            half=[drift[side][group] for side in ("primera_mitad","segunda_mitad")]
            tables.setdefault("drift"+group,[]).append(row(label,*[percent(y[k]) for y in half for k in
                ("riesgo_islas","riesgo_comparador")],percent(drift["sd_entre_bloques_B1000"][group]["delta_R"]["sd"])))
        for group in ("aceptados","con_pfail_definido"):
            data=reading["2_punto_ciego"][group]
            for dec in ("islas","comparador"):
                x=data[dec]; lo,hi=x["pfail_cero"],x["pfail_positivo"]
                def stratum(y):
                    return f"{y['k']}/{y['n']}",ci(y['B1000']['IC95']),ci(y['IC95_CP'])
                tables.setdefault(group+dec,[]).append(row(label,*stratum(lo),*stratum(hi),ratio(lo['k'],lo['n'],hi['k'],hi['n'])))
        strata=reading["2_punto_ciego"]
        for dec in ("islas","comparador"):
            assert strata["aceptados"][dec]["pfail_cero"]==strata["con_pfail_definido"][dec]["pfail_cero"]
        tables.setdefault("sens",[]).append(row(label,*[
            ci(strata[population][dec][score]["B500"]["IC95"])
            for population,score in (("aceptados","pfail_cero"),("con_pfail_definido","pfail_positivo"),
                                     ("aceptados","pfail_positivo")) for dec in ("islas","comparador")]))
        sizes=reading["3_tamano_exacto"]["por_entero"]
        counts=[]
        for dec in ("islas","comparador"):
            groups=[[i[dec] for i in sizes if test(i['tamano'])] for test in
                    (lambda s:s==0,lambda s:s<=4,lambda s:s>4)]
            z,l,g=[(sum(x['k'] for x in group),sum(x['n'] for x in group)) for group in groups]
            counts.extend([f"{g[0]}/{g[1]}",ratio(*g,*z),ratio(*g,*l)])
        tables.setdefault("lifts",[]).append(row(label,*counts))
        series=tables.setdefault('curves'+('one' if code.startswith('w') and '*' not in label else 'two'),[])
        series.append(curve(label,reading['4_curvas']) + (r" \par" if len(series)%2 else r" \hfill"))
    tables['hashes']=[row(label,r"\texttt{"+entry['files']['pdf']['sha256'][:32]+r"}\phantom{0}\texttt{"+entry['files']['pdf']['sha256'][32:]+"}")
                      for label,entry in zip(range(1,6),manifest['figures'])]
    topics=("Certified exponential, distance five","Certified exponential, distance seven","Circuit likelihood ratios",
            "Vector recurrence","Vector benchmark","Circuit distances","Weight-eight distance search",
            "Exterior projections","Heavy residual","Class minima","Final-readout consolidation",
            "Temporal hardware analysis","Paired hardware validation","Bicycle readout catalogue",
            "Surface weight-five catalogue","Three-round surface catalogue","Blind bicycle triples",
            "Exterior veto","Surface blind strata")
    tables['inputs']=[row(topic,r"\texttt{"+hsh+"}") for topic,(_,hsh) in zip(topics,sorted(db.hashes.items()),strict=True)]
    return {k:"\n".join(v) for k,v in tables.items()}


DEVELOPMENT_TERMS = re.compile(
    r"\b(?:frozen|lanes?|regressions?|audit(?:ed|ing|s|or|ors)?|authenticated|verifiers?|sealed|phases?|paper\s+[12])\b",
    re.I,
)
SAMPLE_TERMS = re.compile(r"\b(?:pilots?|confirmatory|probes?)\b", re.I)


TRANSFER = re.compile(r"^%<transfer:(\w+)>\n(.*?)^%</transfer>$", re.M | re.S)


def hardware_unanimity(pilot, hardware):
    """Verify the full LSD union against the syndrome and observed class on each failure."""
    from collections import Counter
    import numpy as np
    from ..core.extracts import array
    from ..stage5_deployable.comparisons import mask, rank, retained, seed

    d = extract("deployable")
    hw = extract("hardware")["cells"]
    proofs = extract("paper_inputs")["unanimous_unions"]
    assert set(proofs) == set(hw)
    totals = {prefix:Counter() for prefix in ("w","k")}
    for key in hardware["instancias"]:
        cell, cert = d["cells"][key], proofs[key]
        y, own = array(cell["y"]), array(cell["pred"]["BP+LSD"])
        external = array(cell["pred"]["Google-RL" if key.startswith("w") else "OSD-CS7"])
        ties = np.random.default_rng(seed("empates/"+key)).permutation(len(y))
        keep = mask(np.lexsort((ties,array(cell["lee"]))),retained(len(y),90))
        unanimous = keep & array(cell["blind"]).astype(bool)
        own_error, external_error = own != y, external != y
        relevant = unanimous & (own_error | external_error)
        if key == "w7Z10":
            packed = array(d["willow_long_events"])
        else:
            packed = array(hw[key]["syndrome"])[np.argsort(array(hw[key]["rows"]["idx"]))]
        cols = [sum(1<<i for i in ds) for ds in cell["geometry"]["detectors"]]
        marks = cell["geometry"]["marks"]
        nd = hw[key]["nd"]
        rows, inverse = np.unique(packed[relevant],axis=0,return_inverse=True)
        assert len(rows) == len(cert)
        classes = []
        for s in rows:
            inside, correction = cert[s.tobytes().hex()]
            assert set(correction) <= set(inside)
            assert rank(cols[e] for e in inside) == rank(cols[e] | (marks[e]<<nd) for e in inside)
            syndrome = logical = 0
            for e in correction:
                syndrome ^= cols[e]
                logical ^= marks[e]
            assert syndrome == int.from_bytes(s.tobytes(),"little")
            classes.append(logical)
        assert np.array_equal(np.asarray(classes,dtype=int)[inverse.ravel()],own[relevant])
        self_ref = pilot["celdas"][key]["decodificadores"]["BP+LSD"]["ciegos"]["Lee90"]
        assert (int((unanimous & own_error).sum()),int((keep & own_error).sum())) == (self_ref["ciegos"],self_ref["fallos"])
        totals[key[0]].update(retained=int(keep.sum()),unanimous=int(unanimous.sum()),
                              own_errors=int((keep & own_error).sum()),own_blind=int((unanimous & own_error).sum()),
                              external_only=int((unanimous & external_error & ~own_error).sum()),
                              exterior_required=int((unanimous & external_error & own_error).sum()))
    return totals


def transfer_blocks():
    """Build the new text substitutions and the two tables from their scientific sources."""
    package = extract("deployable")
    pilot, second = package["pilot"], package["second"]
    control, hardware = extract("dem_control"), extract("hardware")["validation"]
    pr, cells = pilot["primaria"], pilot["celdas"]
    bb, bands = second["BB144"], second["pareto"]
    assert bb["p"] == second["calibracion"]["elegida"] == .0055 and bb["iter_sonda"] == 30
    assert control["seed"] == 2026120203 and control["bootstrap"]["replicates"] == 4000
    assert all(t["filas"] == sum(c["n_archivo"] for k, c in cells.items() if k.startswith(prefix))
               for t, prefix in [(pr["Willow"], "w"), (pr["Kunlun"], "k")])
    def comma(x):
        return f"{x:,}"
    def tex_count(x):
        return comma(x).replace(",", "{,}")
    def fraction(x, n, digits):
        return f"{100*x/n:.{digits}f}"
    def curve(cell, decoder, q):
        return cells[cell]["decodificadores"][decoder]["curvas"][str(q)]
    def rr(cell, decoder, q):
        return curve(cell, decoder, q)["pares"]["Lee/G"]["RR"]
    def lee_blind(cell, decoder):
        return cells[cell]["decodificadores"][decoder]["ciegos"]["Lee90"]
    from ..stage5_deployable.comparisons import earlier_comparisons, bb144_comparisons
    primary_logp, interior = earlier_comparisons(pilot)
    bb_logp, times = bb144_comparisons(second)

    def probability(logp):
        exponent = floor(logp / log(10))
        if exponent >= -3:
            return f"{exp(logp):.3g}"
        mantissa = exp(logp - exponent * log(10))
        return rf"{mantissa:.2f}\times10^{{{exponent}}}"
    def displayed_p(logp):
        return r"< 10^{-15}" if logp < -15*log(10) else probability(logp)

    wg = curve("w7Z10", "Google-RL", 50)["riesgos"]
    assert wg["G"]["n"] == wg["Lee"]["n"] == 25000
    obs = [(v["principal"]["punto_ciego"]["fallos_cero_entre_fallos_aceptados"]) for k,v in hardware["instancias"].items() if k.startswith("w")]
    bb_lsd = bb["estadisticas"]["BP+LSD"]
    lsd_band = bands["BB144/BP+LSD"]["retenciones"]["90"]
    blind = lsd_band["deciles_ciegos_capturados_por_G"]
    def safe_share(tag):
        return bands[tag]["retenciones"]["90"]["deciles_ciegos_capturados_por_G"]["fraccion80"]*100
    diag = second["diagnostico_willow"]
    x3 = diag["w3X10"]
    masks = x3["cortes"]["80"]
    assert masks["n_Lee_solo"] == masks["n_G_solo"] == 5058
    for predictor in ("Google-RL", "PyMatching"):
        scores = masks["predictores"][predictor]
        assert scores["Lee"]["n"] == scores["G"]["n"] == 40000
        assert scores["Lee"]["n"] - masks["n_Lee_solo"] == 34942
    kunlun_quotas = {"99", "95", "90", "80", "50", "BP_nativo"}
    assert all(set(cell["decodificadores"]["OSD-CS7"]["curvas"]) == kunlun_quotas
               for k, cell in cells.items() if k.startswith("k"))
    compared = [v["pares"][reference + "/G"]["RR"] > 1
                for k,cell in cells.items() if k.startswith("k")
                for v in cell["decodificadores"]["OSD-CS7"]["curvas"].values()
                for reference in ("Lee","BP")]
    assert all(compared) and len(compared)==60
    off = bb_lsd["fallos_ciegos"]["Lee80"]
    assert off["fallos"] == off["ciegos"] and off["fallos"]
    def primary_blind(key, digits):
        x = pr[key]
        return fraction(x["ciegos_Lee90"],x["fallos_Lee90"],digits)
    metrics = dict(
        shots=tex_count(pr["Kunlun"]["filas"]+pr["Willow"]["filas"]),
        willowN=tex_count(pr["Willow"]["filas"]),kunlunN=tex_count(pr["Kunlun"]["filas"]),
        islandsBlind=fraction(sum(o["k"] for o in obs),sum(o["n"] for o in obs),1),
        kBlind=primary_blind("Kunlun",1),wBlind=primary_blind("Willow",1),
        kExact=primary_blind("Kunlun",2),wExact=primary_blind("Willow",2),
        kNZ=tex_count(pr["Kunlun"]["ciegos_no_nulos"]),wNZ=tex_count(pr["Willow"]["ciegos_no_nulos"]),
        wInterior=tex_count(interior["Willow"]),kInterior=tex_count(interior["Kunlun"]),
        wUnanimous=tex_count(pr["Willow"]["ciegos_Lee90"]),kUnanimous=tex_count(pr["Kunlun"]["ciegos_Lee90"]),
        wSevenBlind=fraction(lee_blind("w7Z10","Google-RL")["ciegos"],lee_blind("w7Z10","Google-RL")["fallos"],1),
        wN=tex_count(cells["w7Z10"]["n_archivo"]),wHalf=f"{rr('w7Z10','Google-RL',50):.2f}",
        wEighty=f"{rr('w7Z10','Google-RL',80):.2f}",wNinety=f"{rr('w7Z10','Google-RL',90):.2f}",
        wl=wg["Lee"]["k"],we=wg["G"]["k"],kHalf=f"{rr('k4Z1','OSD-CS7',50):.2f}",
        wHalfLow=f"{curve('w7Z10','Google-RL',50)['pares']['Lee/G']['IC95_RR'][0]:.2f}",
        wHalfHigh=f"{curve('w7Z10','Google-RL',50)['pares']['Lee/G']['IC95_RR'][1]:.2f}",
        bbGroups=bb["estadisticas"]["Relay-BP"]["bloques_1000"],
        kAll=f"{sum(compared)}/{len(compared)}",
        bbNew=f"{bb_lsd['curvas']['90']['pares']['Lee/G']['RR']:.2f}",
        bbBlind=f"{100*bb_lsd['fallos_ciegos']['Lee90']['fraccion']:.1f}",
        bbBoth=f"{off['ciegos']}/{off['fallos']}",
        bbSpeed=f"{times['BP+LSD']['speed']:.2f}",
        bbSafe=f"{100*blind['fraccion80']:.1f}",bbRelaySafe=f"{safe_share('BB144/Relay-BP'):.1f}",
        wSafeLo=f"{safe_share('w7Z10/Google-RL'):.0f}",wSafeHi=f"{safe_share('w5Z10/Google-RL'):.0f}",
        bbSmallN=tex_count(pr["BB144"]["filas"]),bb72Blind=primary_blind("BB72",1),
        smallL=f"{rr('b72_3','BP+LSD',90):.2f}",smallR=f"{rr('b72_3','Relay-BP',90):.2f}",
        smallE=f"{rr('b72_3','BP+LSD',80):.1f}",smallER=f"{rr('b72_3','Relay-BP',80):.2f}",
        oldL=f"{lee_blind('b144_4','BP+LSD')['ciegos']}/{lee_blind('b144_4','BP+LSD')['fallos']}",
        oldR=f"{lee_blind('b144_4','Relay-BP')['ciegos']}/{lee_blind('b144_4','Relay-BP')['fallos']}",
        xm=f"{x3['cortes']['80']['predictores']['PyMatching']['Lee_sobre_G']['RR']:.3f}",
        xg=f"{x3['cortes']['80']['predictores']['Google-RL']['Lee_sobre_G']['RR']:.3f}",
        xTies=tex_count(x3["empates"]["max_multiplicidad"]),
        xCut=tex_count(x3["cortes"]["50"]["n_empate_umbral"]),
        xDistinct=tex_count(x3["empates"]["valores_distintos"]),
        wDistinct=tex_count(diag["w7Z10"]["empates"]["valores_distintos"]))
    assert pr['BB144']['errores']['Lee']==pr['BB144']['errores']['G']==0
    assert all(lee_blind('b72_3',d)['fraccion']==1 for d in ('Relay-BP','BP+LSD'))
    # Pool counts across files, giving each hardware shot unit weight.
    totals = hardware_unanimity(pilot, hardware)
    for prefix, group in totals.items():
        name = "Willow" if prefix == "w" else "Kunlun"
        strata = [v["principal"]["punto_ciego"] for k,v in hardware["instancias"].items() if k.startswith(prefix)]
        def pooled(field, count):
            return sum(s[field][count] for s in strata)
        n0 = pooled("pfail_cero_entre_aceptados","k")
        n = pooled("pfail_cero_entre_aceptados","n")
        f0 = pooled("fallos_cero_entre_fallos_aceptados","k")
        f = pooled("fallos_cero_entre_fallos_aceptados","n")
        assert (group["external_only"],group["external_only"]+group["exterior_required"]) == (interior[name],pr[name]["ciegos_Lee90"])
        assert group["retained"] == pr[name]["retenidos"] and 1000*f0 > n0
        metrics[prefix+"IslandBase"] = fraction(n0,n,1)
        if prefix == "k":
            metrics["kIslandBlind"] = fraction(f0,f,1)
        else:
            assert metrics["islandsBlind"] == fraction(f0,f,1)
        metrics[prefix+"ZeroRisk"] = fraction(f0,n0,3)
        metrics[prefix+"PositiveRisk"] = fraction(f-f0,n-n0,3)
        metrics[prefix+"UnionBase"] = fraction(group["unanimous"],group["retained"],2)
        metrics[prefix+"SelfBlind"] = tex_count(group["own_blind"])
        metrics[prefix+"SelfErrors"] = tex_count(group["own_errors"])
        metrics[prefix+"ExteriorRequired"] = tex_count(group["exterior_required"])
    metrics.update(pKunlun=probability(primary_logp["Kunlun"]),pWillow=probability(primary_logp["Willow"]),
                   pBicycle=probability(bb_logp["BP+LSD"]),pBand=probability(times["BP+LSD"]["log_p"]))
    main_rows = []
    def main_row(label,n,accepted,k,g,test,digits,logp):
        assert abs(k/g-test['RR']) < 1e-9
        low,high=test['IC95_RR']
        return row(label,comma(n),comma(accepted),f"{comma(k)} / {comma(g)}",
                   rf"\({test['RR']:.{digits}f}\;[{low:.2f},{high:.2f}]\)",rf"\({displayed_p(logp)}\)")
    for name, label, places in [('Kunlun','Kunlun, BP+OSD-CS-7',3),('Willow','Willow, Google-RL',3),
                               ('BB72',r'BB72, BP+LSD (\(0.004\))',2)]:
        o=pr[name]
        main_rows.append(main_row(label,o['filas'],o['retenidos'],o['errores']['Lee'],o['errores']['G'],o['contrastes']['Lee'],places,primary_logp[name]))
    for predictor in ('BP+LSD','Relay-BP'):
        v=bb['estadisticas'][predictor]['curvas']['90']
        main_rows.append(main_row(rf'BB144, {predictor} (\(0.0055\))',bb['n'],v['retenidos'],v['riesgos']['Lee']['k'],
                                  v['riesgos']['G']['k'],v['pares']['Lee/G'],2,bb_logp[predictor]))
    control_rows = []
    clean_control = control["cells"]
    for key,label in [('w3Z10',r'Willow \(d=3\)'),('w5Z10',r'Willow \(d=5\)'),('w7Z10',r'Willow \(d=7\)'),
                      ('k4Z1',r'Kunlun \([[18,4,4]]\)'),('k6Z1',r'Kunlun \([[18,6,3]]\)')]:
        c=clean_control[key]
        filenames = hardware["instancias"][key]["archivos"]
        model_name = filenames[-1] if key.startswith("w") else filenames[0]
        assert c["model"]["model_sha256"] == hardware["entradas"][model_name]["sha256"]
        assert c["model"]["model_file"] == Path(model_name).name
        h,s=c["hardware"],c["DEM"]
        for origin in (h,s):
            islands,dep=origin['islands'],origin['BP+LSD']
            for item in (islands['acceptance'],islands['retained'],islands['zero_risk'],dep['blind_failure_share']):
                assert item['rate']==item['k']/item['n']
            assert dep['lee']['k']-dep['gap']['k']==dep['b']-dep['c']
            assert abs(dep['RR']-dep['lee']['k']/dep['gap']['k']) < 1e-12
        assert s['BP+LSD']['lee']['n']==s['BP+LSD']['gap']['n']==45000
        assert s['islands']['n']==(2000 if key=='w7Z10' else 50000) and s['BP+LSD']['n']==50000
        hw=hardware['instancias'][key]['principal']['punto_ciego']['riesgo_islas_pfail_cero']
        assert (hw['k'],hw['n'])==(h['islands']['zero_risk']['k'],h['islands']['zero_risk']['n'])
        assert h['BP+LSD']['RR']==rr(key,'BP+LSD',90)
        def pair(get,places):
            return ' / '.join(f"{get(x):.{places}f}" for x in (h,s))
        control_rows.append(row(label, pair(lambda x:100*x['islands']['zero_risk']['rate'],3),
                       pair(lambda x:100*x['BP+LSD']['blind_failure_share']['rate'],1),
                       pair(lambda x:x['BP+LSD']['RR'],3)))
    def dem_contrast(key,col,places):
        c=clean_control[key]
        d,h=[c[x]['islands']['zero_risk']['rate'] for x in ('DEM','hardware')]
        value=100*((d-.001) if col=='DEM_minus_local_cut_pp' else (h-d))
        assert abs(value-c['contrasts_pp']['island_zero'][col])<1e-12
        return f"{value:.{places}f}"
    metrics.update(wDEM=dem_contrast('w3Z10','DEM_minus_local_cut_pp',3),
                   wDiff=dem_contrast('w3Z10','hardware_minus_DEM_pp',3),
                   kDEM=dem_contrast('k4Z1','DEM_minus_local_cut_pp',3),
                   kDiff=dem_contrast('k4Z1','hardware_minus_DEM_pp',3),
                   blindFloor=f"{min(c['DEM']['BP+LSD']['blind_failure_share']['rate'] for c in clean_control.values())*100:.1f}",
                   distanceCap=clean_control['w7Z10']['DEM']['islands']['acceptance']['k'],
                   distanceHW=clean_control['w7Z10']['hardware']['islands']['acceptance']['k'])
    assert all(clean_control['w7Z10'][pop]['islands']['retained']['k']==0 for pop in ('hardware','DEM'))
    staged = []
    for predictor in ('BP+LSD','Relay-BP'):
        opts=bands['BB144/'+predictor]['retenciones']['90']['bandas']
        b=opts['20']; comp=b['Lee_sobre_dos_etapas']
        measured=times[predictor]
        p=rf"\({displayed_p(measured['log_p'])}\)"
        staged.append(row(predictor,f"{b['riesgo']['k']} / {opts['100']['riesgo']['k']}",
                          rf"\({comp['RR']:.2f}\) ({p})",
                          f"{measured['band_ms']:.2f} / {measured['full_ms']:.2f}"))
    return dict(values="\n".join(rf"\expandafter\def\csname x:{k}\endcsname{{{v}}}" for k,v in sorted(metrics.items())),
                primary="\n".join(main_rows),control="\n".join(control_rows),stages="\n".join(staged))


def check_printed_ratios(paper, blocks, numbers_by_label):
    keys = ("con_pfail_definidoislas", "con_pfail_definidocomparador",
            "aceptadosislas", "aceptadoscomparador")
    labels = ("tab:defined-islands", "tab:defined-comparator", "tab:acceptedstrata", "tab:accepted-comparator")
    for label_id, key in zip(labels, keys, strict=True):
        number = int(numbers_by_label[label_id])
        section = paper.split(f"Table {number - 1}:", 1)[1].split(f"Table {number}:", 1)[0]
        printed = [line.split() for line in section.splitlines()
                   if re.match(r"^\s*[WK]\d[XZ]\d+∗?\s+\d+/\d+\s", line)]
        for source_row, fields in zip(blocks[key].splitlines(), printed, strict=True):
            label, low, _, _, high, _, _, _ = source_row.split(" & ")
            k0, n0 = map(int, low.split("/"))
            k1, n1 = map(int, high.split("/"))
            expected = "–"
            if n0 and n1 and k1:
                milli = round(Fraction(1000 * k0 * n1, n0 * k1))
                expected = f"{milli // 1000}.{milli % 1000:03d}"
            assert (fields[0], fields[-1]) == (label.replace("$^*$", "∗"), expected), (number, label)


def check_terminology(body, paper):
    # The published titles in the bibliography are transcribed verbatim.
    prose = re.sub(r"\\(?:x?val)\{\w+\}", "", body)
    main_text, _ = re.split(r"(?m)^[ \t]*References[ \t]*\r?$", paper.replace("\f", "\n"), maxsplit=1)
    for regex in (DEVELOPMENT_TERMS, SAMPLE_TERMS):
        for text in (prose, main_text):
            match = regex.search(text)
            assert match is None, match.group()


def tex_command(cmd, directory):
    job=subprocess.run(cmd,cwd=directory,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
    if job.returncode:
        raise RuntimeError(job.stdout.decode(errors="replace")[-4000:])


def check_displayed_figures(source, forbidden, paper):
    """Check vector word extents against the actual opaque replacements in the published TeX."""
    from xml.etree import ElementTree
    assert r"\put(21,#1){\color{white}\rule{463bp}{#2bp}}" in source
    editions = dict(re.findall(r"\\csname figureEdition@(\w+)\\endcsname\{%(.*?)\\end\{picture\}",source,re.S))
    for fig in (HERE/"figures").glob("*.pdf"):
        edition = editions.get(fig.stem, "")
        boxes = [(float(y),float(y)+float(h)) for y,h in re.findall(
            r"\\replaceFigureLine\{([\d.]+)\}\{([\d.]+)\}",edition)]
        page = ElementTree.fromstring(subprocess.check_output(["pdftotext","-bbox",str(fig),"-"])).find(".//{*}page")
        height = float(page.attrib["height"])
        for word in page.findall(".//{*}word"):
            if any(re.search(pat, word.text or "") for pat in (forbidden, DEVELOPMENT_TERMS, SAMPLE_TERMS)):
                x0,x1,y0,y1 = [float(word.attrib[k]) for k in ("xMin","xMax","yMin","yMax")]
                assert 21 <= x0 <= x1 <= 484 and any(lo <= height-y1 <= height-y0 <= hi for lo,hi in boxes), (fig.name,word.text)
        assert not any(re.search(pat,edition) for pat in (forbidden,DEVELOPMENT_TERMS,SAMPLE_TERMS))
    joined = " ".join(paper.split())
    assert "Initial shots excluded." in joined and "Retention under island postselection on Willow" in joined


def run(no_latex=False, regen_figures=False):
    if not __debug__:
        raise RuntimeError("Run without -O to enable scientific assertions.")
    inputs = extract("paper_inputs")
    for name, expected_sha in inputs["published"].items():
        assert digest((HERE/name).read_bytes()) == expected_sha, name
    def check_figures(folder):
        for entry in inputs["figures"]:
            for asset in entry["files"].values():
                assert digest((folder/asset["path"]).read_bytes()) == asset["sha256"], asset["path"]
    check_figures(HERE/"figures")
    if regen_figures:
        with tempfile.TemporaryDirectory() as directory:
            plots.main(["--output", directory])
            check_figures(Path(directory))
    raw_source = (HERE / "main.tex").read_bytes()
    sealed = re.findall(rb"(?ms)^%<data:\w+>\r?\n.*?^%</data>(?:\r?\n|$)", raw_source)
    assert len(sealed) == 22 and digest(b"".join(sealed)) == SEALED_BLOCKS, "Original data block bytes changed"
    source = raw_source.decode("utf8").replace("\r\n", "\n")
    supplied=MARK.findall(source)
    blocks=expected()
    assert len(supplied)==len(blocks) and all(s.rstrip("\n")==blocks[k] for k,s in supplied) and set(dict(supplied))==set(blocks), "Numerical text/table mismatch"
    names=set(re.findall(r"\\val\{(\w+)\}",source))
    assert names==set(re.findall(r"\\csname q:(\w+)\\endcsname",blocks["claims"])), "Unbound or unused numerical claim"
    extra = transfer_blocks()
    added = TRANSFER.findall(source)
    assert len(added) == len(extra) and {k:v.rstrip("\n") for k,v in added} == extra
    names = set(re.findall(r"\\xval\{(\w+)\}", source))
    assert names == set(re.findall(r"\\csname x:(\w+)\\endcsname", extra["values"]))
    # Data expressions above establish values. Guard against silently adding or changing a literal in prose.
    body=TRANSFER.sub("",MARK.sub("",source)).split(r"\begin{document}",1)[1].split(r"\bibliographystyle",1)[0]
    numbers=r"\\x?val\{\w+\}|\d+(?:[.,]\d+)*|\b(?:zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|fourteen|sixteen|twenty|hundred|thousand)\b"
    assert digest("\n".join(re.findall(numbers,body,re.I)).encode())==NUMERICAL_PROSE, "Review changed numerical prose"
    verify_result_context(source)
    forbidden=r"\b(?:G[1-5]|M2|B[2-4]|V45|R42|O10|P3\.[78])\b"
    visible="\n".join(x.partition("%<")[0] for x in source.splitlines() if not x.lstrip().startswith("%"))
    assert not re.search(forbidden,visible)
    entries = re.findall(r"^@\w+\{([^,]+),", (HERE / "refs.bib").read_text(encoding="utf8"), re.M)
    # The additional surface-gap entry is embedded in the TeX source for both build paths.
    supplemental = re.search(r"\\begin\{filecontents\*\}\{[^}]+\.bib\}(.*?)\\end\{filecontents\*\}",source,re.S)
    supplement_entries = re.findall(r"^@\w+\{([^,]+),", supplemental[1], re.M)
    assert supplement_entries == ["gidney2023"]
    entries.extend(supplement_entries)
    keys = set(entries)
    assert len(keys) == len(entries), "Duplicate bibliography key"
    cited={k for group in re.findall(r"\\cite[pt]?\{([^}]+)\}",source) for k in group.split(",")}
    assert keys==cited
    assert len(entries) == 65
    # Check the displayed text even when the TeX toolchain is skipped.
    paper_text = subprocess.check_output(["pdftotext","-layout",str(HERE/"main.pdf"),"-"]).decode("utf8")
    check_terminology(body,paper_text)
    check_displayed_figures(source,forbidden,paper_text)
    if no_latex:
        return "26 numerical blocks, 10 figure hashes, 65 citation keys; LaTeX skipped"
    with tempfile.TemporaryDirectory() as temp:
        tmp=Path(temp)
        for name in ("main.tex","refs.bib"):
            shutil.copyfile(HERE/name,tmp/name)
        (tmp/"figures").mkdir()
        for fig in (HERE/"figures").glob("*.pdf"):
            shutil.copyfile(fig,tmp/'figures'/fig.name)
        for cmd in (["pdflatex","-halt-on-error","-interaction=nonstopmode","main.tex"],["bibtex","main"],
                    ["pdflatex","-halt-on-error","-interaction=nonstopmode","main.tex"],["pdflatex","-halt-on-error","-interaction=nonstopmode","main.tex"]):
            tex_command(cmd,tmp)
        log=(tmp/"main.log").read_text(errors="replace")
        assert not re.search(r"undefined|Overfull \\[hv]box|^!", log, re.I|re.M)
        assert "Warning--" not in (tmp/"main.blg").read_text(errors="replace")
        embedded=source.split("%<inlinebibliography>\n")[1].split("\n%</inlinebibliography>")[0]
        assert embedded==(tmp/"main.bbl").read_text(encoding="utf8").rstrip(), "Inline and BibTeX bibliographies differ"
        def pdftext(path):
            return subprocess.check_output(["pdftotext","-layout",str(path),"-"]).decode("utf8")
        resolved = re.findall(r"^\\bibcite\{([^}]+)\}", (tmp / "main.aux").read_text(encoding="utf8"), re.M)
        assert len(resolved) == len(cited) and set(resolved) == cited, "Unresolved bibliography entry"
        assert (HERE / "main.pdf").read_bytes() == (tmp / "main.pdf").read_bytes(), "Clean PDF differs byte for byte"
        paper=pdftext(HERE/"main.pdf")
        assert paper==pdftext(tmp/"main.pdf") and not re.search(forbidden,paper) and not re.search(r"\[\s*\?\??\s*\]",paper)
        checked = {"thm:recompose": 1, "thm:blind-risk": 2, "lem:exterior-gap": 1, "rem:half-distance": 1,
                   "prop:bilateral": 1, "prop:obstruction": 2, "prop:completion": 3,
                   "tab:transfer": 4, "tab:matched-dem": 5, "tab:dt": 13, "tab:da": 14,
                   "tab:defined-islands": 15, "tab:defined-comparator": 16, "tab:acceptedstrata": 17,
                   "tab:accepted-comparator": 18, "tab:score-sensitivity": 19}
        aux = (tmp/"main.aux").read_text(encoding="utf8")
        numbers_by_label = dict(re.findall(r"\\newlabel\{([^}]+)\}\{\{([^}]+)\}", aux))
        assert all(numbers_by_label[key] == str(value) for key, value in checked.items())
        check_printed_ratios(paper, blocks, numbers_by_label)
        for key, kind, number in (("thm:recompose","theorem",1),("thm:blind-risk","theorem",2),
                                  ("prop:bilateral","proposition",1),("prop:obstruction","proposition",2),
                                  ("prop:completion","proposition",3),("lem:exterior-gap","lemma",1),
                                  ("rem:half-distance","remark",1)):
            assert re.search(r"(?m)^\\newlabel\{"+re.escape(key)+r"\}[^\n]*\{"+kind+r"\."+str(number)+r"\}",aux)
        assert source.count(r"\begin{theorem}") == 2 and source.count(r"\begin{proposition}") == 3
        assert r"2F\ge\dc\) when \(C\le F\)" in source and r"\(F+C\ge\dc\)" in source
        assert r"\citep{gidney2023}" in source and r"\citep{wills}" in source
        assert numbers_by_label["sec:transfer"] == "5.5"
        external = ("fig:arch", "fig:blind", "fig:tail", "fig:hw", "fig:scale")
        diagrams = ("fig:tikz_recompose", "fig:tikz_blind", "fig:tikz_tail")
        assert len({numbers_by_label[key] for key in external + diagrams}) == 8
        printed_hashes = {left + right: number for number, left, right in re.findall(
            r"(?m)^[ \t]*(\d+)[ \t]+([0-9a-f]{32})[ \t]*([0-9a-f]{32})[ \t]*\r?$", paper)}
        for key, row in zip(external, blocks["hashes"].splitlines(), strict=True):
            pdf_hash = "".join(re.findall(r"\\texttt\{([0-9a-f]{32})\}", row))
            assert printed_hashes[pdf_hash] == numbers_by_label[key], key

        assert numbers_by_label["sec:zero-score-risk"] == "5.3" and numbers_by_label["app:quota"] == "B.4"
        assert not re.search(r"\b(?:Lemma\s+A|Theorem\s+B|Proposition\s+C)\b", paper)
        check_terminology(body, paper)
        first_page = paper.split(chr(12),1)[0]
        assert re.search(r"pfail\s*=\s*0\s*⇐⇒\s*ker\s+HU\s+⊆\s+ker\s+LU", first_page), "Rank criterion missing from page one"
        assert paper.count(chr(12))==42 and len(re.findall(r"\\figfile\{",source))==5
        abstract = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}",source,re.S)[1]
        word_count = len(re.sub(r"\\\(.*?\\\)", "M", abstract).split())
        assert 0 < word_count <= 210, word_count
        # Build independently with neither a .bbl, a refs.bib, nor the state from the BibTeX run.
        solo = tmp / "embedded"
        solo.mkdir()
        shutil.copyfile(tmp/"main.tex",solo/"main.tex")
        shutil.copytree(tmp/"figures",solo/"figures")
        latex = ["pdflatex","-halt-on-error","-interaction=nonstopmode","main.tex"]
        for _ in range(3):
            tex_command(latex,solo)
        assert not (solo/"main.bbl").exists() and not (solo/"refs.bib").exists()
        solo_log=(solo/"main.log").read_text(errors="replace")
        assert not re.search(r"undefined|Overfull \\[hv]box|^!",solo_log,re.I|re.M)
        assert (solo/"main.pdf").read_bytes()==(tmp/"main.pdf").read_bytes()
        return "26 numerical blocks, 10 figure hashes, 42 pages, 65 resolved references, 0 overfull or undefined; both PDFs byte-identical"
