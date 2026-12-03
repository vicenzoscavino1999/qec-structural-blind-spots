"""Build the five single-column G5 figures from byte-verified, sealed research JSONs.

Run with the project's Python, -B, and PYTHONDONTWRITEBYTECODE=1. With --output
one can reproduce the figures in an empty directory. No circuit files, shots,
prior scripts, checkpoints, network resources or precomputed images are inputs.
"""
from __future__ import annotations

import argparse
from collections import Counter
from decimal import Decimal, ROUND_FLOOR, localcontext
from fractions import Fraction
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sys
import tempfile
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch, Ellipse
from matplotlib.ticker import FuncFormatter, MaxNLocator, NullFormatter
import numpy as np

from ..core.extracts import extract, MANIFEST_SHA256
VALID = "b4_hardware_validacion"
ROBUST = "b4_hardware_robustez"
ANCHORS = {
    VALID: "978fd1a2f35b6729a6e11c7749ad0496aa7f0e03c7347c80e035c453c0109058",
    ROBUST: "92588eeb52ac83820fa8638d39cc51a25deb15bb2d788f6ba65662182e104e38",
}
STEMS = (
    "fig1_arquitectura_multisolver", "fig2_punto_ciego_exterior",
    "fig3_residuo_pesado_d7", "fig4_hardware_willow_kunlun", "fig5_rigor_numerico_escala",
)
WIDTH = 6.95
BLUE, ORANGE, GREEN, RED = "#0072B2", "#E69F00", "#009E73", "#D55E00"
SKY, PINK, INK, GRAY = "#56B4E9", "#CC79A7", "#202A32", "#53616B"
GRID = "#DBE2E6"
SIZE = r"$|R|_{\max}$"
PF = r"$p_{\rm fail}$"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans",
    "font.size": 8.3, "axes.labelsize": 8.3, "axes.titlesize": 9,
    "xtick.labelsize": 7.6, "ytick.labelsize": 7.6, "legend.fontsize": 7.5,
    "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": GRAY,
    "xtick.color": INK, "ytick.color": INK, "axes.spines.top": False,
    "axes.spines.right": False, "axes.linewidth": .65,
    "xtick.major.width": .65, "ytick.major.width": .65,
    "xtick.major.size": 3, "ytick.major.size": 3,
    "pdf.fonttype": 42, "pdf.use14corefonts": False, "axes.unicode_minus": True,
    "axes.formatter.use_mathtext": True, "savefig.facecolor": "white",
})
if hasattr(sys, "set_int_max_str_digits"):
    sys.set_int_max_str_digits(0)  # Authenticated exact integer certificates exceed 30,000 digits.


def digest(b):
    return hashlib.sha256(b).hexdigest()


class Sources:
    """Resolve scientific extracts and the SHA-256 of each complete source."""
    def __init__(self):
        self.cache, self.hashes, self.used = {}, {}, set()
        self.paper = extract("paper_inputs")

    def read(self, name):
        if name not in self.cache:
            if name in (VALID, ROBUST):
                value = extract("hardware")["validation" if name == VALID else "temporal"]
            else:
                value = self.paper["science"][name]
            self.cache[name] = value
            self.hashes[name] = self.paper["source_hashes"][name]
            if name in ANCHORS:
                assert self.hashes[name] == ANCHORS[name]
        self.used.add(name)
        return self.cache[name]


def rat(v):
    """The decimal endpoints are independent checks on each plotted rational."""
    if not isinstance(v, dict):
        return Fraction(str(v))
    value = Fraction(int(v["n"]), int(v["d"]))
    lo, hi = map(Fraction, v["decimal"])
    assert lo <= value <= hi
    return value


def outward_floor(v, digits):
    with localcontext() as ctx:
        ctx.prec = digits + 13
        return (Decimal(v.numerator) / Decimal(v.denominator)).quantize(
            Decimal(1).scaleb(-digits), rounding=ROUND_FLOOR)


def paper(h):
    return plt.figure(figsize=(WIDTH, h), facecolor="white")


def heading(fig, y, label, title):
    fig.text(.045, y, f"({label})  {title}", va="top", weight="bold", fontsize=10.6)


def note(fig, x, y, text, **kw):
    fig.text(x, y, text, va="top", fontsize=kw.pop("fontsize", 7.8), color=kw.pop("color", GRAY), **kw)


def grid(ax, axis="y"):
    ax.set_axisbelow(True)
    ax.grid(axis=axis, color=GRID, lw=.54)


def key(color, label, marker=None, ls="-"):
    return Line2D([], [], color=color, marker=marker, ls=ls, lw=1.35, ms=4, label=label)


def legend(fig, handles, x, y, cols, **kw):
    return fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(x, y),
                      bbox_transform=fig.transFigure, borderaxespad=0, frameon=False,
                      ncol=cols, handlelength=kw.pop("handlelength", 1.7), handletextpad=.5,
                      columnspacing=kw.pop("columnspacing", 1.4), **kw)


def hband(ax, lo, hi, y, color, marker=None):
    assert lo <= hi
    ax.plot([lo, hi], [y, y], color=color, lw=1.6, solid_capstyle="round")
    ax.plot([lo, hi], [y, y], ls="none", marker="|", ms=6, color=color)
    if marker:
        ax.plot(hi, y, ls="none", marker=marker, ms=3.5, color=color)


def percent_ticks(x, _):
    return f"{x:g}"


def paired_point(ax, value, ci, y, color, marker):
    lo, hi = ci
    assert lo <= hi
    ax.hlines(y, 100*lo, 100*hi, color=color, lw=1.05)
    ax.plot([100*lo, 100*hi], [y, y], marker="|", color=color, ls="none", ms=3)
    ax.plot(100*value, y, marker, ms=3.7, color=color, mec="white", mew=.35)


def fig1(db):
    cat = db.read("b2_varios_solvers_vectorial")["superficie_d5_t5"]
    summary = db.read("b2_varios_solvers_vectorial_resumen")
    rate = min(cat["reutilizacion"], key=float)
    assert float(rate) == 1e-5 and summary["cumple"]
    assert cat["tamanos_identicos_entre_solvers"] and cat["estructura_recurrencia_identica"]
    assert cat["reutilizacion"][rate]["dentro_del_relleno"]
    methods = {"lsd":"LSD", "bp_lsd":"BP+LSD", "mle":"MLE", "mlc":"MLC", "relay":"Relay-BP"}
    assert set(methods) == set(cat["certificados"])
    cost = summary["costes"]
    times = [cost[k]["recurrencias"] for k in ("g4", "vectorial")]
    saving = 1-times[1]/times[0]
    assert math.isclose(saving,cost["recurrencias_ahorro_relativo"])
    assert math.isclose(times[1],sum(x["segundos"] for x in cat["recurrencias"].values()))
    fig = paper(5.62)
    heading(fig, .981, "a", "Local decoding and the exterior blind spot")
    ax = fig.add_axes([.043,.573,.913,.349], frameon=False)
    ax.set(xlim=(0,1), ylim=(0,1)); ax.axis("off")

    def box(x,y,w,h,fc,ec,txt):
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0.008,rounding_size=.02",
                                    facecolor=fc,edgecolor=ec,linewidth=1.0))
        ax.text(x+w/2, y+h/2, txt, ha="center",va="center",fontsize=8.5)

    def arrow(start, end):
        ax.add_patch(FancyArrowPatch(start,end,arrowstyle="-|>",mutation_scale=9,
                                     linewidth=1.05,color=GRAY,shrinkA=1,shrinkB=1))
    box(.012,.45,.172,.26,"#EDF1F3",GRAY,"Syndrome $s$\nGrowth $G$")
    arrow((.195,.58),(.249,.58))
    ax.add_patch(FancyBboxPatch((.257,.355),.265,.486,boxstyle="round,pad=.008,rounding_size=.04",
                                facecolor="#F2F8FB",edgecolor=BLUE,linestyle=(0,(3,2)),lw=1))
    ax.text(.39,.79,r"Interior $U(s)$",color=BLUE,weight="bold",ha="center",va="center")
    for cx,t in ((.326,r"$R_1$"),(.455,r"$R_m$")):
        ax.add_patch(Ellipse((cx,.565),.088,.20,facecolor="white",edgecolor=BLUE,lw=1.15))
        ax.text(cx,.565,t,ha="center",va="center")
    ax.text(.39,.57,"⋯",ha="center",va="center")
    arrow((.533,.58),(.576,.58))
    box(.584,.45,.147,.26,"#F1F8F5",GREEN,"Local solver\n"+r"$D_{\rm in}$")
    arrow((.742,.58),(.791,.58))
    box(.799,.42,.185,.32,"#F0F3F4",GRAY,"Logical XOR\nAcceptance AND")
    ax.plot(.284,.155,"X",ms=9,color=RED,clip_on=False)
    ax.text(.307,.155,r"Exterior fault with the same $s$ can flip the logical class.",
            va="center",color=INK,fontsize=8.2)
    note(fig,.060,.58,r"In the structural blind spot, $\ker H_U\subseteq\ker L_U$ implies a local score $p_{\rm fail}=0$.")
    heading(fig,.495,"b","Deterministic conditional-risk intervals")
    inst = cat["instancia"]
    note(fig,.045,.450,f"Surface code, $d={inst['distancia']}$, $T={inst['rondas']}$, $p=10^{{{round(math.log10(float(rate)))}}}$. All five solvers share one catalogue.")
    ax = fig.add_axes([.155,.112,.486,.25])
    ax.set_xscale("log"); grid(ax,"x")
    windows = {}
    for row,(name,label) in enumerate(methods.items()):
        for size,offset,color in ((4,.15,BLUE),(6,-.15,RED)):
            raw = cat["certificados"][name][f"tamano<={size}"][rate]["bounds"]["risk"]
            lo,hi = map(rat,raw)
            assert 0 < lo <= hi <= 1
            hband(ax,float(lo),float(hi),len(methods)-row+offset,color,".")
            windows.setdefault(label,{})[str(size)] = raw
    ax.set_yticks(range(len(methods),0,-1), list(methods.values()))
    ax.set_ylim(.58,len(methods)+.42)
    ax.set_xlabel("Accepted logical-failure probability")
    legend(fig,[key(BLUE,SIZE+r"$\leq 4$"),key(RED,SIZE+r"$\leq 6$")],.137,.402,2)
    note(fig,.694,.359,"Recurrence time",fontsize=9,weight="bold",color=INK)
    fig.text(.694,.265,f"−{saving:.1%}",fontsize=19,weight="bold",color=GREEN)
    note(fig,.696,.240,f"{times[0]/60:.1f} → {times[1]/60:.1f} min\nOriginal → shared\nAcross {len(cat['reutilizacion'])} rates",linespacing=1.42)
    return fig, {"surface":inst, "rate":rate, "certified_intervals":windows,
                 "recurrence_seconds":times, "recurrence_fraction_saved":saving}


def witness_nullities(design, witness, distance_lower):
    """Independently back-propagate detector signatures through the BB Z-memory CNOTs.

    A two-qubit fault gives either outgoing signature or their XOR. Repeated
    signatures cannot differ logically since distance exceeds two. At the first
    tick degree growth admits exactly the columns contained in the lit set.
    """
    assert "degree" in design["policy"] and distance_lower > 2 and set(witness["ticks"]) == {1}
    n, rounds = design["catalogue"]["group_size"], design["rounds"]
    assert design["Z_detectors"] == n*(rounds+1)
    width = 6  # BB definition on Z_ell x Z_6: A=x^3+y+y^2 and B=y^3+x+x^2.
    ell, rem = divmod(n,width)
    assert rem == 0 and 2*n == int(re.search(r"\[\[(\d+)",design["code"])[1])
    def shifted(i, dx, dy):
        x,y = divmod(i,width)
        return ((x+dx)%ell)*width+(y+dy)%width
    A = ((3,0),(0,1),(0,2))
    B = ((0,3),(1,0),(2,0))
    def z_edges(side, term):
        x,y = term
        return [(side+shifted(i,-x,-y),3*n+i) for i in range(n)]
    def x_edges(side, term):
        x,y = term
        return [(2*n+i,side+shifted(i,x,y)) for i in range(n)]
    layers = [z_edges(n,A[0]),z_edges(n,A[2])+x_edges(0,A[1]),
              z_edges(0,B[0])+x_edges(n,B[1]),z_edges(0,B[1])+x_edges(n,B[0]),
              z_edges(0,B[2])+x_edges(n,B[2]),z_edges(n,A[1])+x_edges(0,A[0]),
              x_edges(0,A[2])]
    sig = [0]*(4*n)
    for i in range(n):
        bit = 1 << (rounds*n+i)
        for side,terms in ((0,B),(n,A)):
            for dx,dy in terms:
                sig[side+shifted(i,-dx,-dy)] ^= bit
    columns = set(sig[:2*n])
    for t in reversed(range(rounds)):
        for i in range(n):
            sig[2*n+i] = 0
            sig[3*n+i] = (1<<(t*n+i)) ^ (1<<((t+1)*n+i))
        for layer in reversed(layers):
            columns.update(sig)
            for ctrl,targ in layer:
                columns.add(sig[ctrl]^sig[targ])
                sig[ctrl] ^= sig[targ]
        columns.update(sig[:2*n]); columns.update(sig[3*n:])
    columns.discard(0)
    assert len(columns) == design["mechanisms"]
    syndrome = int(witness["s"])
    interior = sorted(m for m in columns if m & ~syndrome == 0)
    pending = syndrome
    ranks, weights = [], []
    while pending:
        region = pending & -pending
        while True:
            grown = region
            for col in interior:
                if col & region:
                    grown |= col
            if grown == region:
                break
            region = grown
        local = [col for col in interior if col & region]
        pivots = {}
        for j,col in enumerate(local):
            vec, coeff = col, 1<<j
            while vec and vec.bit_length() in pivots:
                v,c = pivots[vec.bit_length()]
                vec ^= v; coeff ^= c
            if vec:
                pivots[vec.bit_length()] = vec,coeff
        residual, sol = region,0
        while residual:
            v,c = pivots[residual.bit_length()]
            residual ^= v; sol ^= c
        ranks.append(len(local)-len(pivots)); weights.append(sol.bit_count())
        pending &= ~region
    assert len(ranks) == len(witness["ticks"]) and not any(ranks)
    assert sum(weights) == witness["w_loc"] == len(witness["Y"])
    return ranks,weights


def fig2(db):
    d5 = db.read("m2_punto_ciego_d5")
    exterior = db.read("m2_punto_ciego_cota")
    surface = db.read("g4_superficie_d7_peso5")["configuracion"]
    failures = d5["fallos_aceptados"]["todos"]
    rates = sorted(failures["masa"],key=float)
    small,large = rates[0],rates[-1]
    sizes = sorted(map(int,failures["por_z"]))
    bins, gains, peaks = {},{},{}
    assert "L_ext <= 1" in exterior["regla_diagnostica"]
    for p in (large,small):
        bins[p] = [failures["por_z"][str(s)][p]/failures["masa"][p] for s in sizes]
        assert math.isclose(sum(bins[p]),1)
        peaks[p] = sizes[int(np.argmax(bins[p]))]
        m = exterior["instancias"]["d5"]["masas"][p]
        gains[p] = float(m["cota base de G4 P(B | A)"])/float(m["cota P(B | A_nuevo)"])
        assert math.isclose(gains[p],m["cota base / cota nueva"])
    assert len(set(peaks.values())) == 1
    bb72 = db.read("m2_punto_ciego_bb72")
    rows72 = bb72["fallos_aceptados"]
    zero = rows72["por_Delta"]["0"]["historias"]
    positive = sum(v["historias"] for k,v in rows72["por_Delta"].items() if int(k)>=1)
    assert zero+positive == rows72["historias"] == bb72["regresion"]["trios"][0]
    d72 = db.read("b3_distancia_circuito")["payload"]["BB72"]
    assert d72["lower"] == d72["upper"]
    v2 = db.read("b3_v2")["payload"]; v5 = db.read("b3_v5")["payload"]
    d144 = db.read("b3_distancia_k8")["payload"]
    assert d144["lower"] == d144["k"]+1 and len(d144["upper_witness"]) == d144["upper"]
    assert d144["upper"] == v5["observed_circuit_upper"]
    parts, pairs = Counter(),Counter()
    refinements = []
    by_weight = Counter()
    for row in v2["table"]:
        by_weight[row[0]] += row[-1]
    for row in v5["table"]:
        w,w_loc,wg,_,lo,hi,old_lo,dhi,_,n = row
        assert (lo-wg,hi-wg)==(old_lo,dhi)
        dlo = max(old_lo,d144["lower"]-2*w_loc)  # Lemma A with the later distance certificate.
        assert dlo<=dhi
        if dlo>old_lo:
            refinements.append((w_loc,old_lo,dlo,dhi,n))
        parts[w] += n; pairs[dlo,dhi] += n
    assert refinements == [(0,8,9,11,8)]
    assert all(parts[w]==n for w,n in by_weight.items())
    earlier,consolidated = Counter(),Counter()
    for row in v2["table"]:
        earlier[row[0],row[6]] += row[-1]
    for row in v5["table"]:
        if row[0] in by_weight:
            consolidated[row[0],row[6]] += row[-1]
    assert earlier == consolidated
    indexed = v5["per_AF_catalog_index"]
    assert len({r[0] for r in indexed})==sum(pairs.values())==len(indexed)
    assert Counter(tuple(r[1:]) for r in indexed)=={tuple(row[:-1]):row[-1] for row in v5["table"]}
    # Translating a detector syndrome preserves emptiness. V2 identifies each indexed orbit.
    empty = {idx for idx,rep,_ in v2["membership_AF_index_orbit_translation"]
             if int(v2["representatives"][rep]["s"])==0}
    improved = {r[0] for r in indexed if d144["lower"]-2*r[2]>r[7]}
    assert improved==empty and len(empty)==refinements[0][-1]
    witness = v5["W_observed"]
    ranks,weights = witness_nullities(db.read("g4_bb144_t3"),witness,d144["lower"])
    ext = db.read("b3_exterior_l_ext")["payload"]
    projections = {}
    for s,rec in ext["syndromes"].items():
        assert rec["accepted"] and rec["structurally_blind"]
        result = {"L_ext":rec["L_ext"]}
        a = rat(rec["a_s"])
        for name,field in (("delta","u_J_1"),("failure","u_J_L_wrong")):
            points = []
            upper = "upper_delta" if name=="delta" else "upper_conditional_failure"
            for k,c in sorted(rec["comparisons"].items(),key=lambda t:int(t[0])):
                assert c["J"] == rec["controls_order"][:int(k)] and len(c["J"])==int(k)
                u = rat(c[field]); bound = rat(c[upper])
                assert bound == u/(a+u)
                points.append((int(k),float(bound)))
            assert all(b[1]<=a0[1] for a0,b in zip(points,points[1:]))
            result[name] = points
        if "lower_delta" in rec:
            lower = rat(rec["lower_delta"][str(ext["rate_for_projections"])])
            assert float(lower) <= min(v for k,v in result["delta"])
            result["lower_label"] = str(outward_floor(lower,9))
        projections[s] = result

    fig = paper(7.75)
    heading(fig,.984,"a","Accepted failures concentrate at one island size")
    note(fig,.045,.948,f"Surface code, $d={surface['distancia_referencia']}$, $T={surface['rondas_referencia']}$. "
         f"Shares within the enumerated accepted-failure mass (fault weight ≤ {max(map(int,d5['pesos']))}).")
    ax = fig.add_axes([.115,.730,.493,.157])
    for p,offset,color in ((large,-.19,BLUE),(small,.19,ORANGE)):
        ax.bar(np.array(sizes)+offset,np.array(bins[p])*100,width=.36,color=color)
        peak = peaks[p]; share = 100*max(bins[p])
        ax.annotate(f"{share:.1f}%",(peak+offset,share),xytext=(0,3),textcoords="offset points",
                    ha="right" if offset<0 else "left",fontsize=7.4,color=INK)
    ax.set(xticks=sizes,xlabel=SIZE+" (detectors)",ylabel="Mass share (%)")
    ax.set_ylim(0,100); grid(ax)
    legend(fig,[Patch(color=BLUE,label=f"$p={float(large):g}$"),
                Patch(color=ORANGE,label=rf"$p=10^{{{round(math.log10(float(small)))}}}$")],.109,.916,2)
    note(fig,.666,.896,r"$L_{\rm ext}$ diagnostic",fontsize=9.2,weight="bold",color=INK)
    note(fig,.666,.85,"Upper-bound reduction after\nremoving blind syndromes\nwith "+r"$L_{\rm ext}\leq 1$",linespacing=1.38)
    note(fig,.666,.763,f"{gains[large]:.2f}×  at  {float(large):g}\n{gains[small]:.1f}×  at  "+rf"$10^{{{round(math.log10(float(small)))}}}$",
         color=GREEN,weight="bold",linespacing=1.5)
    heading(fig,.638,"b","Circuit-level exponent gaps in bicycle codes")
    note(fig,.048,.595,f"BB72  ·  $d_{{\\rm circ}}={d72['lower']}$",weight="bold",color=INK)
    note(fig,.048,.552,f"Weight-three failures\nΔ = 0     {zero:,}\nΔ ≥ 1     {positive:,}",linespacing=1.5)
    note(fig,.409,.595,"BB144  ·  "+rf"$ {d144['lower']}\leq d_{{\rm circ}}\leq {d144['upper']}$  ·  {len(indexed):,} readout failures",
         weight="bold",color=INK)
    ax = fig.add_axes([.468,.448,.484,.100])
    groups = sorted(pairs)
    ax.bar(range(len(groups)),[pairs[t] for t in groups],color=[BLUE if l==u else SKY for l,u in groups],width=.68)
    ax.set_xticks(range(len(groups)),[str(l) if l==u else f"[{l},{u}]" for l,u in groups])
    ax.set_ylabel("Count"); ax.set_ylim(0,max(pairs.values())*1.36)
    ax.set_yticks([0,1000]); grid(ax)
    for i,t in enumerate(groups):
        ax.annotate(f"{pairs[t]:,}",(i,pairs[t]),xytext=(0,3),textcoords="offset points",ha="center",fontsize=7)
    note(fig,.048,.400,f"BB144 witness with $w_{{\\rm loc}}={witness['w_loc']}$, {len(ranks)} islands of nullity {max(ranks)}.")
    note(fig,.468,.400,f"All Δ ≥ {min(a for a,_ in pairs)}. Brackets give certified intervals.",fontsize=7.4)
    heading(fig,.342,"c","Exterior probability and logical-failure bounds")
    legend(fig,[key(BLUE,r"$\delta(s)$ upper","o"),key(RED,r"$P(B\mid s)$ upper","s")],.044,.306,2)
    note(fig,.619,.298,f"Surface $d={surface['distancia']}$, $p={ext['rate_for_projections']}$.")
    for j,(s,proj) in enumerate(sorted(projections.items(),key=lambda t:int(t[0]))):
        ax = fig.add_axes([.137+j*.467,.106,.332,.115])
        for name,col,marker in (("delta",BLUE,"o"),("failure",RED,"s")):
            xx,yy = zip(*proj[name])
            ax.plot(xx,yy,color=col,marker=marker,ms=4,lw=1.3)
        ax.set_title(f"$s={s}$,  $L_{{\\rm ext}}={proj['L_ext']}$",fontsize=8.5)
        ax.set_xticks(xx); ax.set_xlabel("Projected checks")
        ax.ticklabel_format(axis="y",style="plain",useOffset=False)
        grid(ax)
        if "lower_label" in proj:
            lr = float(proj["lower_label"])
            ax.axhline(lr,color=BLUE,alpha=.6,ls=":",lw=1)
            ax.set_ylim(min(v for _,v in proj["failure"])-.00022,1.0002)
            ax.set_yticks([.998,.999,1]); ax.yaxis.set_major_formatter(FuncFormatter(lambda x,_:f"{x:.3f}"))
            note(fig,.516,.045,f"Blue dotted line: lower bound δ(s) ≥ {proj['lower_label']}\n"
                 "(applies to δ, not P(B | s)).",fontsize=7.3,linespacing=1.12)
        else:
            ax.set_ylim(-.04,1.04); ax.set_ylabel("Bound"); ax.set_yticks([0,.5,1])
            y=proj["failure"]
            note(fig,.065,.031,f"Failure upper bound falls from {y[0][1]:.3f} to {y[-1][1]:.3f}.",fontsize=7.3)
    return fig, {"mass_fraction_by_size":dict(zip(map(str,sizes),zip(bins[large],bins[small]))),
                 "rates_in_order":[large,small], "exterior_bound_gain":gains,"bb72_gap_counts":[zero,positive],
                 "bb144_gap_intervals":[[a,b,pairs[a,b]] for a,b in groups],"witness_nullities":ranks,
                 "witness_local_weights":weights,"projected_bounds":projections}


def upper_sci(q, places=4):
    """Round towards +infinity to the requested number of decimal places in the mantissa."""
    exponent = Decimal(str(float(q))).adjusted()
    scale = Fraction(10)**(exponent-places)
    mantissa = -((-q)//scale)
    upper = mantissa*scale
    assert upper >= q and upper-scale < q
    return f"{float(upper/Fraction(10)**exponent):.{places}f}",exponent


def fig3(db):
    heavy = db.read("b3_residuo_pesado")["payload"]
    g4 = db.read("g4_superficie_d7_peso5")
    previous = db.read("g4_surface_d7_t3")
    rate = str(heavy["physical_rate"])
    assert (heavy["distance"],heavy["rounds"]) == (g4["configuracion"]["distancia"],g4["configuracion"]["rondas"])
    old = g4["cotas"][rate]
    cuts = sorted(map(int,heavy["cutoffs"]))
    tail6 = rat(heavy["T6"])
    names = ["tail","non_neutral_background","open_current","longer_paths","interior_pair","geodesic"]
    stacks = [[tail6]+[Fraction(0)]*(len(names)-1)]
    sums = [tail6]
    for k in cuts:
        rec = heavy["cutoffs"][str(k)]
        comp = [sum(rat(heavy["layers"][str(j)][key]) for j in cuts if j<=k) for key in names[2:]]
        row = [rat(rec["tail"]),rat(rec["non_neutral_background"]),*comp]
        assert sum(comp) == rat(rec["accepted_failure_sum"])
        assert sum(row)==rat(rec["upper"]) and sum(row)<sums[-1]
        stacks.append(row); sums.append(sum(row))
    final = rat(heavy["U_heavy_upper"])
    gain = tail6/final
    assert final==sums[-1] and gain==rat(heavy["T6_over_upper"])
    laws = heavy["equal_acceptance"]["laws"]
    bands = {law:[rat(v) for v in data["risk_d7"]] for law,data in laws.items()}
    r2 = laws["ley_dem"]["rules"]["R2"]
    dem = laws["ley_dem"]
    # Sufficient joint-mass budget: (F_other + U_heavy) / A_lower <= R2_floor.
    other = rat(dem["joint_failure_d7"][1])-final
    assert other >= rat(heavy["U_light_upper"])
    r2budget = rat(r2["risk_d5"][0])*rat(dem["acceptance_d7"][0])-other
    assert final < tail6/10 < r2budget < tail6
    assert db.hashes["g4_surface_d7_t3"] == g4["huellas_sha256"]["publicado"]
    assert old["publicado_deterministas"] == previous["rates"][rate]["deterministic"]
    prior = [rat(v) for v in old["publicado_deterministas"]["risk"]]
    w5 = {law:[rat(v) for v in old["deterministas_"+law]["risk"]] for law in laws}
    floors, factors = {},{}
    for rule in dem["rules"]:
        floors[rule], factors[rule] = {},{}
        for law,data in laws.items():
            flo = rat(data["rules"][rule]["risk_d5"][0])
            factor = rat(data["rules"][rule]["factor_lower"])
            assert factor == flo/bands[law][1] and factor > 1
            floors[rule][law],factors[rule][law] = flo,factor
    for law in laws:
        assert 0<bands[law][0]<=bands[law][1]<w5[law][1]<prior[1]
    fig = paper(6.90)
    heading(fig,.980,"a","Deterministic compression of the heavy-fault bound")
    note(fig,.045,.942,f"Surface Z memory, $d={heavy['distance']}$, $T={heavy['rounds']}$, $p={rate}$. "
         "Bar labels and percentages are rounded.")
    note(fig,.108,.875,"Total upper bound",weight="bold",color=INK,fontsize=9)
    ax = fig.add_axes([.108,.615,.366,.214])
    x = np.arange(len(sums))
    floor = 10.0**math.floor(math.log10(float(final)))
    ax.set_yscale("log")
    ax.bar(x,np.array(sums,dtype=float)-floor,bottom=floor,width=.54,color=BLUE,zorder=2)
    ax.set_ylim(floor,float(tail6)*2.2)
    ax.set_xlim(-.5,len(x)-.5); ax.set_ylabel("Joint probability bound")
    stages = [rf"Tail $T_{{{cuts[0]}}}$"]+[f"$K={k}$" for k in cuts]
    rounded = [f"{float(v):.4e}".replace("e-0","e−") for v in sums]
    ax.set_xticks(x,[f"{stage}\n{v}" for stage,v in zip(stages,rounded)],fontsize=7)
    grid(ax)
    references = []
    for val,col,ls,label in ((r2budget,RED,"--",f"R2 budget ({float(r2budget):.2g})"),
                             (tail6/10,INK,":",f"10× target ({float(tail6/10):.3g})")):
        references.append(ax.axhline(float(val),color=col,ls=ls,lw=1.15,zorder=3,label=label))
    ax.text(.98,.98,f"{float(gain):.2f}×",ha="right",va="top",weight="bold",fontsize=16,
            color=GREEN,transform=ax.transAxes)
    ax.text(.98,.815,"final reduction",ha="right",va="top",fontsize=7.6,color=INK,transform=ax.transAxes,
            bbox=dict(facecolor="white",edgecolor="none",pad=1))
    legend(fig,references,.100,.549,1,fontsize=7.4,labelspacing=.35)

    note(fig,.570,.875,f"Composition at $K={cuts[-1]}$",weight="bold",color=INK,fontsize=9)
    mix = fig.add_axes([.575,.773,.371,.061])
    components = [("geodesic","Geodesic",BLUE),("longer_paths","Longer paths",GREEN),
                  ("open_current","Open current",ORANGE),("interior_pair","Interior pair",SKY),
                  ("non_neutral_background","Non-neutral background",PINK),
                  ("tail","Unresolved tail","#AAB4BD")]
    shares = {name:mass/final for name,mass in zip(names,stacks[-1],strict=True)}
    assert set(shares)=={name for name,_,_ in components} and sum(shares.values())==1
    left = Fraction(0)
    for i,(name,label,color) in enumerate(components):
        share = shares[name]
        mix.barh(0,float(100*share),left=float(100*left),height=.63,color=color,linewidth=0)
        left += share
        y = .705-i*.037
        fig.add_artist(Line2D([.580],[y],transform=fig.transFigure,marker="s",ms=5.5,
                              color=color,ls="none",mew=0))
        fig.text(.599,y,label,va="center",fontsize=8.0)
        fig.text(.947,y,f"{float(share):.2%}",va="center",ha="right",fontsize=8.0)
    mix.set_xlim(0,100); mix.set_ylim(-.52,.52); mix.set_yticks([])
    mix.set_xticks([0,25,50,75,100],["0%","25%","50%","75%","100%"])
    mix.spines["left"].set_visible(False)
    heading(fig,.458,"b","Conditional logical risk at equal acceptance")
    note(fig,.045,.418,"Proof intervals for the distance-seven decoder and certified distance-five comparison floors.")
    ax = fig.add_axes([.235,.117,.509,.235]); ax.set_xscale("log")
    catalogue_weights = g4["configuracion"]["pesos_enumerados"][-2:]
    labels_y = [f"Weight-{w} catalogue" for w in catalogue_weights] + [
        f"Compressed tail (K ≤ {cuts[-1]})","Distance 5 · R0","Distance 5 · R1","Distance 5 · R2"]
    yy = [6,5,4,2.6,1.6,.6]
    hband(ax,*map(float,prior),yy[0],GRAY,".")
    for off,(law,col,marker) in zip([.13,-.13],[("ley_dem",BLUE,"o"),("ley_circuito",RED,"s")]):
        for y,pair in ((yy[1],w5[law]),(yy[2],bands[law])):
            hband(ax,*map(float,pair),y+off,col,marker)
        for y,rule in zip(yy[3:],dem["rules"]):
            ax.plot(float(floors[rule][law]),y+off,marker,ms=3.7,color=col)
    ax.axhline(3.28,color=GRID,lw=.7)
    ax.set_yticks(yy,labels_y); ax.set_ylim(.20,6.4); grid(ax,"x"); ax.set_xlabel("Conditional failure probability")
    legend(fig,[key(GRAY,"Published interval"),key(BLUE,"DEM","o"),key(RED,"Ideal circuit","s")],.050,.377,3)
    m,e = upper_sci(max(v[1] for v in bands.values()))
    note(fig,.759,.341,"Both laws",weight="bold",color=INK)
    note(fig,.759,.307,rf"$R_7\leq {m}\times 10^{{{e}}}$",color=BLUE)
    note(fig,.759,.249,"Floor / upper bound",fontsize=7.4,weight="bold",color=INK)
    note(fig,.759,.218,"\n".join(f"{k}    ≥ {outward_floor(min(v.values()),2)}×" for k,v in factors.items()),
         linespacing=1.46,color=INK)
    note(fig,.049,.041,"At distance five, R0 thins at random, R1 by local posterior, and R2 by maximum island size.")
    return fig, {"physical_rate":rate,"stack_order":names,"cutoffs":["baseline",*cuts],
                 "stack_probabilities":[list(map(float,row)) for row in stacks],"T6_over_upper":float(gain),
                 "final_component_fractions":{name:float(shares[name]) for name,_,_ in components},
                 "target_R2_sufficient":float(r2budget),"target_tenfold":float(tail6/10),
                 "final_risk":{k:list(map(float,v)) for k,v in bands.items()},
                 "d5_floors":{k:{l:float(f) for l,f in v.items()} for k,v in floors.items()},
                 "equal_acceptance_factors":{k:{l:float(f) for l,f in v.items()} for k,v in factors.items()}}


def cell_key(c):
    group,level,basis,rounds = re.fullmatch(r"([wk])(\d+)([XZ])(\d+)",c).groups()
    return group!="w",int(level),int(rounds),basis!="Z"


def ensure_rate(row):
    if row["n"] == 0:
        assert row["k"]==0 and row["tasa"] is None
    else:
        assert 0<=row["k"]<=row["n"] and math.isclose(row["tasa"],row["k"]/row["n"])
    return row["tasa"]


def fig4(db):
    robust = db.read(ROBUST); validation = db.read(VALID)
    instances = robust["instancias"]
    cells = sorted(instances,key=cell_key)
    assert set(cells) == set(validation["instancias"])
    threshold = validation["politica"]["umbral_pfail"]
    cutoff = max(robust["metodo"]["bloques"])
    block = f"B{cutoff}"
    reads, meta, short, axis_labels = {},{},{},[]
    selected = {"w3Z10","w5Z10","k4Z1"}
    assert selected=={c for c in cells if "confirmatorio_sin_piloto" in instances[c]["lecturas"]}
    for code in cells:
        name = "confirmatorio_sin_piloto" if code in selected else "principal"
        source = instances[code]
        roll = source["lecturas"][name]
        assert roll["n"] == validation["instancias"][code][name]["n"]
        assert roll["n"]+roll["n_excluido_del_piloto"] == source["lecturas"]["principal"]["n"]
        reads[code] = roll
        full_name = source["nombre"]
        if code.startswith("w"):
            _,d,base,t = full_name.split()
            short[code] = f"Willow {d}, {base}, {t}"
            label = f"Willow {d[2:]} / {base} / {t[2:]}"
        else:
            _,bb,base,t = full_name.split()
            short[code] = f"Kunlun {bb}, {base}, {t}"
            label = f"{bb} / {base} / {t[2:]}"
        suffix = "*" if code in selected else ("†" if not source["es_censo_principal"] else "")
        axis_labels.append(label+suffix)
        meta[code] = {"source_reading":name,"n":roll["n"]}

    fig = paper(10.15)
    heading(fig,.984,"a","Paired change in logical risk")
    fig.text(.582,.984,"(b)  Risk by local score",va="top",weight="bold",fontsize=10.6)
    legend(fig,[key(BLUE,"All shots","o"),key(RED,"Accepted","s")],.102,.952,2)
    legend(fig,[key(BLUE,PF+" = 0","o"),key(ORANGE,PF+" > 0","D")],.564,.952,2,columnspacing=.7)
    left = fig.add_axes([.225,.704,.303,.216])
    right = fig.add_axes([.608,.704,.345,.216])
    left.axvline(0,color=GRAY,ls=":",lw=.9)
    right.set_xscale("symlog",linthresh=threshold*100)
    right.axvline(100*threshold,color=RED,ls=":",lw=1)
    ratios = []
    for pos,c in enumerate(cells):
        y = len(cells)-pos
        roll = reads[c]
        delta = roll["1_dependencia_temporal"]
        for group,off,col,mark in (("todos",.15,BLUE,"o"),("aceptados",-.15,RED,"s")):
            d = delta[group]
            assert math.isclose(d["delta_R"],(d["b"]-d["c"])/d["n"],abs_tol=1e-15)
            paired_point(left,d["delta_R"],d[block]["IC95"],y+off,col,mark)
        strata = roll["2_punto_ciego"]["con_pfail_definido"]["islas"]
        for tag,off,col,mark in (("pfail_cero",.15,BLUE,"o"),("pfail_positivo",-.15,ORANGE,"D")):
            row = strata[tag]
            risk = ensure_rate(row)
            if risk is not None:
                if row["k"]==0:
                    assert row[block]["IC95"]==[0,0] and row["IC95_CP"][0]==0<row["IC95_CP"][1]
                paired_point(right,risk,row[block]["IC95"],y+off,col,mark)
                if tag=="pfail_cero":
                    ratios.append(risk/threshold)
        meta[c]["delta_all_accepted"] = [delta[g]["delta_R"] for g in ("todos","aceptados")]
        meta[c]["blind_k_n"] = [strata["pfail_cero"][v] for v in ("k","n")]
    for ax in (left,right):
        ax.set_ylim(.45,len(cells)+.55); ax.set_yticks(range(len(cells),0,-1))
        last_w = max(i for i,c in enumerate(cells) if c.startswith("w"))
        ax.axhline(len(cells)-last_w-.5,color=GRID,lw=.9); grid(ax,"x")
    left.set_yticklabels(axis_labels,fontsize=7.1)
    left.set_xticks([-4,-2,0,1]); left.set_xlabel(r"$R_{\rm islands}-R_{\rm comparator}$ (pp)")
    right.set_yticklabels([]); right.tick_params(axis="y",length=0)
    right.set_xlim(-threshold*100*.16,95)
    right.set_xticks([0,threshold*100,1,10,50],["0",f"{threshold*100:g}","1","10","50"])
    right.set_xlabel("Islands logical risk (%)")
    excess = [r for r in ratios if r>1]
    w7_positive = [reads[c]["2_punto_ciego"]["con_pfail_definido"]["islas"]["pfail_positivo"]
                   for c in cells if c.startswith("w7")]
    assert all(r["k"]==0 and 0<r["n"]<=15 for r in w7_positive)
    max_n = max(r["n"] for r in w7_positive)
    note(fig,.045,.665,"Code / basis / rounds. *Pilot rows excluded. †Sampled probe. All shots include fallback. Accepted shots share a mask.",fontsize=7.35)
    note(fig,.045,.648,f"Whiskers give 95% temporal block bootstrap intervals ({cutoff:,} shots per block). Both score strata use all defined posteriors.",fontsize=7.25)
    note(fig,.045,.631,f"In {len(excess)} of {len(cells)} cells, zero-score risk is about {min(excess):.1f}–{max(excess):.0f}× the {threshold:.1%} local cutoff (dotted).",fontsize=7.35)
    note(fig,.045,.614,f"Zero failures give a degenerate [0, 0] bootstrap interval. Willow $d=7$ has $n\\leq {max_n}$ at {PF} > 0. See Clopper–Pearson tables.",fontsize=7.25)

    heading(fig,.594,"c","Accepted risk by exact maximum island size")
    legend(fig,[key(BLUE,"Islands","o"),key(RED,"Published comparator","s")],.045,.565,2)
    note(fig,.522,.559,"Whiskers give 95% Clopper–Pearson intervals.",fontsize=7.35)
    trio = ["w3Z10","w5Z10","k4Z1"]
    for j,c in enumerate(trio):
        ax = fig.add_axes([.103+j*.312,.424,.247,.089])
        rows = reads[c]["3_tamano_exacto"]["por_entero"]
        assert [r["tamano"] for r in rows]==list(range(len(rows)))
        n_accepted = reads[c]["1_dependencia_temporal"]["aceptados"]["n"]
        assert sum(r["islas"]["n"] for r in rows)==n_accepted
        used = [r for r in rows if r["islas"]["n"]]
        for decoder,col,mark,off in (("islas",BLUE,"o",-.10),("comparador",RED,"s",.10)):
            for row in used:
                rr = row[decoder]; val = ensure_rate(rr); lo,hi = rr["IC95_CP"]
                assert lo<=val<=hi and rr["n"]==row["islas"]["n"]
                x = row["tamano"]+off
                lw,alpha = (.65,.40) if rr["n"]<10 else (.8,.90)
                ax.vlines(x,100*lo,100*hi,color=col,lw=lw,alpha=alpha)
                ax.plot(x,100*val,mark,color=col,ms=2.7)
        ax.set_title(short[c],fontsize=7.5,pad=4)
        ax.set_yscale("symlog",linthresh=1)
        ax.set_ylim(-.19,125); ax.set_yticks([0,1,10,100])
        ax.yaxis.set_major_formatter(FuncFormatter(percent_ticks))
        ax.set_xlim(-.55,max(r["tamano"] for r in used)+.6)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5,integer=True)); grid(ax)
        if not j: ax.set_ylabel("Risk (%)")
        else: ax.tick_params(axis="y",labelleft=False)
    note(fig,.5,.389,SIZE+" (detectors). Blank integers have no accepted shots. Faint bars indicate n < 10 shots.",ha="center")
    heading(fig,.355,"d","Retention and logical risk on paired hardware shots")
    styles = {"dentro_de_aceptados":"-","sin_corte_pfail_con_MLC":"--","solo_tamano_incluye_fallback":":"}
    limits = [r["nu_max"] for r in reads[trio[0]]["4_curvas"]["A_nulidad"]]
    nu_key = key(GRAY,f"A · ν ≤ {limits[0]}, {limits[1]}, …, {limits[-1]}","o","none")
    nu_key.set_markerfacecolor("none")
    legend(fig,[nu_key,key(GRAY,"B · size (accepted)",ls="-"),
                key(GRAY,"B · size, MLC",ls="--"),key(GRAY,"B · size, all",ls=":"),
                key(GRAY,"Unfiltered","x","none")],.041,.325,5,fontsize=7.0,columnspacing=.85,handlelength=1.35)
    for j,c in enumerate([*trio,"k6Z1"]):
        ax = fig.add_axes([.109+(j%2)*.482,.197-(j//2)*.134,.342,.081])
        curves = reads[c]["4_curvas"]; all_shots = curves["sin_postseleccion"]
        assert all_shots["retencion"]["k"] == reads[c]["n"]
        family_a = curves["A_nulidad"]
        assert [r["nu_max"] for r in family_a]==list(range(0,validation["politica"]["cap_nulidad"]+1,2))
        counts = {}
        for decoder,col,mark in (("islas",BLUE,"o"),("comparador",RED,"s")):
            assert family_a[-1][decoder] == reads[c]["1_dependencia_temporal"]["aceptados"][decoder]
            assert all_shots[decoder] == reads[c]["1_dependencia_temporal"]["todos"][decoder]
            assert all(r["retencion"]["k"]==r[decoder]["n"] for r in family_a)
            for family,ls in styles.items():
                rows = curves["B_tamano"][family]
                assert [r["s"] for r in rows]==list(range(len(rows)))
                points = []
                for row in rows:
                    retained = row["retencion"]; x = ensure_rate(retained)
                    assert retained["k"]==row[decoder]["n"] and retained["n"]==reads[c]["n"]
                    val = ensure_rate(row[decoder])
                    if val is not None:
                        points.append((100*x,100*val))
                assert all(a[0]<=b[0] for a,b in zip(points,points[1:]))
                counts[family] = len(points)
                if points: ax.plot(*zip(*points),lw=1.25,ls=ls,color=col)
            assert curves["B_tamano"]["solo_tamano_incluye_fallback"][-1][decoder]==all_shots[decoder]
            a_points = [(100*ensure_rate(r["retencion"]),100*ensure_rate(r[decoder]))
                        for r in family_a if r[decoder]["n"]]
            if a_points:
                ax.plot(*zip(*a_points),linestyle="none",marker="o",ms=3.6,
                        markerfacecolor="none",markeredgewidth=.8,color=col)
            ax.plot(100,100*ensure_rate(all_shots[decoder]),"x",color=col,ms=5,mew=1.2)
        ax.set_title(short[c],fontsize=7.8,pad=4)
        ax.set_xlim(-2,103); ax.set_xticks([0,25,50,75,100]); grid(ax)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=3))
        if j//2: ax.set_xlabel("Retention (%)")
        if not j%2: ax.set_ylabel("Risk (%)")
        meta[c]["defined_size_curve_points_per_decoder"]=counts
    note(fig,.045,.015,"Willow uses correlated matching with the RL prior. Kunlun uses BP+OSD-CS7 after leakage removal. Colors as in (c).",
         fontsize=7.25)
    return fig, {"readings":meta,"block_shots":cutoff,"local_threshold":threshold,
                 "zero_score_exceedance_factors":[min(excess),max(excess)],"cells_above_threshold":len(excess)}


def fig5(db):
    validation = db.read(VALID)
    threshold = validation["politica"]["umbral_pfail"]
    cap = validation["politica"]["cap_nulidad"]
    bridge = db.read("b2_factores_r")
    assert bridge["cubre_todo"]
    margins,bridge_bounds = {},{}
    total,in_band = 0,0
    for code in ("d5","d7"):
        report = db.read("b2_exp_cert_"+code+"_resumen")
        assert report["regresion_exacta_superada"] and report["instancia"]==code
        by_w = report["margen_umbral"]["por_peso"]
        g = report["margen_umbral"]["global"]
        for field in ("evaluaciones","en_banda"):
            assert g[field] == sum(v[field] for v in by_w.values())
        total+=g["evaluaciones"]; in_band+=g["en_banda"]
        margins[code] = {}
        for group in ("acepta","rechaza"):
            entry = g[group]
            sealed = entry["margen_rel"]
            assert sealed==min(v[group]["margen_rel"] for v in by_w.values() if v[group])
            lo,hi = entry["intervalo"]
            independent = (threshold-hi)/threshold if group=="acepta" else (lo-threshold)/threshold
            assert independent>0 and math.isclose(sealed,independent,rel_tol=1e-8)
            margins[code][group] = sealed
        bridge_bounds[code] = {}
        for rate,row in bridge["instancias"][code]["tasas"].items():
            upper = list(map(Fraction,row["R_max_certificado"]))
            assert 1 <= upper[0] <= upper[1] <= Fraction(row["R_max_usado"]) and row["cubre"]
            bridge_bounds[code][rate] = float(upper[1]-1)
    assert in_band==0 and set(bridge_bounds["d5"])==set(bridge_bounds["d7"])
    fig = paper(5.95)
    heading(fig,.980,"a","Numerical margins and the circuit-law bridge")
    note(fig,.045,.935,f"{total/1e6:.1f} million certified threshold evaluations across both distances. "
         f"Intervals straddling the local cutoff = {in_band:,}.")
    ax = fig.add_axes([.136,.650,.286,.155])
    distances = list(margins)
    for group,col,marker,dx in (("acepta",BLUE,"o",-.085),("rechaza",RED,"s",.085)):
        vals = [margins[d][group] for d in distances]
        ax.scatter(np.arange(len(vals))+dx,vals,s=26,marker=marker,color=col,zorder=3)
        for i,val in enumerate(vals):
            label = f"{val:.2e}".replace("e-0","e−")
            ax.annotate(label,(i+dx,val),xytext=(0,-12 if dx<0 else 5),textcoords="offset points",
                        ha="center",fontsize=7.05,color=INK)
    ax.set_yscale("log"); ax.set_xlim(-.48,1.48)
    ax.set_ylim(min(x for v in margins.values() for x in v.values())*.30,
                max(x for v in margins.values() for x in v.values())*1.8)
    ax.set_xticks([0,1],[f"$d={d[1:]}$" for d in distances])
    ax.set_yticks([3e-7,1e-6,3e-6],[r"$3\times10^{-7}$",r"$10^{-6}$",r"$3\times10^{-6}$"])
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_ylabel("Minimum relative margin"); grid(ax)
    ax.set_title("Decision margin",weight="bold",fontsize=8.7,pad=7)
    legend(fig,[key(BLUE,"Accepted","o","none"),key(RED,"Rejected","s","none")],.097,.877,2,
           columnspacing=.85)
    ax = fig.add_axes([.624,.650,.308,.155])
    for d,col,mark in (("d5",BLUE,"o"),("d7",RED,"s")):
        b = bridge_bounds[d]; rates = sorted(b,key=float)
        ax.plot(list(map(float,rates)),[b[p] for p in rates],marker=mark,color=col,lw=1.1,ms=3.8)
    ax.set(xscale="log",yscale="log",xlabel="Physical error rate $p$",ylabel=r"$R_{\max}-1$")
    ax.set_title("DEM to ideal circuit",weight="bold",fontsize=8.7,pad=7); grid(ax)
    legend(fig,[key(BLUE,r"$d=5$","o"),key(RED,r"$d=7$","s")],.617,.877,2)
    note(fig,.045,.537,f"Relative margins use the nearest certified endpoint on each side of the {threshold:.1%} cutoff.")
    heading(fig,.465,"b","Coverage under frozen postselection on Willow")
    codes = ["w3Z10","w5Z10","w7Z10"]
    parts = []
    for code in codes:
        cell = validation["instancias"][code]
        a = cell["principal"]
        assert cell["filas_procesadas"]==a["n"]
        rej = a["rechazos"]
        counts = [a["aceptacion"]["k"],rej["nulidad_mayor_12"],rej["solo_pfail_mayor_1e_3"]]
        assert sum(counts)==a["n"] and counts[0]==a["aceptados"]["n"] and rej["otro_fallback"]==0
        assert sum(counts[1:])==rej["total"]
        parts.append(counts)
    basis_rounds = {re.fullmatch(r"w\d+([XZ])(\d+)",code).groups() for code in codes}
    assert len(basis_rounds)==1
    basis,rounds = basis_rounds.pop()
    note(fig,.045,.423,f"{basis} basis, $T={rounds}$. Full published files at the two smaller distances and the sealed distance-seven probe.")
    legend(fig,[Patch(facecolor=GREEN,label="Accepted"),Patch(facecolor=BLUE,label=fr"Nullity $>{cap}$"),
                Patch(facecolor=ORANGE,label="Score only "+rf"$>{threshold:g}$")],.045,.379,3)
    ax = fig.add_axes([.170,.142,.516,.155])
    ia = fig.add_axes([.719,.142,.244,.155],frameon=False,sharey=ax)
    ys = np.arange(len(codes))[::-1]
    percentages = np.array(parts,dtype=float)
    percentages *= 100/percentages.sum(axis=1)[:,None]
    base = np.zeros(len(codes))
    for i,col in enumerate([GREEN,BLUE,ORANGE]):
        ax.barh(ys,percentages[:,i],left=base,height=.52,color=col)
        base+=percentages[:,i]
    ax.set(yticks=ys,yticklabels=[f"$d={c[1]}$" for c in codes],xlim=(0,100),ylim=(-.48,2.48),
           xlabel="Share of acquired shots (%)")
    ax.set_xticks([0,25,50,75,100]); grid(ax,"x")
    ia.set_xlim(0,1); ia.axis("off")
    for x,title in ((.18,"Accepted"),(.78,"Score only")):
        ia.text(x,1.03,title,ha="center",va="bottom",transform=ia.transAxes,weight="bold",fontsize=7.5)
    for i,y in enumerate(ys):
        for x,idx in ((.18,0),(.78,2)):
            ia.text(x,y,f"{percentages[i,idx]:.2f}%",ha="center",va="center",fontsize=7.8)
    ns = [f"{sum(row):,}" for row in parts]
    note(fig,.045,.047,f"The samples contain {ns[0]}, {ns[1]} and {ns[2]} shots. Nullity accounts for {percentages[-1,1]:.2f}% of the final probe.")
    return fig, {"evaluations":total,"threshold_straddling":in_band,"minimum_relative_margins":margins,
                 "R_max_minus_one_certified_upper":bridge_bounds,
                 "full_or_probe_counts":dict(zip(codes,parts)),"count_order":["accepted","nullity","score_only"]}


def validate_canvas(fig):
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    bounds = fig.bbox
    artists = [*fig.axes,*fig.texts,*fig.legends]
    for a in artists:
        box = a.get_tightbbox(renderer)
        if box is None:
            continue
        assert (box.x0>=bounds.x0-.4 and box.x1<=bounds.x1+.4
                and box.y0>=bounds.y0-.4 and box.y1<=bounds.y1+.4), f"Off-canvas: {a}, {box}"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    args = parser.parse_args(argv)
    if not __debug__:
        raise RuntimeError("Scientific checks require assertions: omit -O.")
    warnings.simplefilter("error",UserWarning)
    sources = Sources()
    out = args.output.resolve(); out.mkdir(parents=True,exist_ok=True)
    manifest = {
        "generator":"src/stage6_paper/generar_figuras.py",
        "generator_sha256":digest(Path(__file__).read_bytes()),
        "source_root":"data", "paths_relative_to":"manifest directory",
        "authentication":{"anchor_results_sha256":ANCHORS,
                          "public_manifest_sha256":MANIFEST_SHA256},
        "width_inches":WIDTH,"png_dpi":300,"matplotlib":matplotlib.__version__,"numpy":np.__version__,
        "figures":[],
    }
    # Publish after every scientific assertion and both renders for all figures succeed.
    with tempfile.TemporaryDirectory(prefix=".g5-render-",dir=out) as tmp:
        stage = Path(tmp)
        for stem,build in zip(STEMS,[fig1,fig2,fig3,fig4,fig5],strict=True):
            sources.used.clear()
            fig,data = build(sources)
            try:
                validate_canvas(fig)
                fig.savefig(stage/(stem+".pdf"),format="pdf",metadata={
                    "Creator":"G5 manuscript figures","CreationDate":None,"ModDate":None})
                fig.savefig(stage/(stem+".png"),format="png",dpi=300,metadata={"Software":"G5 manuscript figures"})
            finally:
                plt.close(fig)
            files = {}
            for ext in ("pdf","png"):
                fn = stage/(stem+"."+ext)
                files[ext]={"path":fn.name,"sha256":digest(fn.read_bytes()),"bytes":fn.stat().st_size}
            manifest["figures"].append({"name":stem,"files":files,"plotted_data":data,
                    "inputs":{f"results/{k}.json":sources.hashes[k] for k in sorted(sources.used)}})
            print(stem,files["pdf"]["sha256"],files["png"]["sha256"],flush=True)
        mp = stage/"figuras_manifiesto.json"
        mp.write_bytes((json.dumps(manifest,ensure_ascii=False,indent=2,allow_nan=False)+"\n").encode("utf8"))
        for item in manifest["figures"]:
            for entry in item["files"].values():
                name = entry["path"]
                os.replace(stage/name,out/name)
        os.replace(mp,out/mp.name)


if __name__=="__main__":
    main()
