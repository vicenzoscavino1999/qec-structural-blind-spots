"""Exact assembly of the surface certificate from its compact, verified component inputs."""
from decimal import Decimal, ROUND_FLOOR, localcontext
from fractions import Fraction as F
from math import lcm, prod

from ..core.finite_model import dataset, rational, surface


def weight_masses(rates):
    """Elementary symmetric polynomials in the exact odds, evaluated on a common integer grid."""
    odds=[q/(1-q) for q in rates]
    den=lcm(*(q.denominator for q in odds))
    coefficients=[1]+[0]*8
    for q in odds:
        w=q.numerator*(den//q.denominator)
        for k in range(8,0,-1):
            coefficients[k]+=w*coefficients[k-1]
    base=prod(1-q for q in rates)
    return [base*F(c,den**k) for k,c in enumerate(coefficients)]


def interpolate(keep,failed,x):
    if x==0:
        return F(0)
    for a,b,fa,fb in zip(keep,keep[1:],failed,failed[1:]):
        if b<=x<=a and a>b:
            return fb+(fa-fb)*(x-b)/(a-b)
    raise ValueError("Target acceptance outside the certified segment.")


def d5_curves(data):
    den,unit=int(data["den"],16),rational(data["unit"])
    def total_counts(by_weight):
        return sum(int(n,16)*den**(5-k) for k,n in enumerate(by_weight,1))
    total=total_counts(data["all_wrong"])
    failures={"R0":[total]}
    for rule,key in (("R1","by_score"),("R2","by_size")):
        levels=[total_counts(col) for col in zip(*data[key],strict=True)]
        assert sum(levels)==total
        failures[rule]=levels if rule=="R1" else levels[::-1]
    curves={}
    for rule,levels in failures.items():
        cumulative=[total]
        for n in levels:
            cumulative.append(cumulative[-1]-n)
        keep=[int(v,16)*unit for v in data["keep"][rule]]
        failed=[v*unit for v in cumulative]
        assert len(keep)==len(failed) and keep[-1]==failed[-1]==0
        assert all(0<=fa-fb<=a-b for a,b,fa,fb in zip(keep,keep[1:],failed,failed[1:]))
        curves[rule]=(keep,failed)
    return curves


def equal_acceptance(data,correct,wrong,tail,light,heavy):
    curves=d5_curves(data["d5"])
    t5=rational(data["d5"]["tail"])
    factors={}
    risk7={}
    for law,targets in data["targets"]["ratios"].items():
        scale={k:tuple(map(rational,v)) for k,v in data["transport"].items()}
        if law=="ley_dem":
            scale=dict.fromkeys(scale,(F(1),F(1)))
        s5lo,s5hi=scale["d5"]
        s7lo,s7hi=scale["d7"]
        lo=s7lo*(correct[0]+wrong[0])
        hi=min(F(1),s7hi*(correct[1]+wrong[1]+tail))
        assert 0<lo<=hi<=1
        risk7[law]=s7hi*(wrong[1]+light+heavy)/lo
        for rule,(keep,failed) in curves.items():
            assert hi<=s5lo*keep[0]
            # The lower envelope is piecewise (a*x+b)/x. Its minimum is at an endpoint.
            points={lo,hi}
            for v in keep:
                x=s5hi*(v+t5)
                if lo<x<hi:
                    points.add(x)
            def lower(x):
                matched=max(F(0),x/s5hi-t5)
                return s5lo*interpolate(keep,failed,matched)/x
            ratio=min(map(lower,points))/risk7[law]
            assert ratio==rational(targets[rule]) and ratio>=F("2.90"),(law,rule)
            factors[law,rule]=ratio
    assert len(factors)==6 and set(risk7)=={"ley_dem","ley_circuito"}
    return risk7,factors


def run():
    data=dataset("heavy_tail")
    assert data["rate"]=="0.0005"
    mass=weight_masses(surface(.0005)[2])
    tail=1-sum(mass[:6])
    assert tail==rational(data["targets"]["T6"])
    def d7(k,label):
        row=data["d7"][str(k)]
        return tuple(F(int(x),1<<row["bits"]) for x in row[label])
    correct=[mass[0]+sum(d7(k,"aceptado_correcto")[i] for k in range(1,6)) for i in (0,1)]
    wrong=[sum(d7(k,"aceptado_fallido")[i] for k in range(1,6)) for i in (0,1)]
    bg={j:(mass[j]-d7(j,"aceptado_correcto")[0])/mass[0] for j in (1,2)}
    terms={k:sum(map(rational,data["terms"][str(k)].values())) for k in (6,7,8)}
    for v in data["terms"].values():
        assert set(v)=={"geodesic","longer_paths","open_current","interior_pair"}
    cutoffs={}
    for K in (6,7,8):
        malignant=sum(terms[w] for w in range(6,K+1))
        nonneutral=sum(terms[w]*bg[j] for w in range(6,K) for j in range(1,K-w+1))
        cutoffs[K]=malignant+nonneutral+(1-sum(mass[:K+1]))
    heavy=cutoffs[8]
    assert heavy==min(cutoffs.values())==rational(data["targets"]["heavy"]) and heavy<=F("7.220568e-8")
    assert F("25.875")<=tail/heavy<F("25.885")
    risks,factors=equal_acceptance(data,correct,wrong,tail,rational(data["light"]),heavy)
    assert max(risks.values())<=F("8.113364e-8")
    minimum=min(factors.values())
    assert min(factors,key=factors.get)==("ley_circuito","R2")
    with localcontext() as ctx:
        ctx.prec=15
        ctx.rounding=ROUND_FLOOR
        lower=Decimal(minimum.numerator)/Decimal(minimum.denominator)
    return f"U_heavy <= 7.220568e-8; T6/U_heavy rounds to 25.88; 6 exact comparisons; min certified R5/R7 >= {lower}"
