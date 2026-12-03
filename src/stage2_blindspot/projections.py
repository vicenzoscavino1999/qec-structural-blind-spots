"""Positive integer DP for the projected exterior and wrong-parity masses."""
from collections import deque
from fractions import Fraction

import numpy as np
from ..core.finite_model import bitmask, dataset, rational, surface
from ..core.island_decoder import IslandDecoder


def exterior_distance(model, support):
    """Shortest boundary walk with odd logical parity and unit cost on exterior edges."""
    boundary=model.num_detectors
    neighbours=[[] for _ in range(boundary+1)]
    for e,(ends,mark) in enumerate(zip(model.mech_dets,model.mech_obs,strict=True)):
        u,v=(*ends,boundary) if len(ends)==1 else ends
        cost=int(e not in support)
        neighbours[u].append((v,int(mark),cost))
        neighbours[v].append((u,int(mark),cost))
    distance={(boundary,0):0}
    queue=deque(distance)
    while queue:
        u,b=queue.popleft()
        for v,mark,cost in neighbours[u]:
            nxt=(v,b^mark)
            proposal=distance[u,b]+cost
            if proposal<distance.get(nxt,float("inf")):
                distance[nxt]=proposal
                (queue.append if cost else queue.appendleft)(nxt)
    return distance[boundary,1]


def positive_masses(model, rates, s, checks, support, cap, predicted):
    logical=1<<len(checks)
    target=bitmask(i for i,v in enumerate(checks) if (s>>v)&1)
    free=[1]+[0]*cap
    visible=[]
    den=1
    for e,(ends,mark,rate) in enumerate(zip(model.mech_dets,model.mech_obs,rates,strict=True)):
        col=bitmask(i for i,v in enumerate(checks) if v in ends) | logical*int(mark)
        outside=int(e not in support)
        a,d=rate.as_integer_ratio()
        b=d-a
        den*=d
        if col:
            visible.append((col,outside,a,b))
        else:
            new=[b*w for w in free]
            for k,mass in enumerate(free):
                new[min(cap,k+outside)]+=a*mass
            free=new
    states=[{0:1}]+[{} for _ in range(cap)]
    for col,outside,a,b in sorted(visible):
        nxt=[{} for _ in states]
        for k,row in enumerate(states):
            omit,take=nxt[k],nxt[min(cap,k+outside)]
            for mask,w in row.items():
                omit[mask]=omit.get(mask,0)+b*w
                take[mask^col]=take.get(mask^col,0)+a*w
        states=nxt
    assert sum(sum(row.values()) for row in states)*sum(free)==den
    answer={}
    for width in (4,8,12):
        keep=(1<<width)-1
        exterior=wrong=0
        for k,row in enumerate(states):
            bybit=[0,0]
            for mask,w in row.items():
                if not ((mask^target)&keep):
                    bybit[int(bool(mask&logical))]+=w
            exterior+=sum(bybit)*sum(free[max(0,1-k):])
            wrong+=bybit[1-predicted]*sum(free[max(0,cap-k):])
        answer[str(width)]=(Fraction(exterior,den),Fraction(wrong,den))
    return answer


def verify():
    model,_,_=surface(.002)
    physical,_,rates=surface(.0005)
    assert model.mech_dets==physical.mech_dets and np.array_equal(model.mech_obs,physical.mech_obs)
    decoder=IslandDecoder(model,inner="mlc")
    data=dataset("projections")
    assert set(data)=={"14","16778323"}
    checked=0
    for key,case in data.items():
        s=int(key)
        bits=np.array([(s>>i)&1 for i in range(model.num_detectors)],np.uint8)
        shot=decoder.decode_shot(bits)
        support={e for island in shot.islands for e in island.mechs}
        pred=int(shot.obs_pred[0])
        assert shot.structural_zero and pred==case["predicted"] and sorted(support)==case["local_support"]
        cap=exterior_distance(model,support)
        assert cap==case["L_ext"]
        checks=case["controls"]
        assert len(set(checks))==len(checks)==12
        masses=positive_masses(model,rates,s,checks,support,cap,pred)
        for width,values in masses.items():
            assert values==tuple(map(rational,case["masses"][width])),(s,width)
            checked+=len(values)
    assert checked==12
    return checked
