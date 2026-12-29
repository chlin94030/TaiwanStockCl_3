"""RC20 / Taiwan stocks. Reproducible candidate grids and inner-window screening.
Python 3.10+, numpy. This module never submits trades and never approves a model.
"""
import argparse, csv, json, itertools
from datetime import date
from pathlib import Path
import numpy as np

KEYS = "f_rev_accel f_rev_high f_ep f_dy f_bp t_lowvol t_lowidio t_high252 f_size t_rev5".split()
BASE = dict(short=[11,12,13,13,9,9,7,7,-10,9],mid=[12,14,14,15,10,11,7,7,-10,0],
            long=[12,12,14,16,10,12,7,7,-10,0])
CAP = dict(short=(6,6,4,4),mid=(10,6,2,2),long=(6,8,0,2))
C = dict(short={"x_crowd":-.6,"c_foreign5":.4},
         mid={"c_foreign_hold":.4,"h_conc_res":.3,"x_crowd":-.3},
         long={"c_foreign_hold":.4,"h_conc_res":.6})
K = dict(short={"k_calm":.6,"k_vp":.4},mid={"k_paid":.5,"k_hands":.5},
         long={"k_paid":.5,"k_vp":.5})
ZERO="C0K0X0N0"
BLOCK=dict(short=10,mid=20,long=60)
MODES=("base","s15","s20","plus50")

def designs(h, enabled="CKXN"):
    if h not in BASE or set(enabled)-set("CKXN"):
        raise ValueError("horizon or module")
    caps=CAP[h]
    sets=[(0,1,2) if m in enabled and v else (0,) for m,v in zip("CKXN",caps)]
    packs=[C[h],K[h],{"X_postopen":1.},{"N_earnings":1.}]
    for ticks in itertools.product(*sets):
        key="".join(m+str(i) for m,i in zip("CKXN",ticks))
        add=[i*v/200 for i,v in zip(ticks,caps)]
        b=1-sum(add)
        w={k:b*v/100 for k,v in zip(KEYS,BASE[h]) if v}
        for frac,pack in zip(add,packs):
            if not frac:
                continue
            for k,v in pack.items():
                if k in w:
                    raise ValueError("duplicate factor")
                w[k]=frac*v
        if abs(sum(map(abs,w.values()))-1)>1e-10 or b<.799999:
            raise ValueError("absolute budget")
        yield key,{"core":b, "mix":dict(zip("CKXN",add)), "coeff":w}

def score(h, key, values, inactive=(), enabled="CKXN"):
    # values are as-of standardized exposures, not raw data. inactive only for
    # verified absence of a session/event. Missing feeds must never be passed.
    off=set(inactive)
    if off-{"X","N"}:
        raise ValueError("unverified absence")
    table=dict(designs(h,enabled))
    if key not in table:
        raise ValueError("unknown design")
    actual="".join(k+("0" if k in off else key[2*i+1]) for i,k in enumerate("CKXN"))
    w=table[actual]["coeff"]
    terms={k:v*float(values[k]) for k,v in w.items()}
    if any(not np.isfinite(values[k]) or abs(values[k])>.500001 for k in w):
        raise ValueError("invalid standardized input")
    return sum(terms.values()), terms, actual

def dd(r):
    wealth=np.cumprod(1+r,axis=0)
    wealth=np.vstack([np.ones((1,r.shape[1])),wealth])
    return (1-wealth/np.maximum.accumulate(wealth,axis=0)).max(axis=0)

def screen(file,h,enabled,end,seed=353020,B=5000):
    # One pre-registered inner validation window only. All net returns in decimals.
    design=dict(designs(h,enabled))
    if len(design)<2:
        raise ValueError("no nonzero challenger")
    ids=["B0R","ETF"]+list(design)
    data={}
    with Path(file).open(encoding="utf-8-sig",newline="") as f:
        for r in csv.DictReader(f):
            day=date.fromisoformat(r["date"])
            if day>date.fromisoformat(end) or date.fromisoformat(r["fit_end"])>=day:
                raise ValueError("future or unfrozen fit")
            if (r["h"]!=h or r["stage"]!="inner" or r["source"]!="PIT_REPLAY"
                or r["audit_ok"]!="1" or r["id"] not in ids):
                raise ValueError("unverified source, stage, horizon or path")
            group=data.setdefault(day,{})
            if r["id"] in group:
                raise ValueError("duplicate")
            group[r["id"]]=[float(r[k]) for k in MODES+("turnover",)]
    days=sorted(data)
    if not days or any(set(v)!=set(ids) for v in data.values()):
        raise ValueError("missing panel or dates differ across paths")
    a=np.array([[data[d][k] for k in ids] for d in days])
    if not np.isfinite(a).all() or (a[:,:,:4]<=-1).any() or (a[:,:,4]<0).any():
        raise ValueError("invalid NAV or costs")
    n=len(days); L=BLOCK[h]
    if n<12*L:
        return {"action":"TOO_SHORT","n":n,"min":12*L}
    base=a[:,:,0]
    ell=np.log1p(a[:,:,:4])
    mu=ell.mean(axis=0)*245
    if (mu[:,1:]>mu[:,0:1]+1e-8).any() or (mu[:,2]>mu[:,1]+1e-8).any():
        raise ValueError("inconsistent terminal NAV under frozen cost stress")
    loss=dd(base)
    tail=-np.sort(base,axis=0)[:int(np.ceil(.05*n))].mean(axis=0)
    # Circular moving blocks shared across every strategy and reference.
    y=ell[:,:,0]
    cum=np.vstack([np.zeros((1,len(ids))),np.cumsum(np.vstack([y,y[:L]]),axis=0)])
    starts=np.random.default_rng(seed).integers(0,n,size=(B,(n+L-1)//L))
    sim=np.zeros((B,len(ids)))
    for j,ix in enumerate(starts.T):
        size=min(L,n-j*L)
        sim+=cum[ix+size]-cum[ix]
    sim*=245/n
    # Marginal one-sided 90% research bounds. Never post-selection inference.
    lcb=np.min([np.quantile(sim-sim[:,j:j+1],.10,axis=0) for j in (0,1,2)],axis=0)
    rows=[]
    for i,k in enumerate(ids[3:],3):
        stress=float(np.min(mu[i,1:]-mu[:3,1:]))
        ok=(lcb[i]>0 and stress>0 and loss[i]<=loss[0]+1e-10
            and tail[i]<=tail[0]+1e-10 and loss[i]<=loss[1]+.10)
        rows.append(dict(id=k,inner_ok=bool(ok),lower=float(lcb[i]),stress=stress,
                    cagr=float(np.expm1(mu[i,0])),drawdown=float(loss[i]),es05=float(tail[i]),
                    turnover=float(a[:,i,4].sum()),added=float(1-design[k]["core"])))
    winners=sorted((v for v in rows if v["inner_ok"]),
                   key=lambda v:(-v["lower"],v["added"],v["turnover"],v["id"]))
    return {"action":"TEST_OUTER_ONLY" if winners else "KEEP_CONTROL",
            "selected":winners[0]["id"] if winners else ZERO,"n":n,
            "start":str(days[0]),"end":str(days[-1]),"rows":rows}

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("h",choices=list(BASE))
    p.add_argument("--modules",default="CKXN")
    p.add_argument("--input")
    p.add_argument("--end")
    args=p.parse_args()
    if args.input and not args.end:
        p.error("--end required")
    obj=screen(args.input,args.h,args.modules,args.end) if args.input else dict(designs(args.h,args.modules))
    print(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False))
