"""Offline KOSTO 3.54.0 diagnostic. Never trades or authorizes a strategy.
Uses original verification/rc20_recompute.py in a TRUSTED checkout.
One row per date/stock for entry-to-exit gross returns and one per date
for same-window continuous account returns. These two estimands differ.
"""
import argparse, io, json, sys, zipfile, hashlib
from pathlib import Path
import numpy as np
import pandas as pd

def require(cond,msg):
    if not cond:
        raise ValueError(msg)

def evidence(path,filename):
    if path.is_dir():
        return (path/filename).read_bytes()
    with zipfile.ZipFile(path) as z:
        require(z.namelist().count(filename)==1,filename)
        return z.read(filename)

def one(d,j,e,x):
    if not d["buy"][e,j]:
        return "NO_BUY_CASH",None,0.
    t=x
    while t<len(d["days"]) and not d["sell"][t,j]:
        t+=1
    if t==len(d["days"]):
        return "PENDING_EXIT",None,None
    r=np.r_[d["OC"][e,j],d["R"][e+1:t,j],d["GAP"][t,j]]
    if not np.isfinite(r).all() or (r < -1).any():
        return "INVALID",None,None
    return ("DELAYED" if t>x else "ELIGIBLE"),str(d["days"][t]),float(np.prod(1+r)-1)

def run(args):
    sys.path.insert(0,str((args.project/'verification').resolve()))
    import rc20_recompute as pack
    d,m=pack.load(args.pack)
    fp=json.loads(evidence(args.evidence,"fingerprint.json"))
    require(isinstance(m.get("synthetic"),bool) and fp.get('synthetic') is m['synthetic'],"source mismatch")
    require(m['synthetic']==args.demo,'Use --demo ONLY for synthetic pack')
    kind="SYNTHETIC_TEST" if m["synthetic"] else "RETROSPECTIVE_UNVERIFIED"
    days=pd.DatetimeIndex(pd.to_datetime(d["days"]))
    pos=d["pos"]
    require(days.is_unique and days.is_monotonic_increasing and np.all(np.diff(pos)>0) and pos[-1]<len(days),"calendar")
    require(m["cost"]==fp["cost"] and m["capital"]==fp["capital"],"spec mismatch")
    require(pd.Timestamp(fp["asof"]) in (days[-1],days[pos[-1]]),"last date mismatch")
    require(m["K"]==8 and m["step"]==5,"Requires v3.54.0 eight-seat five-session spec")
    picks=[]; cohorts=[]; summary=[]
    rng=np.random.default_rng(args.seed)
    for h in ("short","mid","long"):
        H=m["H"][h]
        tab=pd.read_csv(io.BytesIO(evidence(args.evidence,f"nav_{h}.csv")),encoding="utf-8-sig")
        start=m["start"]; e0=pos[start]+1
        require(pd.DatetimeIndex(pd.to_datetime(tab["日期"])).equals(days[e0:]),"calendar mismatch")
        cols={"C0K0X0N0":"CORE","C1K1X0N0":"RC20.C1K1X0N0"}
        nav={k:np.r_[1.,tab[k].to_numpy(float)] for k in ['0050','B0R',*cols.values()]}
        require(all(np.isfinite(a).all() and (a>0).all() for a in nav.values()),"bad NAV")
        for key,col in cols.items():
            plan=pack.choose(d,m,h,m["designs"][h][key])
            mine=pack.account(d,m,h,plan)
            err=float(np.max(abs(mine-nav[col][1:])))
            require(err<1e-5,f"not reproducible {h} {key} {err}")
            dates=[]
            for i in range(start,len(pos)):
                t=int(pos[i]); e=t+1; x=e+H
                if x>=len(days):
                    continue
                stamp=str(days[t].date())
                js,w,etf=plan[i] if plan[i] is not None else ([],[],0.)
                for rank,(j,weight) in enumerate(zip(js,w),1):
                    status,sold,gross=one(d,j,e,x)
                    picks.append(dict(source=kind,h=h,id=col,asof=stamp,rank=rank,ticker=str(d['tickers'][j]),
                       target_w=float(weight),entry=str(days[e].date()),scheduled_exit=str(days[x].date()),
                       feasible_exit=sold,status=status,gross_open_to_open=gross))
                # e0 day starts at NAV idx 1. [e,x) on the existing funded portfolio, close marks.
                r={k:float(a[x-e0]/a[e-e0]-1) for k,a in nav.items()}
                row=dict(source=kind,h=h,id=col,asof=stamp,entry=str(days[e].date()),
                   mark_close=str(days[x-1].date()),n_target=len(js),target_etf=float(etf),
                   path_net=r[col],vs0050=r[col]-r["0050"],vsB0R=r[col]-r["B0R"],vsCORE=r[col]-r["CORE"])
                dates.append(row); cohorts.append(row)
            f=pd.DataFrame(dates)
            require(len(f)>=4,"too few dates")
            # Same draws for both paths: group by signal year, sample calendar first.
            if key=='C0K0X0N0':
                groups=[g.index.to_numpy() for _,g in f.groupby(f["asof"].str[:4])]
                draws=np.array([np.concatenate([rng.choice(a,max(1,len(a)//2),replace=False) for a in groups]) for _ in range(args.draws)])
                aligned=f["asof"].tolist()
            require(f["asof"].tolist()==aligned,"different dates")
            for comp in ("vs0050","vsB0R","vsCORE"):
                a=f[comp].to_numpy()
                dist=a[draws].mean(1)
                summary.append(dict(source=kind,h=h,id=col,metric=comp,signal_dates=len(f),per_draw=draws.shape[1],
                    draws=args.draws,seed=args.seed,avg=float(a.mean()),win=float((a>0).mean()),p05=float(np.quantile(dist,.05)),
                    p95=float(np.quantile(dist,.95)),positive_draws=float((dist>0).mean()),max_nav_error=err))
    args.out.mkdir(exist_ok=False,parents=True)
    for nm,rows in [('stock_gross',picks),('windows_net',cohorts),('sensitivity',summary)]:
        pd.DataFrame(rows).to_csv(args.out/(nm+'.csv'),index=False,encoding='utf-8-sig')
    print(kind,"entries",len(picks),"windows",len(cohorts),"max err",max(x['max_nav_error'] for x in summary))
    print("Input SHA256",hashlib.sha256(args.pack.read_bytes()).hexdigest())
    print("Diagnostic only. No PIT proof, no broker fills, no post-selection inference.")
if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__)
    for s in ['project','pack','evidence','out']:
        a.add_argument('--'+s,required=True,type=Path)
    a.add_argument('--demo',action='store_true')
    a.add_argument('--seed',type=int,default=354021)
    a.add_argument('--draws',type=int,default=5000)
    run(a.parse_args())
