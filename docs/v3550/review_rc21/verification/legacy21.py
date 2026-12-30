"""Historical diagnostics of reconstructed Oct-Dec lists only. Never new model performance."""
import numpy as np
import pandas as pd
from pathlib import Path
import sys
base=Path(sys.argv[1])/"docs/v3520/real"
l=pd.read_csv(base/"lists_1224.csv")
s=pd.read_csv(base/"seats_1224.csv",dtype={"ticker":str})
for h in ["short","mid","long"]:
    t=l[(l.h==h)&l.comparable&l.matured&l.settled].sort_values("entry_i")
    if not len(t):
        print(h,"no matured lists")
        continue
    d=s[s.h.eq(h)&s.date.isin(t.date)].copy()
    assert d.groupby("date").size().eq(8).all() and d.state.isin(["可評價","未成交","等待賣出"]).all()
    d["delta"]=np.where(d.exit.notna(),d.ret-.00671,0)-(d.bench-.00371)
    assert np.allclose(d.delta,d.excess_net_net)
    assert np.allclose((d.delta*d.weight).groupby(d.date).sum().loc[t.date],t.excess_net_net)
    a=t.excess_net_net.to_numpy()
    # maximum number of disjoint half-open intervals
    end,n=-1,0
    for e in t.sort_values("exit_i").itertuples():
        if e.entry_i>=end:
            end,n=e.exit_i,n+1
    # illustrative repeated subsampling without replacement, not a confidence interval
    rng=np.random.default_rng(354021)
    q=np.array([a[rng.choice(len(a),len(a)//2,replace=False)].mean() for _ in range(5000)])
    filled=d[d.exit.notna()]
    print(h,"n",len(a),"seats",len(d),"filled",len(filled),"max_nonoverlap",n)
    print("mean_pp,median_pp,wins,positive_net",a.mean()*100,np.median(a)*100,(a>0).sum(),(t.net_w>0).sum())
    print("net_win_vs0050_filled",int((filled.delta>0).sum()),"stock_netpos",int((filled.ret>.00671).sum()))
    print("draw",len(a)//2,"favor",np.mean(q>0),"pp p05/50/95",np.quantile(q,[.05,.5,.95])*100)
    print("mean by rank groups 1:4,5:8 (all seats incl cash)",d.groupby(d.seat>4).delta.mean().values*100)
    print("leave-one-list range",(a.sum()-a.max())/(len(a)-1)*100,(a.sum()-a.min())/(len(a)-1)*100)

