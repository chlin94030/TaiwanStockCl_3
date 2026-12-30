"""Only uses artificial inputs; run with an unmodified KOSTO 3.54.0 repo argument."""
import sys
from pathlib import Path
from types import SimpleNamespace as S
import pandas as pd
import numpy as np
sys.path.insert(0,str(Path(sys.argv[1]).resolve()))
from kosto import rc20_ledger as L, rc20_events as E, rc20_validate as V, rc20_replay as R

def cash():
    a=np.zeros((6,8))
    v=np.ones((1,8))
    d=np.zeros(6)
    w=np.linspace(1.5,.5,8)/8
    m=L.Market(a,a,a,a==0,a==0,v*50,v*26e6,v*.04,
               d,d,d,np.array([0]),pd.bdate_range("2025-01-01",periods=6),list("ABCDEFGH"))
    x=L.simulate(m,[(np.arange(8),w,0.)],5,capital=1e6,log=True)
    t=x["orders"]
    return 1e6-t[["金額","手續費","稅","價差","衝擊"]].to_numpy().sum(),x["idle"]
print("remaining cash and average cash weight",cash())
def snap(asof,seen,eps):
    return dict(ticker="TEST",yq=20241,as_of=asof,first_seen=seen,eps=eps)
rows=[snap("2024-04-21","2024-04-22T12:00+08:00",2.0),snap("2024-04-01","2024-04-24T12:00+08:00",1.0)]
print("late stale row wins",E.consensus_before(rows,"TEST",20241,"2024-05-01")["eps"])
rows.append(snap("2024-05-08","2024-04-25T12:00+08:00",9.0))
print("future as_of accepted",E.consensus_before(rows,"TEST",20241,"2024-05-01")["eps"])
# nominal exit at index 6, actually sold at index 10
arena=R.Arena.__new__(R.Arena)
arena.S=4
arena.pos=np.array([0,5,10,15])
arena.H={'short':5}
arena.capital=1e6
arena.K=8
arena.step=5
arena.cost=L.Cost()
arena.B=S(a={'FWD':np.full((3,4,1),.05),'FWD_KNOWN':np.full((3,4,1),10)})
arena.M=S(px=np.full((4,1),50.),vol=np.full((4,1),.02),adv=np.full((4,1),1e8))
print("eligibility now at t=15 for actual exit=10",arena.known(3,'short'),arena.net_label('short')[0,0])
arena.pos=np.array([0,5,10,12])
print("irregular grid t=12",arena.known(3,'short'))
# compare one-year Windows before and after interior dates missing
days=pd.bdate_range('2019-01-01','2026-12-24')
for s in ['2019-01-01','2017-01-01','2016-01-01','2015-01-01']:
    dates=pd.bdate_range(s,days[-1])
    print("year windows",s,[str(b.date()) for a,b,c,whole in V.years(dates,s,3) if whole])
print("whole flag if all 2025 absent",V.years(days[days.year!=2025],days[0],3)[0][-1])
n=500
b=np.zeros((n,5,4))
b[:,3:,:]=.0001
keys=[*V.CONTROLS,'A','B']
for turn in [[1,1,1,2,3],[1,1,1,4,3]]:
    print("tie",turn,V.screen("short",keys,b,turnover=np.array(turn),B=200)["selected"])

