"""Run on the original 3.53.0 project only. Synthetic reproduction of prior behavior."""
from pathlib import Path
import sys
try:
    import requests
except ImportError:
    import pip._vendor.requests as requests
    sys.modules['requests']=requests
project=Path(sys.argv[1] if len(sys.argv)>1 else ".").resolve()
if not (project / "kosto" / "watch.py").exists():
    raise SystemExit("Usage: python probes.py /path/to/kosto-lab")
sys.path.insert(0,str(project))
from kosto import watch, gapcast as gap, seatbook, xmarket,uslink,benchwin,states,factors,kostolany,extra
from types import SimpleNamespace as S
from unittest.mock import patch
import numpy as np, pandas as pd
T=np.array([1,1,0,np.nan,1],float)[:,None]
C=S(P={'foreign':pd.DataFrame(T),'trust':pd.DataFrame(T*0),'mbal':pd.DataFrame(T)},adj=pd.DataFrame(np.ones_like(T)))
class P(dict): dates=list(range(5)); tickers=[0]
C.P=P(C.P)
print('streak',factors._c_streak(C).values.ravel(),states.streak(T).ravel())
F=['c_foreign20','c_trust20','c_inst_streak','c_short_ratio','base']
ic=np.tile(np.array([.03,.02,.01,.0,.0]),(40,1))
R=S(B=S(factors=F,meta={'families':['C']*4+['T'],'horizons':[['mid']]*5}),cfg={'research':{}},S=40,first_oos=0,holdout=32,ic=lambda *args:ic,train_rows=lambda *args:np.arange(32))
def w2():
 return watch.variant(R,'W2','mid','BLEND',500,S(label_h=None),[np.eye(5)[4]]*40,None)[0][0]
print('W2 base',w2())
ic[16:32,3]=.20
print('W2 after',w2())
dates=pd.bdate_range(end='2024-11-29',periods=450)
n=len(dates); k=61
te=dates>pd.Timestamp('2024-06-30')
sox=np.linspace(-.02,.02,n)
gaps=np.zeros((n,k))
gaps[~te]=sox[~te,None]*np.linspace(.5,1.2,k)[None,:]
gaps[te]=sox[te,None]*(np.linspace(.5,1.2,k)[None,:]-.85)+np.linspace(-.04,.04,k)[None,:]
oc=np.zeros_like(gaps);oc[te,6]=.06
b=S(days=dates)
def test():
 with patch.object(xmarket,'driver_returns',lambda B,X:pd.DataFrame({'SOX':sox})),patch.object(xmarket,'tw_arrays',lambda B:(gaps, gaps,oc)),patch.object(benchwin,'arrays',lambda B:{'gap':sox*.4,'oc':sox*.1}),patch.object(uslink,'universe_at',lambda *a:np.arange(k)),patch.object(seatbook,'tradable_arrays',lambda B:{'buy':np.ones_like(gaps,bool)}),patch.object(gap,'_test',lambda x,cost:{'x':x[te][0],'gross':None}):
  return gap.study(b,61)['rows'][2]['x']
print('O3 1',test());oc[te,0]=np.nan;print('O3 2',test())
f=pd.DataFrame({'ticker':['t','t'],'date':pd.to_datetime(['2024-06-07']*2),'holders':[3,6],'big1000':[5,12],'big400':[0,0],'retail50':[3,6]})
p=S(dates=pd.to_datetime(['2024-06-11']),tickers=['t'],holders_raw=f.iloc[:1])
print(extra.weekly(p)['v']['big1000'][0]);p.holders_raw=f; print(extra.weekly(p)['v']['big1000'][0])
