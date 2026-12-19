"""Offline counterexamples for original v3.44 only. Run from kosto-lab root with native requirements.
This script extracts only two named UI functions and pure constants. No live providers or app writes.
"""
from pathlib import Path
import sys, ast, json, re
from types import SimpleNamespace as NS
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path.cwd()))
from kosto import plan,ui,intraday,tournament as t,entry,vstatus,composite
from kosto.config import load_config
def ui_checks():
    source=Path('app.py').read_text(encoding='utf-8')
    tree=ast.parse(source)
    held=['T'+str(i) for i in range(1,9)]
    rday=pd.Timestamp('2026-12-15')
    pl=plan.trade_plan(pd.DataFrame([dict(close=100.,low=99.,high=101.,atr=2.,ma5=100.,ma20=100.,rsi=57.)]),'mid')
    its=[dict(t=n,close=100.,ch=0.,pl=pl,n=i+1,w=1/8,j=i,kept=False) for i,n in enumerate(held)]
    frame=pd.DataFrame([dict(ticker='T8',date='20261216',time='10:00:00',price=100.,src='trade',prev=100.)]).set_index('ticker')
    env=dict(pd=pd,np=np,IDY=intraday,planlib=plan,ui=ui,RDAY=rday,BID='x',latest=lambda h:{'date':'2026-12-15'},
             pick_items=lambda h,x:its,market_phase=lambda:'盤中',quotes_for=lambda x:(frame,''),ref_flags=lambda:{},
             phase_stats=lambda h:None,insight_frame=lambda _: (0,0,{}),entry_data=lambda:{})
    for node in tree.body:
        if isinstance(node,ast.Assign) and isinstance(node.targets[0],ast.Name) and node.targets[0].id in ('ACT_ZH','FIT_ORDER','ACT_COL'):
            env[node.targets[0].id]=ast.literal_eval(node.value)
        if isinstance(node,ast.FunctionDef) and node.name in ('best_now','dash_kpis'):
            exec(compile(ast.Module([node],type_ignores=[]),'app.py','exec'),env)
    b=env['best_now']('mid')
    dash=env['dash_kpis'](b,{})
    none=env['dash_kpis'](dict(b,rows=[dict(r,code='warn') for r in b['rows']]),{})
    old=intraday.best_quote(dict(price=100.,date='20261216',time='09:30:00',prev=100.,src='trade'),None,100.,0.,rday,today='2026-12-16 10:00')
    routed=[n for n in ast.walk(tree) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr=='Page']
    paths=[next(a.value.value for a in n.keywords if a.arg=='url_path') for n in routed]
    return dict(pages=len(paths),paths=paths,live_batch=b['live'],live_rows=sum(bool(r['live']) for r in b['rows']),
                rows=len(b['rows']),price_fit_eligible=sum(r['code'] in ('buy','buy_s','dip') for r in b['rows']),
                top5_live_count=sum(r['live'] for r in b['rows'][:5]),header_calls_live='盤中即時價位' in dash,
                display=[env['ACT_ZH'][r['code']] for r in b['rows'][:5]],
                all_warnings_claim_too_expensive='價位都比追價上限高' in none,
                stale=dict(minutes=old['stale_min'],live_flag=bool(old['live']),fit_label=plan.price_fit(old['px'],pl)[1]))
def home_status():
    day='2026-12-16'
    f=pd.DataFrame([{'筆數':10,'已到期':4,'已到期平均超額':-.02,'已到期勝率':.25,'持有中平均超額':.03,'平均超額':.01}],index=['mid'])
    def inspect(x):
        q=vstatus.status(day,day,x)
        return dict(lamp=q['lamp'],title=q['title'],lines=q['lines'])
    return {'no_observations':inspect(None),'mature_negative_pending_positive':inspect(f)}
def entry_timing():
    def first(low):
        a={'O':np.array([[100.],[110.]]),'L':np.array([[99.],[low]]),'C':np.array([[100.],[110.]])}
        return entry._open_buy(a,0,1,1)
    d=pd.bdate_range('2024-03-04',periods=70)
    o=np.full((len(d),1),100.)
    for j in range(61,66):o[j]=round(o[j-1,0]*1.10,1)
    o[66:]=o[65]
    r=o/np.vstack([o[0],o[:-1]])-1
    b=NS(days=d,meta={'q_days':list(d)},tickers=['X'],sig_pos=[60],a={'Q_C':o,'Q_O':o,'Q_H':o,'Q_L':o,'Q_V':o*10,'R':r})
    sim=entry.simulate(b,pd.DataFrame([dict(i=0,slot=0,picks=['X'])]),'short',5)
    return dict(open110_low110=first(110.),open110_low108=first(108.),
            delivered_flags_when_all_5_locked={r.rule:bool(r.filled) for r in sim.itertuples()})
def promotion():
    cfg=load_config()
    h='mid'
    a=t.base_params(cfg,h);b=t.challengers(a)[0]
    result={'protocol':{'last_date':'2026-12-16'},'horizons':{h:{}}}
    prev=dict(observe={h:dict(key=t.key(b),params=b,since='2026-09-24',d_excess=.04,fwd_diff=None,fwd_days=0)})
    rows=[]
    for k in range(5):
        for isnew,p in [(False,a),(True,b)]:
            rows.append(dict(h=h,params=p,key=t.key(p),phase=k,dev_excess=.15 if isnew else .10,dev_ir=.9 if isnew else .7,
                          dev_mdd=-.40 if isnew else -.15,hold_cagr=.04,fwd_days=60,
                          fwd_ret=.02 if k==0 else np.nan))
    out=t.update(prev,rows,result,cfg,cfg)
    nav=pd.Series([1.,1.1,1.1],index=pd.bdate_range('2026-12-14',periods=3))
    fwd,n=t.forward_since(nav,'2026-12-15')
    return dict(one_paired_phase=True,dev_mdd_old=-.15,dev_mdd_new=-.40,paired_forward_tie=.02,
                blocked_in_risk_table=bool(out['risk_blocked'][h]),new_champion=t.key(out['champions'][h])==t.key(b),
                events=[v.get('event') for v in out['log']],gain_entirely_on_mark_day=round(fwd,6),marked_days=n)
def calendar_cases():
    from kosto.quotes import market_phase
    from kosto.us.data import market_clock
    us=lambda ts:market_clock(pd.Timestamp(ts,tz='America/New_York'))['phase']
    tw=lambda ts:market_phase(pd.Timestamp(ts,tz='Asia/Taipei'))
    return {'tw_2027_01_01_1030':tw("2027-01-01 10:30"),'tw_2027_02_02_1030':tw("2027-02-02 10:30"),
            'us_2026_11_26_1030':us("2026-11-26 10:30"),'us_2026_11_27_1430':us("2026-11-27 14:30")}
def selection():
    s=np.arange(1,101,dtype=float)
    y=np.r_[np.linspace(-.02,.02,95),np.linspace(-.05,-.04,5)]
    ic=composite._spearman_rows(s[None],y[None],np.ones((1,100),bool))[0]
    return dict(illustration_only=True,rank_ic=round(float(ic),6),top5_mean=round(float(y[-5:].mean()),6),
                all_mean=round(float(y.mean()),6),top5_minus_all_pp=round(float(100*(y[-5:].mean()-y.mean())),6))
if __name__=='__main__':
    print(json.dumps(dict(note='Synthetic controls only. No real investment results.',
          dashboard=ui_checks(),indicator=home_status(),execution=entry_timing(),tournament=promotion(),ranking=selection(),calendar=calendar_cases()),
          allow_nan=False,ensure_ascii=False,indent=2))

