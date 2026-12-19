"""Reproduce the KOSTO Lab 3.44.0 baseline audit with no market-data downloads.
Run from the extracted project root, using its dependencies and pytest.
This file measures the old behavior. It is NOT a test requiring buggy behavior to persist.
"""
from pathlib import Path
import copy,sys,json,csv
import numpy as np
import pandas as pd
from types import SimpleNamespace as NS
sys.path.insert(0,str(Path.cwd()))
from kosto import __version__, composite as cp, checkup, allocator, screens as sc, kite, snapshot
from kosto.bundle import REGISTRY,signal_positions
from kosto.research import Research
from kosto.config import load_config
from kosto.optimize import fit_weights
from kosto.panel import revenue_daily
from kosto.us import composite as uc
from tests.test_v344 import _cbundle, _bundle
from tests.test_v34 import _bundle as us_sample

def model():
    meta={'factors':list(REGISTRY),'directions':[f.direction for f in REGISTRY.values()],
          'horizons':[f.horizons for f in REGISTRY.values()],'families':[f.family for f in REGISTRY.values()]}
    b=NS(factors=meta['factors'],meta=meta)
    return b

def families(b):
    ix={h:cp.family_index(b,h) for h in cp.HZ}
    return {h:{f:len(v.get(f,[])) for f in cp.FAMILIES} for h,v in ix.items()}

def csv_export(b,path):
    rows=[]
    cfg=load_config()
    for i,(n,f) in enumerate(REGISTRY.items()):
        fam=cp.family_of(n)
        rows.append([n,f.zh,f.family,f.direction,cp.FAM_ZH.get(fam,'未歸組')]+
                    [int(i in cp.family_index(b,h).get(fam,[])) for h in cp.HZ]+
                    [int(n in cfg['research']['inactive_factors'] or n in cfg['research']['sparse_exclude']),
                     int(n in cfg['research']['overlay']),int(n in cfg['research']['growth_hypothesis']),
                     int(n in cfg['research']['score_hypotheses']['PRICE_ALPHA_8_BALANCED']),
                     int(n in cfg['research']['score_hypotheses']['PRICE_ALPHA_5_LEADERS']),
                     int(n in cfg['research']['momentum_anchor'])])
    with open(path,'w',encoding='utf-8-sig',newline='') as fp:
        w=csv.writer(fp)
        w.writerow(['因子','專案說明','原族','方向','綜合分族','綜合短','綜合中','綜合長','排除於預設稀疏選取','固定疊加','成長假說','價格平衡假說','價格領先假說','趨勢錨'])
        w.writerows(rows)

def fixed_weights(b,planted="c_foreign20"):
    cfg=load_config()
    r=Research.__new__(Research);r.B=b;r.cfg=cfg
    out={}
    for h in cp.HZ:
        v=r.model_variant(h)
        hz=v.label_h or h
        # One unrelated chip factor is the only planted sparse winner.
        ic=np.zeros((100,len(b.factors)))
        ic[:,b.factors.index(planted)]=np.linspace(.1,.3,len(ic))
        def fit(prior,cap):
            f=fit_weights(ic,np.arange(100),b.meta,hz,prior,v.lam,v.mode,26,cap,5,r.H(hz),exclude=r._excl(v),**r._sp(v))
            return r._overlay(f,v).weights
        w=fit(cfg['horizons'][hz]['family_prior'],.35)
        w2=fit(dict(T=0,F=0,C=0,K=1),.05)
        out[h]={'label':hz,'max_delta_changed_prior_and_max_weight':round(float(np.max(abs(w-w2))),6),
                'factor_pct_synthetic_only':{n:round(float(x)*100,4) for n,x in zip(b.factors,w) if x!=0}}
    return out

def crossover():
    # Fixture has rows of five trading days. Apply the actual maturity mask for H=60.
    b=_cbundle(N=50,seed=2)
    h=60
    cal=cp.Calendar(b)
    dev=np.arange(cal.first_oos,cal.holdout)
    cross=dev[cal.sp[dev]+h+1>cal.sp[cal.holdout]]
    b.a['FWD'][2,cal.sp+h+1>cal.sp[-1]]=np.nan
    c=copy.deepcopy(b)
    c.a['FWD'][2,cross]=-b.a['FWD'][2,cross]
    def estimate(x):
        cp._IC.clear()
        o=cp.run(x,horizons=('long',))['long']
        return dict(mode=o['mode'],T=o['T'],ic_dev={k:round(v,6) for k,v in o['ic_dev'].items()})
    return dict(seed=2,stocks=50,holdout_index=int(cal.holdout),crossing_indices=cross.tolist(),
                before=estimate(b),after=estimate(c))

def holdout_availability():
    # No changes to dev labels, features or dev eligibility. Drop coverage inside holdout.
    for seed in (4,):
        b=_cbundle(N=50,seed=seed)
        cal=cp.Calendar(b)
        b.a['FWD'][1,cal.sp+21>cal.sp[-1]]=np.nan
        c=copy.deepcopy(b)
        c.a['FWD'][1,cal.holdout:]=np.nan
        def estimate(x):
            cp._IC.clear()
            z=cp.run(x,horizons=('mid',))['mid']
            return {'T':z['T'],'table':[[n['T'],round(n['n_avg'],3),round(n['dev_t'],4) if np.isfinite(n['dev_t']) else None] for n in z['table']]}
        v,u=estimate(b),estimate(c)
        return dict(seed=seed,before=v,after=u)

def small_examples():
    out={}
    scores=np.linspace(10,59,50)[None,:]
    y=np.linspace(-.05,.05,50)[None,:]
    n=cp.threshold_series(scores,y,np.ones_like(scores,dtype=bool),80)[1][0]
    x=pd.DataFrame({'ticker':[str(i) for i in range(50)],'pass':[False]*50})
    rec={'mid':{'asof':'2026-12-16','T':80,'latest':x,'H':20,'valid':{'pass':False}}}
    l=cp.log_lists([],rec)
    rec['mid']['latest']=x.assign(ticker='new'+x.ticker)
    l2=cp.log_lists(l,rec)
    rec['mid']['latest']=x.assign(**{'pass':[True]*50})
    rec['mid']['valid']['pass']=True
    out['threshold']={'qualified':0,'in_backtest':int(n),'in_log':len(l[0]['picks']),'after_second_publication_history_len':len(l2),
         'first_overwritten':l2[0]['picks']!=l[0]['picks'],'if_50_pass_n_logged':len(cp.log_lists([],rec)[0]['picks'])}
    a=np.array([[.9,.9,.9,.9,.9,.1,.1,.1],[.9,.9,.9,.9,.9,np.nan,np.nan,np.nan]])
    out['missing_families']={'full_and_missing_scores':cp.combine(a,np.ones(8)/8).tolist(),
        'max_effective_pct_example':round(float(35/(35+25)*100),4)}
    dates=pd.bdate_range('2022-01-03',periods=500)
    old=signal_positions(dates[:-1],dates[0],5)
    new=signal_positions(dates,dates[0],5)
    out['signal_anchor']={'old':len(old),'new':len(new),'shared':len(set(old)&set(new))}
    # Same historical raw close. A later ex-price halves the back-adjusted history.
    def eligible(extra):
        c=np.r_[np.full(50,12.),6.] if extra else np.full(50,12.)
        a={k:c[:,None] for k in ('Q_O','Q_H','Q_L','Q_C','Q_RF')}
        a['Q_V']=np.full((len(c),1),500.)
        b=NS(a=a,meta={'q_days':list(dates[:len(c)])},tickers=['A'])
        return bool(sc.market_inputs(b)['pool'][49,0])
    out['later_split_can_change_old_eligibility']=[eligible(False),eligible(True)]
    # Stale ticker A has no new prints, but B reports on time.
    dt=pd.bdate_range('2024-02-01','2024-08-15')
    rev=pd.DataFrame({'A':[100.]+[np.nan]*6,'B':[100.]*7},index=list(range(202401,202408)))
    r=revenue_daily(NS(dates=dt,rev_m=rev,tickers=list(rev)),lambda z:z)
    out['stale_rev_at_2024_08_15']=None if pd.isna(r.A.iloc[-1]) else float(r.A.iloc[-1])
    out['costs_bp']={'composite':round(cp.COST_RT*10000,3)}
    cost=load_config()['costs']
    out['costs_bp']['main_full_round_trip']=round(1e4*(2*(cost['fee']*cost['fee_discount']+cost['slippage'])+cost['tax']),3)
    out['rank_capacity_example']={'ADV':25_000_000,'equal_notional':125_000,'rank_first':187_500,'rank_first_participation_pct':.75}
    return out

def us_sample_report():
    b,_=us_sample()
    stock=b['tickers'][0]
    x=uc.live(b,{stock:float(b['RAW'][stock].iloc[-1])*1.04},'mid')
    y=x.drop(index=stock)
    old=b['composite']['latest']['mid']
    return {'quoted':1,'scored':len(x),'not_quoted_with_zero_change':int((y.live_chg==0).sum()),
            'not_quoted_rank_changed':int((old.loc[y.index,'rank']!=y['rank']).sum())}

def portfolio():
    dt=pd.bdate_range('2024-01-02','2025-07-15')
    core=pd.Series(1.,dt)
    mod=pd.Series(np.linspace(1,1.08,len(dt)),dt)
    mod.iloc[-1]=.95
    _,wc=checkup.relswitch(mod,core)
    w=checkup.weights_of('K7',mod,core)
    out={'K7_core_at_same_date':{'simulated_rule':float(wc.iloc[-1]),'display_rule':w['0050']}}
    c=dict(code='0050',price=100.)
    v=allocator.plan(100000,{'0050':.5,'stocks':.3},c,None,[dict(code='A',price=100.,w=1.)])
    out['hypothetical_cash_reserve']={'intended':20000,'cash_left':v['cash'],'core_budget':v['rows'][0]['budget']}
    try:
        p=allocator.plan(100000,{'0050':1.0},dict(code='0050',price=float('nan')),None,[])
        out['missing_price']='handled' if np.isfinite(p['cash']) else 'nonfinite cash'
    except Exception as e:
        out['missing_price']=type(e).__name__
    return out

def robustness():
    # Difference between full history and 140-bar view using app logic.
    b=_bundle(D=500,N=100,seed=7)
    s=sc.latest(b,rows=140)
    f=sc.latest(b,rows=0)
    key='s_k_o2'
    a={r['ticker'] for r in s['members'][key]}
    c={r['ticker'] for r in f['members'][key]}
    dt=pd.bdate_range(end='2026-12-16',periods=75)
    prices=np.r_[np.full(len(dt)-1,100.),99.]
    d=pd.DataFrame({'close':prices,'open':prices},index=dt)
    z=kite.exit_check(d,dt[-5],100.,'o2')
    # Chain consistency is distinct from verification of the stored historical fields.
    cfg=load_config()
    cfg2=copy.deepcopy(cfg)
    cfg2['costs']['slippage']*=2
    res={'protocol':{'last_date':'2026-12-16'},'horizons':{'mid':{'latest':{'picks':[{'ticker':'A','score':70}]}}}}
    row=snapshot.make(res,{},cfg,__version__)
    chain=snapshot.append([],row)
    chain[0]['tickers']['mid'][0]='B'
    return {'weekly_140_count':len(a),'weekly_full_count':len(c),'weekly_diff':len(a^c),
            'wednesday_weekly_trigger':bool(z['rows'][0][1]),'snapshot_cost_change_same_config_hash':snapshot.config_hash(cfg)==snapshot.config_hash(cfg2),
            'old_ticker_field_edit_still_verifies':bool(snapshot.verify(chain)[0])}

def run():
    b=model()
    out={'version':__version__,'source':'controlled inputs only; no actual investment results',
         'registry_n':len(REGISTRY),'families':families(b),'weights':fixed_weights(b),
         'overlap_rs120':{h:q['factor_pct_synthetic_only'].get('t_rs120',0) for h,q in fixed_weights(b,'t_rs120').items()},
         'holdout_test':crossover(),'holdout_availability':holdout_availability(),**small_examples(),'US':us_sample_report(),
         'portfolio':portfolio(),'checks':robustness()}
    return out
if __name__=='__main__':
    if '--matrix' in sys.argv: csv_export(model(),Path.cwd()/'factor_matrix_v344.csv')
    print(json.dumps(run(),ensure_ascii=False,indent=2,allow_nan=False))
