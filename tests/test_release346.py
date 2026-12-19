"""Undefined observations must not become spurious model evidence."""
import numpy as np
import pandas as pd
import pytest
from types import SimpleNamespace
from kosto.observations import moments, evidence, finite_mean
from kosto import factors, research, watch, composite


@pytest.mark.parametrize('v',[[],[None],[np.nan,np.inf,-np.inf]])
def test_no_mean_without_observation(v):
    assert np.isnan(finite_mean(v))


def test_counts_and_missing_data():
    m,sd,n=moments([[np.nan,2.,np.nan],[np.inf,4.,7.],[np.nan,6.,np.nan]])
    assert n.tolist()==[0,3,1] and np.isnan(m[0]) and m[1]==4 and m[2]==7
    assert np.isnan(sd[0]) and sd[1]==2 and np.isnan(sd[2])
    m,sd,n=moments(np.empty((0,3)))
    assert np.isnan(m).all() and np.isnan(sd).all() and n.sum()==0


def test_effective_n_excludes_nans():
    x=np.array([[1.,5],[2.,5],[3.,5],[np.nan,5],[np.nan,5],[np.nan,5]])
    mu,ir,t=evidence(x,5,5)
    assert mu[0]==2 and ir[0]==2 and t[0]==pytest.approx(2*np.sqrt(3))
    assert np.isnan(ir[1]) and np.isnan(t[1])
    assert np.isnan(evidence(x[:2],5,5)[1]).all()


def test_peer_momentum_guard():
    dates=pd.date_range("2024-01-01",periods=4)
    cols=list("ABC")
    m=pd.DataFrame([[np.nan]*3,[1,np.nan,np.nan],[1,3,np.nan],[1,2,6]],index=dates,columns=cols)
    ctx=SimpleNamespace(P=SimpleNamespace(dates=dates,tickers=cols),mom=lambda n:m,
                        get=lambda k,fn:pd.Series("Z",index=cols),adj=m.fillna(10))
    out=factors._t_ind_mom(ctx)
    assert out.iloc[:2].isna().all().all()
    assert np.isnan(out.iat[2,0]) and out.iat[2,2]==2 and out.iat[3,0]==4


def test_composite_missing_columns_do_not_displace_top_five():
    ic=np.tile(np.array([.1,-.2,.3,.4,.5,.6,np.nan,np.nan]),(4,1))
    r=SimpleNamespace(ic=lambda *args:ic,first_oos=0,holdout=4,train_rows=lambda *args:np.arange(4),
                      B=SimpleNamespace(meta={"horizons":[["mid"]]*8}))
    assert research.Research._composite_dev_ic(r,'A',10,'mid')==pytest.approx(.4)
    ic[:]=np.nan
    assert np.isnan(research.Research._composite_dev_ic(r,'A',10,'mid'))


def test_watch_never_uses_immature_returns():
    r=SimpleNamespace(ic=lambda *args:np.array([[.1,np.nan],[.2,np.nan],[.9,3.]]),
        first_oos=0,holdout=3,S=3,train_rows=lambda *args:np.array([0,1]))
    v=watch._dev_ic(r,'A',10,'mid')
    assert v[0]==pytest.approx(.15) and np.isnan(v[1])


def test_family_needs_twelve_finite_points_to_gain_weight():
    v=np.full((20,4),np.nan)
    v[:11,0]=np.arange(11)+10
    assert np.allclose(composite.fam_weights(v,np.arange(20),"C1"),.25)
    v[11,0]=13
    w=composite.fam_weights(v,np.arange(20),"C1")
    assert w[0]>.25 and w.max()<=.35+1e-9 and np.isclose(w.sum(),1)

