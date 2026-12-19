"""Finite-only diagnostics. Missing evidence remains undefined."""
import numpy as np


def moments(values):
    """Column means, sample standard deviations and individual finite counts."""
    x=np.asarray(values,dtype=np.float64)
    if x.ndim!=2:
        raise ValueError("expected dates by factors")
    valid=np.isfinite(x)
    n=valid.sum(axis=0)
    clean=np.where(valid,x,0.)
    mu=np.divide(clean.sum(axis=0),n,out=np.full(x.shape[1],np.nan),where=n>0)
    delta=np.subtract(clean,mu,out=np.zeros_like(x),where=valid)
    var=np.divide((delta*delta).sum(axis=0),n-1,out=np.full_like(mu,np.nan),where=n>1)
    return mu,np.sqrt(var),n


def finite_mean(values):
    x=np.asarray(values,dtype=float)
    x=x[np.isfinite(x)]
    return float(x.mean()) if x.size else np.nan


def evidence(values,step,days):
    """Horizon-aware sample size is based on that factor's observed dates."""
    mean,sd,n=moments(values)
    ir=np.divide(mean,sd,out=np.full_like(mean,np.nan),where=(n>=3)&(sd>0))
    effective=np.maximum(n*step/max(step,days),1.)
    return mean,ir,ir*np.sqrt(effective)

