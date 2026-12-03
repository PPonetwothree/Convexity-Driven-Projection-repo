"""One uncertainty implementation, with explicit ordering and method blocks."""
import numpy as np
from scipy.stats import rankdata
from src.cdp.config import CFG
from src.cdp.randomness import rng

def bootstrap_indices():
    B=len(CFG['benchmarks']);N=len(CFG['seeds']);R=CFG['bootstrap']['repetitions']
    random=rng('',0,0,'bootstrap',1)
    indices=np.empty((R,B*N),dtype=np.int32)
    for r in range(R):
        bs=random.integers(0,B,B)
        ss=random.integers(0,N,(B,N))
        indices[r]=(bs[:,None]*N+ss).ravel()
    return indices

def interval(values):
    v=np.asarray(values);v=v[np.isfinite(v)]
    if not len(v):return (np.nan,np.nan)
    a=(1-CFG['bootstrap']['confidence'])/2
    return tuple(np.quantile(v,[a,1-a],method=CFG['bootstrap']['percentile_method']))

def clustered_mean(array,indices):
    # array is [benchmark*seed, method, metric], or analogous trailing axes.
    a=np.asarray(array);reps=np.empty((len(indices),*a.shape[1:]))
    for start in range(0,len(indices),100):
        reps[start:start+100]=np.nanmean(a[indices[start:start+100]],axis=1)
    return np.nanmean(a,axis=0),np.nanquantile(reps,[.025,.975],axis=0,method=CFG['bootstrap']['percentile_method'])

def standardize_once(cube):
    mean=np.nanmean(cube,axis=(1,2),keepdims=True)
    sd=np.nanstd(cube,axis=(1,2),keepdims=True,ddof=0)
    return np.divide(cube-mean,sd,out=np.full_like(cube,np.nan),where=sd>0),mean,sd

def pearson(x,y,axis=-1):
    valid=np.isfinite(x)&np.isfinite(y)
    x=np.where(valid,x,np.nan);y=np.where(valid,y,np.nan)
    xx=x-np.nanmean(x,axis=axis,keepdims=True);yy=y-np.nanmean(y,axis=axis,keepdims=True)
    return np.nansum(xx*yy,axis=axis)/np.sqrt(np.nansum(xx*xx,axis=axis)*np.nansum(yy*yy,axis=axis))

def correlation_bootstrap(z,indices,predictor,task):
    a=z.reshape(-1,z.shape[2],z.shape[3]);x=a[...,predictor].ravel();y=a[...,task].ravel();valid=np.isfinite(x)&np.isfinite(y)
    point_p=float(pearson(x,y));point_s=float(pearson(rankdata(x[valid]),rankdata(y[valid])))
    rp=[];rs=[]
    for start in range(0,len(indices),100):
        selected=a[indices[start:start+100]]
        xx=selected[...,predictor].reshape(len(selected),-1);yy=selected[...,task].reshape(len(selected),-1)
        rp.extend(pearson(xx,yy).tolist())
        # Every record is finite in the released E4/E5 study; omit ranks only jointly.
        if np.isfinite(xx).all() and np.isfinite(yy).all():
            rs.extend(pearson(rankdata(xx,axis=1),rankdata(yy,axis=1)).tolist())
        else:
            for u,v in zip(xx,yy):
                keep=np.isfinite(u)&np.isfinite(v);rs.append(float(pearson(rankdata(u[keep]),rankdata(v[keep]))))
    return dict(pearson=point_p,pearson_low=interval(rp)[0],pearson_high=interval(rp)[1],spearman=point_s,spearman_low=interval(rs)[0],spearman_high=interval(rs)[1],n_obs=int(valid.sum()))
