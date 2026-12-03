"""All CDP consumers use coefficients() and candidate-pair normalization."""
import numpy as np
from src.cdp.config import CFG

def coefficients(X, rho, i, j, direct=None, exact_distances=True, reliability=None):
    diff = X[i] - X[j]; delta = np.linalg.norm(diff, axis=1)
    gd = rho[i, j] if rho.ndim == 2 else np.asarray(rho)
    valid = np.isfinite(gd) & (gd > 0) & (delta > 0) & (i != j)
    # A Euclidean-weighted path cannot be shorter than its chord.
    bad = valid & (gd < delta - 64*np.finfo(float).eps*np.maximum(1, delta))
    if bad.any():
        raise ValueError('Graph distance is materially smaller than its Euclidean chord')
    r = np.ones(len(i)); r[valid] = np.clip(delta[valid]/gd[valid], 0, 1)
    raw = np.where(valid & (delta <= CFG['tau']), 1-r, 0.)
    if reliability is not None:
        omega = np.asarray(reliability)
        if omega.shape != raw.shape or np.any(~np.isfinite(omega)) or np.any((omega < 0) | (omega > 1)):
            raise ValueError('Pair reliability must lie in [0,1]')
        raw *= omega
    excluded = (raw > 0) & (raw <= CFG['epsilon_num'])
    c = raw.copy()
    if exact_distances and direct is not None:
        edge = np.asarray(direct[i,j]).ravel().astype(bool)
        if np.any(edge & (raw > CFG['epsilon_num'])):
            raise ValueError('A direct Euclidean edge acquired a non-negligible detour')
        c[edge] = 0.
    c[c <= CFG['epsilon_num']] = 0.
    U = np.divide(diff, delta[:,None], out=np.zeros_like(diff), where=delta[:,None] > 0)
    return {'c':c, 'raw_c':raw, 'U':U, 'delta':delta, 'rho':gd, 'r':r,
            'excluded':excluded, 'valid':valid, 'duplicate':delta == 0,
            'disconnected':~np.isfinite(gd), 'admissible':c > 0}

def pair_blocks(n):
    # At n=5000 these two integer arrays use 200 MB, never an n*n*d tensor.
    i,j = np.triu_indices(n,1)
    step=CFG['pair_block_size']
    for k in range(0,len(i),step):
        yield i[k:k+step],j[k:k+step]

def accumulate(X, rho, direct=None, exact_distances=True, endpoint_scores=None,
               rho_cutoff=None, weight_cutoff=None, retain=False):
    n,d = X.shape; N=n*(n-1)//2; S=np.zeros((d,d))
    counts=dict(n_admissible=0,n_excluded_num=0,n_duplicate=0,n_disconnected=0)
    kept={k:[] for k in ['i','j','U','c','rho','r']}
    for i,j in pair_blocks(n):
        omega=None if endpoint_scores is None else np.sqrt(endpoint_scores[i]*endpoint_scores[j])
        p=coefficients(X,rho,i,j,direct,exact_distances,omega)
        c=p['c'].copy()
        if rho_cutoff is not None: c[p['rho'] > rho_cutoff] = 0
        if weight_cutoff is not None: c[c > weight_cutoff] = 0
        mask=c>0
        S += (p['U'][mask]*c[mask,None]).T @ p['U'][mask]
        counts['n_admissible'] += int(mask.sum())
        counts['n_excluded_num'] += int(p['excluded'].sum())
        counts['n_duplicate'] += int(p['duplicate'].sum())
        counts['n_disconnected'] += int(p['disconnected'].sum())
        if retain:
            for k in kept:
                val = i if k=='i' else j if k=='j' else c if k=='c' else p[k]
                kept[k].append(val[mask])
    S /= max(N,1)
    ans={'S':(S+S.T)/2, 'N_pairs':N, **counts}
    if retain:
        ans['pairs']={k:np.concatenate(v) if v else np.empty((0,d) if k=='U' else 0) for k,v in kept.items()}
    return ans

def evaluation_pairs(n, m, random):
    if n < 2: return np.array([],int),np.array([],int)
    i=random.integers(0,n,m); j=random.integers(0,n-1,m); j += j>=i
    return np.minimum(i,j),np.maximum(i,j)
