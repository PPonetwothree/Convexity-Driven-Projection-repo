import numpy as np
from scipy.sparse.csgraph import dijkstra
from src.cdp.config import CFG
from src.cdp.cdp import exact_cdp,build_knn_graph,fit_from_distances,graph_info,neighbors

def variant(X,method,landmark_rng=None):
    if method=='Exact CDP': return exact_cdp(X,knn=CFG['knn'])
    if method=='Sparse-graph CDP': return exact_cdp(X,knn=CFG['sparse_knn'])
    if method=='Truncated-pair CDP':
        base=exact_cdp(X,knn=CFG['knn'],retain=True)
        cutoff=float(np.quantile(base['pairs']['rho'],CFG['truncation_quantile'])) if base['n_admissible'] else float('nan')
        ans=fit_from_distances(X,base['rho_matrix'],base['G'],rho_cutoff=cutoff)
        ans.update(graph_info(base['G']));ans['rho_cutoff']=cutoff;ans['base_n_admissible']=base['n_admissible']
        tail=base['S']-ans['S']; ans['tail_norm']=float(np.linalg.norm(tail,2));ans['tail_identity_error']=float(np.linalg.norm(base['S']-tail-ans['S'],2))
        return ans
    if method=='Landmark CDP':
        G=build_knn_graph(X,CFG['knn']); n=len(X)
        landmarks=landmark_rng.choice(n,min(CFG['landmarks'],n),replace=False)
        D=dijkstra(G,directed=False,indices=landmarks);rho=np.full((n,n),np.inf)
        for dv in D: np.minimum(rho,dv[:,None]+dv[None,:],out=rho)
        ans=fit_from_distances(X,rho,G,exact_distances=False);ans.update(graph_info(G));return ans
    raise ValueError(method)

def reliability(X,kind):
    idx,dist=neighbors(X,CFG['knn'])
    if kind=='density':
        h=dist[:,-1]; return np.minimum(1,np.median(h)/np.maximum(h,1e-12))
    sets=[set(row) for row in idx]
    return np.array([np.mean([i in sets[j] for j in row]) for i,row in enumerate(idx)])
