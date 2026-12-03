import numpy as np
from scipy.spatial.distance import pdist
from sklearn.manifold import trustworthiness
from src.cdp.config import CFG
from src.cdp.pairs import coefficients
from src.cdp.cdp import direct_mask

def _relative(g,e):
    if len(g)==0 or np.max(g)<=0 or np.max(e)<=0:return float('nan')
    return float(np.linalg.norm(e/np.max(e)-g/np.max(g))/(np.linalg.norm(g/np.max(g))+1e-12))

def evaluate(X,Y,rho,G,pairs):
    i,j=pairs; p=coefficients(X,rho,i,j,direct_mask(G)); m=p['admissible']
    Y=Y-Y.mean(0); diam=pdist(Y).max()
    if diam>1e-12:Y=Y/diam
    e=np.linalg.norm(Y[i]-Y[j],axis=1); valid=p['valid']
    return {'shortcut_rate':float(np.mean(e[m]/p['rho'][m]<=CFG['shortcut_threshold'])) if m.any() else float('nan'),
            'detour_error':_relative(p['rho'][m],e[m]),'graph_stress':_relative(p['rho'][valid],e[valid]),
            'trustworthiness':float(trustworthiness(X,Y,n_neighbors=CFG['knn'])),
            'evaluation_detours':int(m.sum()),'evaluation_excluded_num':int(p['excluded'].sum()),'evaluation_valid_pairs':int(valid.sum())}
