import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import shortest_path, connected_components
from sklearn.neighbors import NearestNeighbors
from src.cdp.config import CFG
from src.cdp.pairs import accumulate

def neighbors(X, knn):
    n=len(X)
    if n < 2: return np.empty((n,0),int),np.empty((n,0))
    k=min(knn,n-1)
    _,idx=NearestNeighbors(n_neighbors=k+1).fit(X).kneighbors(X)
    # Remove self by identity, including tied duplicate points.
    idx=np.array([row[row != i][:k] for i,row in enumerate(idx)])
    dist=np.linalg.norm(X[:,None,:]-X[idx],axis=2)
    return idx,dist

def build_knn_graph(X,knn=15):
    idx,dist=neighbors(X,knn); n=len(X); edges={}
    for i in range(n):
        for j,w in zip(idx[i],dist[i]):
            edges[i,int(j)]=float(w); edges[int(j),i]=float(w)
    if not edges: return csr_matrix((n,n))
    row,col=zip(*edges)
    return csr_matrix((list(edges.values()),(row,col)),shape=(n,n))

def direct_mask(G):
    A=G.copy(); A.data=np.ones_like(A.data,dtype=bool)
    return A.astype(bool)

def compute_graph_distances(G):
    return shortest_path(G,directed=False,unweighted=False,method='D')

def graph_info(G):
    ncomp,labels=connected_components(G,directed=False)
    return {'n_components':int(ncomp),'largest_component':int(np.bincount(labels).max()) if len(labels) else 0,'graph_edges':G.nnz//2}

def spectrum(S,q=2):
    eig,V=np.linalg.eigh((S+S.T)/2); eig=eig[::-1]; V=V[:,::-1]
    scale=max(abs(eig[0]),abs(eig[-1])) if len(eig) else 0.
    tol=max(CFG['spectral_absolute_tolerance'],CFG['spectral_relative_tolerance']*scale)
    gap=float(eig[q-1]-eig[q]) if len(eig)>q else float('nan')
    if scale <= CFG['spectral_absolute_tolerance']: status='zero_operator'
    elif eig[q-1] <= tol: status='rank_below_q'
    elif len(eig)>q and gap <= tol: status='unseparated'
    else: status='identified'
    return {'eigvals':eig,'eigvecs':V,'Vq':V[:,:q], 'eigengap':gap,'identification':status,'identified':status=='identified','trace':float(np.trace(S)),'operator_norm':float(scale),'spectral_tolerance':tol}

def fit_from_distances(X,rho,G=None,exact_distances=True,q=2,**kwargs):
    a=accumulate(X,rho,direct_mask(G) if G is not None else None,exact_distances,**kwargs)
    a.update(spectrum(a['S'],q)); a['Y']=X@a['Vq'] if a['identified'] else np.full((len(X),q),np.nan)
    return a

def exact_cdp(X,q=2,knn=15,tau=None,return_details=True,retain=False):
    if tau is not None and tau != CFG['tau']: raise ValueError('Set tau in protocol.json')
    G=build_knn_graph(X,knn); rho=compute_graph_distances(G)
    a=fit_from_distances(X,rho,G,q=q,retain=retain); a.update(graph_info(G));a['G']=G;a['rho_matrix']=rho
    return a if return_details else a['Y']
