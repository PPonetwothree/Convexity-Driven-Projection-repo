import numpy as np
from scipy.sparse import csr_matrix
from src.cdp.config import CFG
from src.cdp.cdp import build_knn_graph,compute_graph_distances,direct_mask,fit_from_distances,spectrum
from src.cdp.pairs import coefficients,accumulate
from src.cdp.metrics import certificate_bounds_from_spectrum,retention_factor,rayleigh_quotient
from src.cdp.randomness import key,rng

def test_direct_edge_and_real_detour():
    X=np.array([[0.,0.],[.02,0.],[.01,.04]])
    # First graph has the direct edge; roundoff is deliberately injected.
    G=csr_matrix(np.array([[0,.02,.041231056],[.02,0,.041231056],[.041231056,.041231056,0]]))
    rho=np.array([[0,.02*(1+1e-15),.05],[.02*(1+1e-15),0,.05],[.05,.05,0]])
    p=coefficients(X,rho,np.array([0]),np.array([1]),direct_mask(G))
    assert p['c'][0]==0 and p['excluded'][0]
    G=csr_matrix(([np.linalg.norm(X[0]-X[2]),np.linalg.norm(X[1]-X[2])],([0,1],[2,2])),shape=(3,3));G=G+G.T
    rho=compute_graph_distances(G)
    p=coefficients(X,rho,np.array([0]),np.array([1]),direct_mask(G))
    assert p['c'][0]>.7

def test_duplicate_and_disconnected():
    X=np.array([[0.,0.],[0.,0.],[.1,0.],[3.,0.]])
    G=build_knn_graph(X,1);rho=compute_graph_distances(G)
    p=coefficients(X,rho,np.array([0,0]),np.array([1,3]),direct_mask(G))
    assert p['c'][0]==0 and p['duplicate'][0]
    p=coefficients(X,np.array([np.inf]),np.array([0]),np.array([3]))
    assert p['c'][0]==0 and p['disconnected'][0]
    assert np.isfinite(rho[0,1]) and rho[0,1]==0

def test_normalization_threshold_bound_and_spectral_bound():
    X=np.array([[0.,0.],[.02,0.],[0,.03]])
    i,j=np.triu_indices(3,1);delta=np.linalg.norm(X[i]-X[j],axis=1)
    raw=np.array([CFG['epsilon_num']/2,.4,.6]);g=delta/(1-raw)
    rho=np.zeros((3,3));rho[i,j]=g;rho[j,i]=g
    p=coefficients(X,rho,i,j)
    a=accumulate(X,rho)
    ideal=(p['U']*p['raw_c'][:,None]).T@p['U']/3
    assert np.linalg.norm(ideal-a['S'],2)<=CFG['epsilon_num']
    assert np.allclose(a['S'],(p['U']*p['c'][:,None]).T@p['U']/3,atol=1e-17)
    ev=np.linalg.eigvalsh(a['S']);assert ev[0]>=-1e-15 and ev[-1]<=1 and np.trace(a['S'])<=1

def test_empty_singleton_zero_and_unidentified():
    X=np.zeros((1,3));a=accumulate(X,np.zeros((1,1)))
    assert a['N_pairs']==0 and not a['S'].any()
    assert spectrum(a['S'])['identification']=='zero_operator'
    assert spectrum(np.diag([1.,0,0]))['identification']=='rank_below_q'
    assert spectrum(np.diag([1.,.5,.5]))['identification']=='unseparated'

def test_tail_identity_and_retention():
    random=np.random.default_rng(99);U=random.normal(size=(100,5));U/=np.linalg.norm(U,axis=1)[:,None];c=random.uniform(size=100)
    S=(U*c[:,None]).T@U/100; mask=c<=np.median(c)
    truncated=(U[mask]*c[mask,None]).T@U[mask]/100;tail=(U[~mask]*c[~mask,None]).T@U[~mask]/100
    assert np.allclose(S,truncated+tail,atol=1e-16)
    assert np.linalg.eigvalsh(tail)[0]>=-1e-15 and np.linalg.norm(tail,2)<=np.mean(c[~mask])
    f=spectrum(S);L,H=certificate_bounds_from_spectrum(rayleigh_quotient(U,S),f['eigvals']);phi=retention_factor(U,f['Vq'])
    assert np.all(L<=phi+1e-12) and np.all(phi<=H+1e-12)

def test_stream_separation():
    names=CFG['random']['streams'];keys=[tuple(key('annulus',42,1000,s)) for s in names]
    assert len(set(keys))==len(keys)
    assert np.array_equal(rng('annulus',42,1000,'geometry').random(4),rng('annulus',42,1000,'geometry').random(4))
    assert not np.array_equal(rng('annulus',42,1000,'geometry').random(4),rng('annulus',42,1000,'nuisance').random(4))
