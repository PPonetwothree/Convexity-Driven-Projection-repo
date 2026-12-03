"""Explicit synthetic geometries. No fitting or outcome-based selection here."""
import numpy as np
from scipy.special import ellipe, ellipeinc

def random_stream(root, dataset_id, seed, stream):
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence(
        [root, dataset_id, seed, stream])))

def sample(spec, n, seed, root=20261030, calibration=False):
    offset = 20 if calibration else 10
    rng = lambda j: random_stream(root, spec['id'], seed, offset+j)
    if spec['kind'] in ['cylinder', 'control']:
        theta = rng(1).uniform(0, 2*np.pi, n)
        z = (rng(2).uniform(-spec['half_height'], spec['half_height'], n)
             if spec['kind']=='cylinder' else rng(5).normal(0, spec['noise_sd'], n))
        X = np.column_stack([spec['a']*np.cos(theta), spec['b']*np.sin(theta), z])
        return X, theta, np.zeros(n, dtype=np.int32)
    if spec['kind']=='branches':
        m = round(n*spec['loop_fraction'])
        theta = np.full(n, np.nan); theta[:m] = rng(1).uniform(0, 2*np.pi, m)
        X = np.zeros((n, spec['dimension']))
        X[:m,0] = np.cos(theta[:m]); X[:m,1] = np.sin(theta[:m])
        X[m:,0] = 1.
        group = np.zeros(n, dtype=np.int32)
        counts = [(n-m)//spec['n_branches']]*spec['n_branches']
        counts[-1] += (n-m)-sum(counts)
        start = m
        for branch, count in enumerate(counts, 1):
            stop = start+count
            positions=rng(branch+2).uniform(0,1,count)
            if spec.get('stratified_branches',False):
                positions=(np.arange(count)+positions)/count
            X[start:stop, branch+1] = spec['branch_length']*positions
            group[start:stop] = branch
            start = stop
        return X, theta, group
    raise ValueError(spec['kind'])

def intrinsic_distances(spec, X, theta, group):
    """Exact path metric on the cylinder or on the loop-and-branch network.

    Used only as an independent diagnostic. The fitted CDP always uses its
    released Euclidean kNN graph, never these analytic distances.
    """
    if spec['kind']=='cylinder':
        a,b = spec['a'],spec['b']
        parameter = 1-(b/a)**2
        coordinate = a*(ellipeinc(theta-np.pi/2, parameter)+ellipe(parameter))
        perimeter = 4*a*ellipe(parameter)
        arc = np.abs(coordinate[:,None]-coordinate[None,:])
        arc = np.minimum(arc, perimeter-arc)
        return np.hypot(arc, X[:,2,None]-X[None,:,2])
    if spec['kind']=='branches':
        n = len(X); D = np.zeros((n,n))
        loop = np.flatnonzero(group==0); t = theta[loop]
        arc = np.abs(t[:,None]-t[None,:]); arc = np.minimum(arc,2*np.pi-arc)
        D[np.ix_(loop,loop)] = arc
        to_join = np.minimum(t,2*np.pi-t)
        branches = []
        for b in range(1,spec['n_branches']+1):
            idx = np.flatnonzero(group==b); h = X[idx,b+1]
            D[np.ix_(idx,idx)] = np.abs(h[:,None]-h[None,:])
            D[np.ix_(loop,idx)] = to_join[:,None]+h[None,:]
            D[np.ix_(idx,loop)] = D[np.ix_(loop,idx)].T
            branches.append((idx,h))
        for b,(i,hi) in enumerate(branches):
            for j,hj in branches[b+1:]:
                D[np.ix_(i,j)] = hi[:,None]+hj[None,:]
                D[np.ix_(j,i)] = D[np.ix_(i,j)].T
        return D
    return None
