"""Run frozen demonstrations and retain all ten fresh seeds per design."""
import os
for variable in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:
    os.environ[variable]='1'
import argparse,csv,hashlib,json,platform,sys,time,traceback
from pathlib import Path
import numpy as np
import scipy,sklearn
from scipy.spatial.distance import pdist,cdist
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from datasets import sample,intrinsic_distances
from src.cdp.cdp import exact_cdp,fit_from_distances
from src.cdp.config import CFG

ROOT=Path(__file__).resolve().parent

def projector(V): return V@V.T
def covariance(X):
    centered=X-X.mean(0)
    return centered.T@centered/len(X)
def fraction(P,S): return float(np.trace(P@S)/np.trace(S))
def angle(V,W):
    cosine=np.clip(np.linalg.svd(V.T@W,compute_uv=False),0,1)
    return np.degrees(np.arccos(cosine)).tolist()

def write_csv(path, rows):
    keys=sorted(set().union(*(r.keys() for r in rows)))
    with path.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=keys);writer.writeheader();writer.writerows(rows)

def evaluate(spec,seed,cfg,out):
    Xraw,theta,group=sample(spec,cfg['n_fit'],seed,cfg['root_entropy'])
    Zraw,theta_cal,group_cal=sample(spec,cfg['n_calibration'],seed,cfg['root_entropy'],True)
    center=Xraw.mean(0); scale=float(pdist(Xraw).max())
    X=(Xraw-center)/scale; Z=(Zraw-center)/scale
    fit=exact_cdp(X,q=cfg['q'],knn=cfg['knn'])
    cal=exact_cdp(Z,q=cfg['q'],knn=cfg['knn'])
    if not fit['identified']:
        raise ValueError('CDP leading subspace is '+fit['identification'])
    C=covariance(X); Ccal=covariance(Z)
    values,V=np.linalg.eigh(C); values=values[::-1]; V=V[:,::-1][:,:2]
    W=fit['Vq']; P=projector(V); Q=projector(W)
    status='ok' if fit['n_components']==cal['n_components']==1 else 'disconnected_graph'
    row={'dataset':spec['name'],'seed':seed,'n_fit':len(X),'n_calibration':len(Z),
         'dimension':X.shape[1],'status':status,'scale':scale,
         'fit_components':fit['n_components'],'calibration_components':cal['n_components'],
         'fit_admissible_pairs':fit['n_admissible'],'calibration_admissible_pairs':cal['n_admissible'],
         'excluded_numerical_pairs':fit['n_excluded_num'],'cdp_eigengap':fit['eigengap'],
         'pca_eigengap':float(values[1]-values[2]),
         'cdp_relative_gap':float(fit['eigengap']/fit['operator_norm']),
         'pca_relative_gap':float((values[1]-values[2])/values[0]),
         'subspace_distance':float(np.linalg.norm(P-Q,2)),
         'minimum_principal_angle_deg':min(angle(V,W)),
         'maximum_principal_angle_deg':max(angle(V,W)),
         'pca_loop_plane_energy':float(np.trace(P[:2,:2])/2),
         'cdp_loop_plane_energy':float(np.trace(Q[:2,:2])/2),
         'pca_worst_loop_direction_energy':float(np.linalg.eigvalsh(P[:2,:2])[0]),
         'cdp_worst_loop_direction_energy':float(np.linalg.eigvalsh(Q[:2,:2])[0]),
         'pca_heldout_detour_energy':fraction(P,cal['S']),
         'cdp_heldout_detour_energy':fraction(Q,cal['S']),
         'pca_heldout_variance':fraction(P,Ccal),'cdp_heldout_variance':fraction(Q,Ccal),
         'pca_training_variance':fraction(P,C),'cdp_training_variance':fraction(Q,C),
         'pca_training_detour_energy':fraction(P,fit['S']),
         'cdp_training_detour_energy':fraction(Q,fit['S'])}
    oracle=intrinsic_distances(spec,Xraw,theta,group)
    Soracle=np.full_like(fit['S'],np.nan)
    if oracle is not None:
        oracle/=scale
        ofit=fit_from_distances(X,oracle,q=cfg['q'])
        Soracle=ofit['S']; O=projector(ofit['Vq'])
        row['oracle_cdp_loop_plane_energy']=float(np.trace(O[:2,:2])/2)
        row['graph_to_oracle_subspace_distance']=float(np.linalg.norm(Q-O,2))
        row['graph_to_oracle_relative_operator_error']=float(np.linalg.norm(fit['S']-Soracle,2)/np.linalg.norm(Soracle,2))
        delta=cdist(X,X); mask=np.triu((delta>0)&(delta<=cfg['tau']),1)
        err=np.abs(fit['rho_matrix'][mask]/oracle[mask]-1)
        finite=err[np.isfinite(err)]
        row['candidate_metric_error_nonfinite_count']=int((~np.isfinite(err)).sum())
        row['candidate_metric_error_median']=float(np.median(finite)) if len(finite) else None
        row['candidate_metric_error_p95']=float(np.quantile(finite,.95)) if len(finite) else None
        row['candidate_metric_error_max']=float(np.max(err)) if np.isfinite(err).all() else None
    else:
        row['oracle_cdp_loop_plane_energy']=None
    np.savez_compressed(out/'arrays'/f"{spec['name']}_seed{seed}.npz",
        X_raw=Xraw,X_fit=X,calibration_raw=Zraw,X_calibration=Z,
        theta=theta,group=group,theta_calibration=theta_cal,group_calibration=group_cal,
        center=center,scale=scale,V_pca=V,V_cdp=W,S_cdp=fit['S'],S_calibration=cal['S'],
        S_oracle=Soracle,C_pca=C,C_calibration=Ccal,eigvals_cdp=fit['eigvals'],
        eigvals_pca=values,Y_pca=(Xraw-center)@V,Y_cdp=(Xraw-center)@W,
        Y_pca_calibration=(Zraw-center)@V,Y_cdp_calibration=(Zraw-center)@W)
    if seed==cfg['representative_seed']:
        for label,A,T,G in [('fitting',Xraw,theta,group),('calibration',Zraw,theta_cal,group_cal)]:
            Yp=(A-center)@V;Yc=(A-center)@W
            columns=[f'x{k+1}' for k in range(A.shape[1])]+['theta','group','PCA1','PCA2','CDP1','CDP2']
            data=np.column_stack([A,T,G,Yp,Yc])
            np.savetxt(out/'csv'/f"{spec['name']}_{label}_seed{seed}.csv",data,delimiter=',',header=','.join(columns),comments='')
    assert np.allclose(V.T@V,np.eye(2)) and np.allclose(W.T@W,np.eye(2))
    assert fraction(Q,fit['S'])+1e-12>=fraction(P,fit['S'])
    assert fraction(P,C)+1e-12>=fraction(Q,C)
    return row

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--quick',action='store_true');parser.add_argument('--resume',action='store_true')
    args=parser.parse_args()
    cfg=json.loads((ROOT/'demonstration_config.json').read_text())
    assert all(cfg[k]==CFG[k] for k in ['tau','epsilon_num','q','knn'])
    out=ROOT.parents[1]/'outputs'/('mechanisms_quick' if args.quick else 'mechanisms')
    for folder in ['', 'arrays','csv','figures']:(out/folder).mkdir(parents=True,exist_ok=True)
    seeds=cfg['fitting_seeds'][:1] if args.quick else cfg['fitting_seeds']
    records=json.loads((out/'records.json').read_text()) if args.resume and (out/'records.json').exists() else []
    start=time.time()
    for spec in cfg['datasets']:
        for seed in seeds:
            if any(r['dataset']==spec['name'] and r['seed']==seed for r in records):continue
            try: row=evaluate(spec,seed,cfg,out)
            except Exception as e:
                row={'dataset':spec['name'],'seed':seed,'status':'failed','error':repr(e)}
                (out/f"failure_{spec['name']}_{seed}.txt").write_text(traceback.format_exc())
            records.append(row)
            (out/'records.json').write_text(json.dumps(records,indent=2,allow_nan=False)+'\n')
            print(json.dumps({k:row.get(k) for k in ['dataset','seed','status','pca_loop_plane_energy','cdp_loop_plane_energy','pca_heldout_detour_energy','cdp_heldout_detour_energy']}),flush=True)
    write_csv(out/'records.csv',records)
    metrics=['pca_loop_plane_energy','cdp_loop_plane_energy','pca_worst_loop_direction_energy','cdp_worst_loop_direction_energy','pca_heldout_detour_energy','cdp_heldout_detour_energy','pca_heldout_variance','cdp_heldout_variance','maximum_principal_angle_deg','oracle_cdp_loop_plane_energy','graph_to_oracle_subspace_distance','candidate_metric_error_p95']
    summary={}
    for spec in cfg['datasets']:
        rows=[r for r in records if r['dataset']==spec['name'] and r['status']=='ok']
        entry={'successful':len(rows),'expected':len(seeds)}
        for metric in metrics:
            values=[r[metric] for r in rows if r.get(metric) is not None]
            if values:entry[metric]={'mean':float(np.mean(values)),'min':float(np.min(values)),'max':float(np.max(values))}
        summary[spec['name']]=entry
    (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    environment={'python':sys.version,'platform':platform.platform(),'numpy':np.__version__,'scipy':scipy.__version__,'scikit_learn':sklearn.__version__,'elapsed_seconds':time.time()-start,'command':'python run_demonstrations.py'+(' --quick' if args.quick else ''),'configuration_sha256':hashlib.sha256((ROOT/'demonstration_config.json').read_bytes()).hexdigest()}
    (out/'environment.json').write_text(json.dumps(environment,indent=2)+'\n')
    print('Completed',len(records),'records in',round(time.time()-start,1),'seconds',flush=True)
    if any(r['status']!='ok' for r in records):raise SystemExit(1)

if __name__=='__main__':main()
