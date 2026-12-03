"""Frozen full study or isolated quick check, with realization checkpoints."""
import os
for var in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS']:
    os.environ[var]='1'
import sys,json,time,argparse,hashlib,platform,subprocess,traceback,warnings
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from src.cdp.config import CFG,ROOT,output_dir
from src.cdp.randomness import rng,integer_seed,key
from src.cdp.benchmarks import cloud
from src.cdp.cdp import exact_cdp,fit_from_distances,direct_mask,spectrum,neighbors
from src.cdp.pairs import coefficients,evaluation_pairs
from src.cdp.variants import variant,reliability
from src.cdp.metrics import subspace_distance,retention_factor,rayleigh_quotient,certificate_bounds_from_spectrum,additive_certificate_gap
from src.cdp.baselines import run_baseline_method
from src.cdp.evaluation import evaluate
from src.cdp.downstream import downstream_metrics

def serial(v):
    if isinstance(v,np.ndarray):return v.tolist()
    if isinstance(v,np.generic):return v.item()
    if isinstance(v,Path):return str(v)
    raise TypeError(str(type(v)))

def write_json(path,obj):
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(obj,default=serial,indent=2,allow_nan=True)+'\n');tmp.replace(path)

def compact(f):
    names=['N_pairs','n_admissible','n_excluded_num','n_duplicate','n_disconnected','n_components','largest_component','graph_edges','eigengap','identification','identified','trace','operator_norm','spectral_tolerance','rho_cutoff','base_n_admissible','tail_norm','tail_identity_error']
    return {k:f[k] for k in names if k in f}

def save_fit(path,X,C,t,f):
    np.savez_compressed(path,X=X,canonical=C,center=t['center'],scale=t['scale'],S=f['S'],eigvals=f['eigvals'],Vq=f['Vq'])

def fidelity(f,ref):
    err=float(np.linalg.norm(f['S']-ref['S'],2))
    return {'operator_error':err,'relative_operator_error':err/ref['operator_norm'] if ref['operator_norm']>CFG['spectral_absolute_tolerance'] else np.nan,
            'subspace_error':subspace_distance(f['Vq'],ref['Vq']) if f['identified'] and ref['identified'] else np.nan}

def e1_case(b,seed,n,out):
    C,X,t=cloud(b,n,seed);kn=int(np.ceil(np.log(n)*np.log(np.log(n))))
    f=exact_cdp(X,knn=kn)
    save_fit(out/'arrays'/f'e1_{b}_{seed}_{n}.npz',X,C,t,f)
    return {'e1':[dict(benchmark=b,seed=seed,n=n,knn=kn,**compact(f))]}

def main_case(b,seed,n,out,quick=False):
    C,X,t=cloud(b,n,seed);ref=exact_cdp(X,knn=CFG['knn'],retain=True)
    rho=ref['rho_matrix'];G=ref['G'];direct=direct_mask(G)
    save_fit(out/'arrays'/f'main_{b}_{seed}.npz',X,C,t,ref)
    result={name:[] for name in ['e2','e3','timings','e3b','e4','e5','e7','connectivity']}
    base={'benchmark':b,'seed':seed,'n':n}
    result['connectivity'].append(dict(**base,graph='reference',**{k:ref[k] for k in ['n_components','largest_component','graph_edges']}))
    # E2 independently generated geometry and nuisance, transformed with fit parameters.
    nc=min(n,CFG['calibration']['n_cal']) if quick else CFG['calibration']['n_cal']
    CC,XC,_=cloud(b,nc,seed,True,t);cal=exact_cdp(XC,knn=CFG['knn'],retain=True)
    p=cal['pairs'];cnt=cal['n_admissible'];cut=float(np.quantile(p['r'],CFG['calibration']['strong_quantile'])) if cnt else np.nan
    strong=p['r']<=cut;ns=int(strong.sum())
    status='empty' if cnt==0 else 'unidentified_fit' if not ref['identified'] else 'small' if cnt<CFG['calibration']['min_pairs'] or ns<CFG['calibration']['min_strong_pairs'] else 'evaluable'
    phi=retention_factor(p['U'],ref['Vq']) if ref['identified'] else np.full(cnt,np.nan)
    L,H=certificate_bounds_from_spectrum(rayleigh_quotient(p['U'],ref['S']),ref['eigvals']);gap=additive_certificate_gap(phi,L,H)
    covered=(L<=phi+CFG['epsilon_num'])&(phi<=H+CFG['epsilon_num'])
    coverage=float(covered.mean()) if cnt and ref['identified'] else np.nan
    row=dict(**base,n_cal=nc,status=status,strong_pairs=ns,strong_r_cutoff=cut,coverage=coverage,coverage_failures=int((~covered).sum()) if ref['identified'] else 0,fit_identification=ref['identification'],**compact(cal))
    for label,mask in [('all',np.ones(cnt,bool)),('strong',strong)]:
        for q in CFG['calibration']['gap_quantiles']:
            row[f'{label}_gap_q{round(100*q)}']=float(np.quantile(gap[mask],q)) if status=='evaluable' else np.nan
    result['e2'].append(row)
    np.savez_compressed(out/'arrays'/f'e2_{b}_{seed}.npz',X_cal=XC,canonical_cal=CC,i=p['i'],j=p['j'],r=p['r'],c=p['c'],phi=phi,L=L,H=H,gap=gap,strong=strong,fit_S=ref['S'])
    result['connectivity'].append(dict(**base,n_cal=nc,graph='calibration',**{k:cal[k] for k in ['n_components','largest_component','graph_edges']}))
    del cal,XC
    # E3 end-to-end timings, identical data/landmarks for warm-up and all repetitions.
    for method in ['Exact CDP','Sparse-graph CDP','Landmark CDP','Truncated-pair CDP']:
        def run():return variant(X,method,rng(b,seed,n,'landmarks'))
        for _ in range(CFG['timing_warmups']):temp=run()
        times=[];f=None
        for rep in range(2 if quick else CFG['timing_repeats']):
            start=time.perf_counter();f=run();elapsed=time.perf_counter()-start;times.append(elapsed)
            if not np.allclose(f['S'],temp['S'],rtol=1e-12,atol=1e-17):raise RuntimeError('Fixed-dataset timing changed the operator')
            result['timings'].append(dict(**base,method=method,repetition=rep,seconds=elapsed,n_components=f['n_components']))
        result['e3'].append(dict(**base,method=method,median_seconds=float(np.median(times)),**compact(f),**fidelity(f,ref)))
        result['connectivity'].append(dict(**base,graph=method,**{k:f[k] for k in ['n_components','largest_component','graph_edges']}))
    # E3b candidate-pair Monte Carlo, independent keys for each budget and replicate.
    for M in CFG['sample_budgets'][:2] if quick else CFG['sample_budgets']:
        for rep in range(2 if quick else CFG['sample_replicates']):
            i,j=evaluation_pairs(n,M,rng(b,seed,n,'pair_sampling',M,rep))
            pp=coefficients(X,rho,i,j,direct);mask=pp['c']>0
            S=(pp['U'][mask]*pp['c'][mask,None]).T@pp['U'][mask]/M
            f={'S':S,**spectrum(S,CFG['q'])};fi=fidelity(f,ref)
            separated=ref['identified'] and fi['operator_error']<=ref['eigengap']/2
            eligible=separated and f['identified'];bound=2*fi['operator_error']/ref['eigengap'] if ref['identified'] else np.nan
            result['e3b'].append(dict(**base,M=M,replicate=rep,identification=f['identification'],identified=f['identified'],n_admissible=int(mask.sum()),n_excluded_num=int(pp['excluded'].sum()),eigengap=f['eigengap'],ref_eigengap=ref['eigengap'],separated=separated,eligible=eligible,dk_bound=bound,dk_pass=bool(fi['subspace_error']<=bound+CFG['epsilon_num']) if eligible else None,**fi))
    # E4 and E5 share corrected benchmark realizations and embeddings. Pair sets differ by stream.
    ep=evaluation_pairs(n,CFG['evaluation_pairs'],rng(b,seed,n,'evaluation_pairs'))
    dp=evaluation_pairs(n,CFG['evaluation_pairs'],rng(b,seed,n,'downstream_pairs'))
    np.savez_compressed(out/'arrays'/f'evaluation_pairs_{b}_{seed}.npz',e4_i=ep[0],e4_j=ep[1],e5_i=dp[0],e5_j=dp[1])
    Ys={}
    for mi,method in enumerate(CFG['methods']):
        rs=integer_seed(b,seed,n,'method',mi);ks=integer_seed(b,seed,n,'clustering',mi)
        try:
            if method=='CDP' and not ref['identified']:raise ValueError('CDP subspace is unidentified')
            Y=ref['Y'] if method=='CDP' else run_baseline_method(X,method,seed=rs,q=CFG['q'],knn=CFG['knn'],tau=CFG['tau'])
            if not np.isfinite(Y).all():raise ValueError('Non-finite embedding')
            Ys[f'method_{mi}']=Y
            met=evaluate(X,Y,rho,G,ep);task=downstream_metrics(b,Y,C,rho,dp,seed=ks)
            result['e4'].append(dict(**base,method=method,status='ok',method_seed=rs,**met))
            result['e5'].append(dict(**base,method=method,status='ok',clustering_seed=ks,**task))
        except Exception as e:
            error=type(e).__name__+': '+str(e)
            result['e4'].append(dict(**base,method=method,status='failed',error=error,method_seed=rs))
            result['e5'].append(dict(**base,method=method,status='failed',error=error,clustering_seed=ks))
            traceback.print_exc()
    np.savez_compressed(out/'arrays'/f'embeddings_{b}_{seed}.npz',**Ys)
    # E7 independent coordinate perturbation, shared numerical selection and full normalization.
    _,dist=neighbors(X,CFG['knn']);sigma=CFG['robustness_noise_factor']*float(np.median(dist[:,-1]))
    noisy=X+rng(b,seed,n,'robustness_noise').normal(0,sigma,X.shape)
    nf=exact_cdp(noisy,knn=CFG['knn'],retain=True);trim=float(np.quantile(nf['pairs']['c'],CFG['trim_quantile'])) if nf['n_admissible'] else np.nan
    for method in ['Exact','Mutual-kNN','Density corrected','Trimmed']:
        kw={}
        if method=='Mutual-kNN':kw['endpoint_scores']=reliability(noisy,'mutual')
        if method=='Density corrected':kw['endpoint_scores']=reliability(noisy,'density')
        if method=='Trimmed':kw['weight_cutoff']=trim
        f=nf if method=='Exact' else fit_from_distances(noisy,nf['rho_matrix'],nf['G'],**kw)
        result['e7'].append(dict(**base,method=method,sigma=sigma,trim_cutoff=trim if method=='Trimmed' else np.nan,n_components=nf['n_components'],**{k:v for k,v in compact(f).items() if k!='n_components'},**fidelity(f,ref)))
    result['connectivity'].append(dict(**base,graph='robustness',**{k:nf[k] for k in ['n_components','largest_component','graph_edges']}))
    np.savez_compressed(out/'arrays'/f'e7_{b}_{seed}.npz',X_noisy=noisy,S_noisy=nf['S'])
    return result

def assemble(out):
    data={}
    for path in sorted((out/'checkpoints').glob('*.json')):
        for k,rows in json.loads(path.read_text()).items():data.setdefault(k,[]).extend(rows)
    for k,rows in data.items():pd.DataFrame(rows).to_csv(out/(k+'.csv'),index=False)

def main():
    p=argparse.ArgumentParser();p.add_argument('--mode',choices=['full','quick'],default='quick');p.add_argument('--stage',choices=['e1','main','all'],default='all');p.add_argument('--resume',action='store_true');args=p.parse_args()
    if args.mode=='full' and not CFG['frozen']:raise RuntimeError('Freeze the protocol after the availability pilot')
    if args.mode=='full':
        decision_path=output_dir('pilot')/'decision.json'
        if not decision_path.exists(): raise RuntimeError('Run experiments/pilot.py first')
        decision=json.loads(decision_path.read_text())
        if decision['chosen_n_cal']!=CFG['calibration']['n_cal']: raise RuntimeError('Pilot decision differs from frozen protocol; investigate before running')
    out=output_dir(args.mode)
    for sub in ['arrays','checkpoints']: (out/sub).mkdir(parents=True,exist_ok=True)
    config_text=(ROOT/'config/protocol.json').read_text();ch=hashlib.sha256(config_text.encode()).hexdigest()
    config_copy=out/'protocol.json'
    if config_copy.exists() and hashlib.sha256(config_copy.read_text().encode()).hexdigest()!=ch:raise RuntimeError('Output protocol differs; use a fresh output directory')
    config_copy.write_text(config_text)
    source_paths=sorted((ROOT/'src').rglob('*.py'))+[ROOT/'experiments/run_study.py']
    write_json(out/'source_hashes.json',{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in source_paths})
    write_json(out/('environment_'+args.stage+'.json'),{'python':sys.version,'platform':platform.platform(),'processor':platform.processor(),'cpu_count':os.cpu_count(),'threads':1,'config_sha256':ch,'command':sys.argv,'dependencies':subprocess.check_output([sys.executable,'-m','pip','freeze'],text=True).splitlines()})
    bms=CFG['benchmarks'][:1] if args.mode=='quick' else CFG['benchmarks'];seeds=CFG['seeds'][:1] if args.mode=='quick' else CFG['seeds']
    stages=['e1','main'] if args.stage=='all' else [args.stage]
    for stage in stages:
        for b in bms:
            for seed in seeds:
                for n in ([200] if args.mode=='quick' else CFG['e1_sample_sizes']) if stage=='e1' else [200 if args.mode=='quick' else CFG['n']]:
                    path=out/'checkpoints'/f'{stage}_{b}_{seed}_{n}.json'
                    if args.resume and path.exists():continue
                    start=time.perf_counter();print('START',stage,b,seed,n,flush=True)
                    res=e1_case(b,seed,n,out) if stage=='e1' else main_case(b,seed,n,out,args.mode=='quick')
                    write_json(path,res);assemble(out)
                    print('DONE',stage,b,seed,n,round(time.perf_counter()-start,2),flush=True)
    assemble(out)
if __name__=='__main__':main()
