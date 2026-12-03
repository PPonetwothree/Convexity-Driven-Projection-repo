"""Generate all empirical tables, quoted numerical macros, and figures from raw outputs."""
import os
for v in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[v]='1'
import sys,argparse,json,hashlib,itertools
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from src.cdp.config import ROOT,CFG,DISPLAY
from src.cdp.statistics import bootstrap_indices,clustered_mean,standardize_once,correlation_bootstrap
from src.cdp.metrics import pairwise_u_jackknife_ci,subspace_distance
from src.cdp.benchmarks import warehouse_obstacles

MET4=['shortcut_rate','detour_error','graph_stress','trustworthiness']
MET5=['route_cost_error','reachability_auc','clustering_fidelity']
NAMES={'shortcut_rate':'Shortcut rate','detour_error':'Detour error','graph_stress':'Graph stress','trustworthiness':'Trustworthiness','route_cost_error':'Route-cost error','reachability_auc':'Reachability AUC','clustering_fidelity':'Clustering fidelity'}
VARIANTS=['Exact CDP','Sparse-graph CDP','Landmark CDP','Truncated-pair CDP']

def num(x,d=3):return '--' if not np.isfinite(x) else f'{x:.{d}f}'
def scientific(x):return '--' if not np.isfinite(x) else f'{x:.2e}'
def ci(r,k,d=3):return f"{num(r[k],d)} [{num(r[k+'_low'],d)}, {num(r[k+'_high'],d)}]"
def iqr(v,d=3):
    v=np.asarray(v);v=v[np.isfinite(v)]
    return '--' if not len(v) else f'{num(np.median(v),d)} [{num(np.quantile(v,.25),d)}, {num(np.quantile(v,.75),d)}]'

def tabular(headers,rows,align=None):
    align=align or ('l'+'r'*(len(headers)-1))
    return '\n'.join([r'\begin{tabular}{'+align+'}',r'\toprule',' & '.join(headers)+r' \\',r'\midrule',*[' & '.join(map(str,row))+r' \\' for row in rows],r'\bottomrule',r'\end{tabular}',''])

def make_cube(df,methods,metrics):
    order=pd.MultiIndex.from_product([CFG['benchmarks'],CFG['seeds'],methods],names=['benchmark','seed','method'])
    selected=df.set_index(['benchmark','seed','method']).reindex(order)
    if selected['status'].isna().any() if 'status' in selected else False:raise ValueError('Missing method records')
    return selected[metrics].to_numpy(float).reshape(len(CFG['benchmarks']),len(CFG['seeds']),len(methods),len(metrics))

def summaries(raw,summary,tex):
    data={k:pd.read_csv(raw/(k+'.csv')) for k in ['e1','e2','e3','e3b','e4','e5','e7','connectivity','timings']}
    expected={'e1':240,'e2':60,'e3':240,'e3b':8400,'e4':480,'e5':480,'e7':240,'timings':1200,'connectivity':420}
    for k,n in expected.items():
        if len(data[k])!=n:raise ValueError(f'{k}: expected {n} full-study records, found {len(data[k])}')
    for k in ['e4','e5']:
        if (data[k].status!='ok').any():raise ValueError(f'{k} contains method failures; inspect before publishing')
    indices=bootstrap_indices();np.savez_compressed(summary/'bootstrap_indices.npz',indices=indices)
    st=[];pairrows=[]
    for b in CFG['benchmarks']:
        for n in CFG['e1_sample_sizes']:
            g=data['e1'].query('benchmark==@b and n==@n');fits={s:np.load(raw/'arrays'/f'e1_{b}_{s}_{n}.npz') for s in CFG['seeds']}
            rec=[]
            for s,t in itertools.combinations(CFG['seeds'],2):
                valid=bool(g.set_index('seed').loc[s,'identified']) and bool(g.set_index('seed').loc[t,'identified'])
                dist=subspace_distance(fits[s]['Vq'],fits[t]['Vq']) if valid else np.nan
                rec.append((s,t,dist));pairrows.append(dict(benchmark=b,n=n,seed_a=s,seed_b=t,subspace_distance=dist))
            m,lo,hi,se=pairwise_u_jackknife_ci(rec) if all(np.isfinite(r[2]) for r in rec) else (np.nan,)*4
            rel=[r['eigengap']/max(fits[int(r['seed'])]['eigvals'][1],1e-12) for _,r in g.iterrows()]
            st.append(dict(benchmark=b,n=n,stability=m,stability_low=lo,stability_high=hi,se=se,identified=int(g.identified.sum()),n_realizations=len(g),mean_admissible=g.n_admissible.mean(),min_admissible=g.n_admissible.min(),mean_excluded_num=g.n_excluded_num.mean(),median_eigengap=g.eigengap.median(),median_relative_gap=np.median(rel),connected=int((g.n_components==1).sum())))
    st=pd.DataFrame(st);st.to_csv(summary/'e1.csv',index=False);pd.DataFrame(pairrows).to_csv(summary/'e1_pairwise.csv',index=False)
    rows=[]
    for b in CFG['benchmarks']:
        g=st.query('benchmark==@b').set_index('n');rows.append([DISPLAY[b]]+[ci(g.loc[n],'stability') for n in CFG['e1_sample_sizes']])
    (tex/'stability.tex').write_text(tabular(['Benchmark']+[str(n) for n in CFG['e1_sample_sizes']],rows))
    conn=[]
    for b in CFG['benchmarks']:
        g=st.query('benchmark==@b and n==5000').iloc[0]
        conn.append([DISPLAY[b],f"{int(g.connected)}/10",f"{int(g.identified)}/10",f'{g.mean_admissible:.1f}',scientific(g.median_eigengap),num(g.median_relative_gap),num(g.stability)])
    (tex/'connectivity.tex').write_text(tabular(['Benchmark','Connected','Identified','Mean pairs','Gap','Relative gap','Stability'],conn))
    calrows=[];cal=[]
    for b in CFG['benchmarks']:
        g=data['e2'].query('benchmark==@b');h=g[g.status=='evaluable'];r=dict(benchmark=b,n_realizations=len(g),evaluable=len(h),empty=int((g.status=='empty').sum()),small=int((g.status=='small').sum()),min_pairs=int(g.n_admissible.min()),max_pairs=int(g.n_admissible.max()),mean_pairs=g.n_admissible.mean(),min_strong_pairs=int(g.strong_pairs.min()),mean_excluded_num=g.n_excluded_num.mean(),coverage=g.coverage.mean())
        for k in ['all_gap_q50','all_gap_q90','all_gap_q95','strong_gap_q50','strong_gap_q90','strong_gap_q95']:r[k]=h[k].median()
        cal.append(r);calrows.append([DISPLAY[b],f"{r['evaluable']}/10",f"{r['min_pairs']}--{r['max_pairs']}",str(r['min_strong_pairs']),num(r['coverage']),num(r['all_gap_q50']),num(r['all_gap_q90']),num(r['strong_gap_q50']),num(r['strong_gap_q90'])])
    cal=pd.DataFrame(cal);cal.to_csv(summary/'e2.csv',index=False)
    (tex/'calibration.tex').write_text(tabular(['Benchmark','Eval.','Pair range','Strong min.','Coverage',r'$Q_{.5}$',r'$Q_{.9}$',r'Strong $Q_{.5}$',r'Strong $Q_{.9}$'],calrows))
    for stage,methods,metrics in [('e3',VARIANTS,['median_seconds','relative_operator_error','subspace_error']),('e4',CFG['methods'],MET4),('e5',CFG['methods'],MET5)]:
        cube=make_cube(data[stage],methods,metrics);point,bounds=clustered_mean(cube.reshape(60,len(methods),len(metrics)),indices)
        records=[];rows=[]
        for mi,method in enumerate(methods):
            r={'method':method}
            for ki,k in enumerate(metrics):r.update({k:point[mi,ki],k+'_low':bounds[0,mi,ki],k+'_high':bounds[1,mi,ki],k+'_n':int(np.isfinite(cube[:,:,mi,ki]).sum())})
            records.append(r);rows.append([method]+[ci(r,k) for k in metrics])
        pd.DataFrame(records).to_csv(summary/(stage+'.csv'),index=False)
        names=[NAMES.get(k,{'median_seconds':'Time (s)','relative_operator_error':r'$E_S$','subspace_error':r'$E_V$'}.get(k,k)) for k in metrics]
        (tex/(stage+'.tex')).write_text(tabular(['Method']+names,rows))
    contrastrows=[]
    for stage,metric,other in [('e4','shortcut_rate','PCA'),('e4','graph_stress','Isomap'),('e5','route_cost_error','Isomap'),('e5','reachability_auc','Isomap'),('e5','clustering_fidelity','Isomap')]:
        cube=make_cube(data[stage],CFG['methods'],[metric]);diff=cube[:,:,7,0]-cube[:,:,CFG['methods'].index(other),0]
        point,bounds=clustered_mean(diff.reshape(60),indices)
        contrastrows.append(dict(metric=metric,contrast='CDP minus '+other,estimate=float(point),low=float(bounds[0]),high=float(bounds[1])))
    pd.DataFrame(contrastrows).to_csv(summary/'contrasts.csv',index=False)
    (tex/'contrasts.tex').write_text(tabular(['Metric','Contrast',r'Estimate [95\% CI]'],[[NAMES[r['metric']],r['contrast'],f"{num(r['estimate'])} [{num(r['low'])}, {num(r['high'])}]"] for r in contrastrows],align='llr'))
    sample=[]
    for M in CFG['sample_budgets']:
        g=data['e3b'].query('M==@M');r=dict(M=M,n=len(g),identified=int(g.identified.sum()),unidentified=int((~g.identified).sum()),eligible=int(g.eligible.sum()),dk_failures=int((g.loc[g.eligible,'dk_pass']==False).sum()))
        for k in ['operator_error','relative_operator_error','subspace_error']:
            v=g[k].dropna();r[k]=v.median();r[k+'_q25']=v.quantile(.25);r[k+'_q75']=v.quantile(.75)
        sample.append(r)
    sample=pd.DataFrame(sample);sample.to_csv(summary/'e3b.csv',index=False)
    rows=[]
    for _,r in sample.iterrows():
        rows.append([str(int(r.M)),scientific(r.operator_error),num(r.relative_operator_error),num(r.subspace_error),f"{int(r.unidentified)}/{int(r.n)}",str(int(r.eligible)),str(int(r.dk_failures))])
    (tex/'sampled.tex').write_text(tabular([r'$M$',r'Median $E_{\rm op}$',r'Median $E_S$',r'Median $E_V$','Unidentified','Eligible','Failures'],rows))
    slopes=[dict(benchmark='overall',slope=np.polyfit(np.log(sample.M),np.log(sample.operator_error),1)[0])]
    for b in CFG['benchmarks']:
        g=data['e3b'].query('benchmark==@b').groupby('M').operator_error.median();slopes.append(dict(benchmark=b,slope=np.polyfit(np.log(g.index),np.log(g),1)[0]))
    pd.DataFrame(slopes).to_csv(summary/'slopes.csv',index=False)
    # E6 starts from the new, keyed E4 and E5 records.
    merged=data['e4'].merge(data['e5'],on=['benchmark','seed','n','method'],validate='one_to_one',suffixes=('_e4','_e5'))
    cube=make_cube(merged,CFG['methods'],MET4+MET5);z,mu,sd=standardize_once(cube)
    order=pd.MultiIndex.from_product([CFG['benchmarks'],CFG['seeds'],CFG['methods']],names=['benchmark','seed','method'])
    rawz=merged.set_index(['benchmark','seed','method']).reindex(order).reset_index()
    for j,k in enumerate(MET4+MET5):rawz['z_'+k]=z.reshape(-1,7)[:,j]
    rawz.to_csv(summary/'e6_records.csv',index=False);np.savez_compressed(summary/'e6_standardizers.npz',mean=mu,sd=sd)
    correlations=[]
    for i,x in enumerate(MET4):
        for j,y in enumerate(MET5):correlations.append(dict(predictor=x,task=y,**correlation_bootstrap(z,indices,i,j+4)))
    cr=pd.DataFrame(correlations);cr.to_csv(summary/'e6.csv',index=False)
    (tex/'correlations.tex').write_text(tabular(['Predictor','Task',r'Pearson $r$ [95\% CI]',r'Spearman $\rho$ [95\% CI]'],[[NAMES[r['predictor']],NAMES[r['task']],ci(r,'pearson'),ci(r,'spearman')] for r in correlations],align='llrr'))
    robust=[];rows=[]
    for b in CFG['benchmarks']:
        cells=[DISPLAY[b]]
        for m in ['Exact','Mutual-kNN','Density corrected','Trimmed']:
            g=data['e7'].query('benchmark==@b and method==@m');v=g.subspace_error
            robust.append(dict(benchmark=b,method=m,median=v.median(),q25=v.quantile(.25),q75=v.quantile(.75),identified=int(g.identified.sum())));cells.append(iqr(v))
        rows.append(cells)
    pd.DataFrame(robust).to_csv(summary/'e7.csv',index=False)
    (tex/'robustness.tex').write_text(tabular(['Benchmark','Exact','Mutual-$k$NN','Density corrected','Trimmed'],rows))
    # Numerical macros are the only source for numerical assertions in the prose.
    macros={'SampledSlope':f"{slopes[0]['slope']:.4f}",'SlopeMinimum':f"{min(r['slope'] for r in slopes[1:]):.4f}",'SlopeMaximum':f"{max(r['slope'] for r in slopes[1:]):.4f}",'EligibleChecks':str(int(sample.eligible.sum())),'EligibleFailures':str(int(sample.dk_failures.sum())),'UnidentifiedSamples':str(int(sample.unidentified.sum())),'SampledTotal':str(len(data['e3b'])),'CalibrationEvaluable':str(int((data['e2'].status=='evaluable').sum())),'CalibrationMinPairs':str(int(data['e2'].n_admissible.min())),'CalibrationMaxPairs':str(int(data['e2'].n_admissible.max())),'CalibrationMinStrong':str(int(data['e2'].strong_pairs.min())),'CalibrationFailures':str(int(data['e2'].coverage_failures.sum())),'CalibrationDirections':str(int(data['e2'].n_admissible.sum())),'MethodRecords':str(len(data['e4']))}
    for key,filename in CFG['figures'].items():macros['Figure'+key.title()]=r'figures/'+filename
    (tex/'claims.tex').write_text('% Generated from outputs/full by experiments/report.py\n'+'\n'.join('\\newcommand{\\'+k+'}{'+v+'}' for k,v in macros.items())+'\n')
    (summary/'claims.json').write_text(json.dumps(macros,indent=2)+'\n')
    return data,st,cal,sample,cr

def figures(raw,figdir,data,st,cal,sample,cr):
    plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'figure.dpi':150})
    def save(fig,key):
        fig.savefig(figdir/CFG['figures'][key],bbox_inches='tight',metadata={'CreationDate':None,'ModDate':None});plt.close(fig)
    # Geometry uses exactly the fitted cloud and inverse preprocessing for obstacle coordinates.
    fig=plt.figure(figsize=(10,5.8))
    for bi,b in enumerate(CFG['benchmarks']):
        f=np.load(raw/'arrays'/f'main_{b}_42.npz');C=f['canonical']*f['scale']+f['center'];is3=C.shape[1]==3
        ax=fig.add_subplot(2,3,bi+1,projection='3d' if is3 else None)
        if is3:ax.scatter(C[:,0],C[:,1],C[:,2],s=2,c=C[:,0],cmap='viridis');ax.set_zlabel('$z$');ax.view_init(22,-65)
        else:
            ax.scatter(C[:,0],C[:,1],s=2,c=C[:,0],cmap='viridis');ax.set_aspect('equal')
            if b=='warehouse_layout':
                for a,bb,c,d in warehouse_obstacles():ax.add_patch(Rectangle((a,c),bb-a,d-c,color='.8',zorder=0))
            if b=='two_room_layout':
                wx=CFG['geometry']['wall_x'];dy=CFG['geometry']['door_y'];side=CFG['geometry']['two_room_square']
                for lo,hi in [(0,dy[0]),(dy[1],side)]:ax.add_patch(Rectangle((wx[0],lo),wx[1]-wx[0],hi-lo,color='.8',zorder=0))
        ax.set_title(DISPLAY[b]);ax.set_xlabel('$x$');ax.set_ylabel('$y$')
    fig.subplots_adjust(wspace=.35,hspace=.4);save(fig,'geometry')
    fig,axs=plt.subplots(2,3,figsize=(10,5.3),sharex=True,sharey=True)
    for ax,b in zip(axs.ravel(),CFG['benchmarks']):
        g=st.query('benchmark==@b');ax.plot(g.n,g.stability,'o-');ax.fill_between(g.n,g.stability_low,g.stability_high,alpha=.2);ax.set_xscale('log');ax.set_ylim(0,1);ax.set_title(DISPLAY[b]);ax.set_xlabel('Fitting points');ax.set_ylabel('Subspace distance')
    fig.tight_layout();save(fig,'stability')
    fig,axs=plt.subplots(1,2,figsize=(10,3.6),sharey=True)
    x=np.arange(6)
    for ax,prefix,title in zip(axs,['all','strong'],['All meaningful detours','Strongest 10% of detours']):
        ax.plot(x,cal[prefix+'_gap_q50'],'o-',label='Median');ax.plot(x,cal[prefix+'_gap_q90'],'s--',label='90th percentile');ax.plot(x,cal[prefix+'_gap_q95'],'^:',label='95th percentile');ax.set_xticks(x,['Annulus','U-shaped','Two-room','Swiss roll','Torus','Warehouse'],rotation=30,ha='right',fontsize=10);ax.set_ylim(0,1);ax.set_title(title);ax.set_ylabel('Median realization-level gap quantile');ax.legend(fontsize=8)
    fig.tight_layout();save(fig,'calibration')
    e3=pd.read_csv(raw/'summary/e3.csv') if (raw/'summary/e3.csv').exists() else None
    fig,axs=plt.subplots(1,2,figsize=(9,3.5))
    colors=plt.cm.tab10(np.arange(4))
    for m,col in zip(VARIANTS,colors):
        g=data['e3'][data['e3'].method==m]
        for ax,k in zip(axs,['relative_operator_error','subspace_error']):ax.scatter(g.median_seconds,g[k],s=12,alpha=.45,color=col,label=m)
    for ax,k in zip(axs,['Relative operator error','Subspace error']):ax.set_xlabel('Median of five fixed-dataset timings (s)');ax.set_ylabel(k)
    axs[0].legend(fontsize=7);fig.tight_layout();save(fig,'runtime')
    methods=['PCA','Isomap','UMAP','CDP'];fig,axs=plt.subplots(6,4,figsize=(9,11))
    for bi,b in enumerate(CFG['benchmarks']):
        f=np.load(raw/'arrays'/f'main_{b}_42.npz');emb=np.load(raw/'arrays'/f'embeddings_{b}_42.npz');color=f['canonical'][:,0]
        for mi,m in enumerate(methods):
            ax=axs[bi,mi];Y=emb['method_'+str(CFG['methods'].index(m))];ax.scatter(Y[:,0],Y[:,1],c=color,cmap='viridis',s=2);ax.set_xticks([]);ax.set_yticks([])
            if bi==0:ax.set_title(m)
            if mi==0:ax.set_ylabel(DISPLAY[b])
    fig.tight_layout();save(fig,'projections')
    fig,axs=plt.subplots(1,2,figsize=(10,4.2),sharey=True,layout='constrained')
    for ax,k,title in zip(axs,['pearson','spearman'],['Pearson correlation','Spearman correlation']):
        a=cr.pivot(index='predictor',columns='task',values=k).reindex(index=MET4,columns=MET5).to_numpy();im=ax.imshow(a,vmin=-1,vmax=1,cmap='coolwarm')
        ax.set_xticks(range(3),['Route error','Reachability','Clustering'],rotation=25,ha='right');ax.set_yticks(range(4),[NAMES[m] for m in MET4]);ax.set_title(title)
        for i in range(4):
            for j in range(3):ax.text(j,i,f'{a[i,j]:.2f}',ha='center',va='center',color='white' if abs(a[i,j])>.65 else 'black')
    fig.colorbar(im,ax=axs.ravel().tolist(),shrink=.85,pad=.04);save(fig,'correlations')
    fig,axs=plt.subplots(1,3,figsize=(11,3.3));M=sample.M.to_numpy()
    axs[0].loglog(M,sample.operator_error,'o-',label='Median error');axs[0].fill_between(M,sample.operator_error_q25,sample.operator_error_q75,alpha=.2);axs[0].loglog(M,sample.operator_error.iloc[-1]*np.sqrt(M[-1]/M),'--',label=r'$M^{-1/2}$');axs[0].legend(fontsize=8);axs[0].set_ylabel('Operator error')
    axs[1].semilogx(M,sample.subspace_error,'o-');axs[1].fill_between(M,sample.subspace_error_q25,sample.subspace_error_q75,alpha=.2);axs[1].set_ylabel('Subspace error, identified operators')
    axs[2].semilogx(M,sample.unidentified/sample.n,'o-');axs[2].set_ylabel('Unidentified fraction');axs[2].set_ylim(bottom=0)
    for ax in axs:ax.set_xlabel('Candidate-pair budget M')
    fig.tight_layout();save(fig,'sampled')

def main():
    p=argparse.ArgumentParser();p.add_argument('--raw',type=Path,default=ROOT/'outputs/full');p.add_argument('--destination',type=Path,default=ROOT/'outputs/report');p.add_argument('--summary',type=Path);p.add_argument('--no-figures',action='store_true');a=p.parse_args()
    summary=a.summary or a.raw/'summary';tex=a.destination/'generated';figdir=a.destination/'figures'
    for d in [summary,tex,figdir]:d.mkdir(parents=True,exist_ok=True)
    result=summaries(a.raw,summary,tex)
    if not a.no_figures:figures(a.raw,figdir,*result)
    sources={str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(a.raw.glob('*.csv'))}
    (summary/'input_hashes.json').write_text(json.dumps(sources,indent=2)+'\n')
    print('Generated summaries, LaTeX tables, numerical macros'+('' if a.no_figures else ', and figures'),flush=True)
if __name__=='__main__':main()
